from argparse import ArgumentParser
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.optim import Adagrad
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.HSTNet import HSTNet, get_CTranS_config
from model.loss import SLJLoss, deep_supervision_loss
from utils.data import IRSTD_Dataset
from utils.metric import SegmentationMetrics
from utils.util import load_weights, seed_pytorch, seed_worker, weights_init_kaiming


def parse_args(argv=None):
    parser = ArgumentParser(description="HSTNet for infrared small target detection")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--mode", choices=("train", "test"), default="train")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--slj-alpha", type=float, default=0.3, help="Location loss coefficient in SLJ")
    parser.add_argument("--slj-beta", type=float, default=0.7, help="Focal loss coefficient in SLJ")
    parser.add_argument("--warm-epoch", type=int, default=-1,
                        help="Joint SLJ and auxiliary heads activate when zero-based epoch > this value; -1 enables immediately")
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--eval-size", type=int, default=0, help="0: original resolution with padding; otherwise square resize")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU thread count")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="weight", help="Parent directory for new runs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--weight-path", type=Path)
    parser.add_argument("--resume", type=Path, help="Training checkpoint; resumes in its original run directory")
    parser.add_argument("--train-split", help="Split path relative to dataset-dir, or absolute path")
    parser.add_argument("--val-split", help="Split path relative to dataset-dir, or absolute path")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--multi-gpus", action="store_true")
    parser.add_argument("--save-img", action="store_true")
    parser.add_argument("--tensorboard", action="store_true", help="Requires optional tensorboard package")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=0, help="0 means full training split")
    parser.add_argument("--max-val-batches", type=int, default=0, help="0 means full validation split")
    args = parser.parse_args(argv)
    for key in ("crop_size", "eval_size"):
        size = getattr(args, key)
        if key == "eval_size" and size == 0:
            continue
        if size < 32 or size % 16:
            parser.error(f"--{key.replace('_', '-')} must be a multiple of 16 and at least 32")
    if args.batch_size < 1 or args.epochs < 1 or args.lr <= 0 or args.threads < 1 or args.num_workers < 0:
        parser.error("batch-size, epochs, lr and threads must be positive; num-workers must be nonnegative")
    if args.max_train_batches < 0 or args.max_val_batches < 0 or not 0 < args.threshold < 1:
        parser.error("batch limits must be nonnegative and threshold must be between 0 and 1")
    if args.mode == "test" and not args.weight_path:
        parser.error("--mode test requires --weight-path")
    if args.resume and (args.mode != "train" or args.weight_path):
        parser.error("--resume is only for training and cannot be combined with --weight-path")
    return args


class Trainer:
    def __init__(self, args):
        self.args = args
        torch.set_num_threads(args.threads)
        seed_pytorch(args.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this environment; use --device cpu or fix the GPU environment")
        if args.multi_gpus and (self.device.type != "cuda" or torch.cuda.device_count() < 2 or self.device.index not in (None, 0)):
            raise ValueError("--multi-gpus requires cuda:0 and at least two visible GPUs")
        if args.mode == "train":
            self.save_folder = args.resume.resolve().parent if args.resume else Path(args.output_dir) / (
                args.run_name or f"HSTNet-{datetime.now():%Y-%m-%d-%H-%M-%S-%f}")
            if not args.resume and self.save_folder.exists():
                raise FileExistsError(f"Run already exists: {self.save_folder}; choose a new --run-name")
        else:
            self.save_folder = Path(args.output_dir) / (args.run_name or f"HSTNet-test-{datetime.now():%Y-%m-%d-%H-%M-%S-%f}")
            if self.save_folder.exists():
                raise FileExistsError(f"Run already exists: {self.save_folder}")
        self.model = HSTNet(get_CTranS_config(), n_channels=3, n_classes=1,
                            img_size=args.crop_size, deepsuper=True)
        if args.mode == "train" and not args.resume and not args.weight_path:
            self.model.apply(weights_init_kaiming)
        self.model.to(self.device)
        if args.multi_gpus:
            self.model = torch.nn.DataParallel(self.model)
        self.optimizer = Adagrad(self.model.parameters(), lr=args.lr)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=args.epochs, eta_min=1e-5)
        self.loss_fun = SLJLoss(alpha=args.slj_alpha, beta=args.slj_beta, from_logits=False).to(self.device)
        self.start_epoch, self.best_iou = 0, -1.0
        checkpoint = None
        if args.resume:
            checkpoint = load_weights(self.network, args.resume, self.device)
            required = ("optimizer", "scheduler", "epoch", "iou")
            if not all(key in checkpoint for key in required):
                raise ValueError("--resume requires checkpoint.pkl with optimizer, scheduler, epoch and iou")
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.scheduler.load_state_dict(checkpoint["scheduler"])
            self.start_epoch, self.best_iou = checkpoint["epoch"] + 1, checkpoint["iou"]
            if self.start_epoch >= args.epochs:
                raise ValueError("Checkpoint already reached --epochs; increase the total epoch count")
        elif args.weight_path:
            checkpoint = load_weights(self.network, args.weight_path, self.device)
        if (args.resume or args.mode == "test") and isinstance(checkpoint, dict) and "slj" in checkpoint:
            self.loss_fun = SLJLoss(**checkpoint["slj"]).to(self.device)
            args.slj_alpha = self.loss_fun.settings["alpha"]
            args.slj_beta = self.loss_fun.settings["beta"]
        loader_args = dict(num_workers=args.num_workers, pin_memory=self.device.type == "cuda", worker_init_fn=seed_worker)
        self.train_loader = None
        if args.mode == "train":
            trainset = IRSTD_Dataset(args, "train")
            self.train_loader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True, drop_last=False, **loader_args)
            print(f"Train split: {trainset.list_path} ({len(trainset)} images)")
        valset = IRSTD_Dataset(args, "val")
        self.val_loader = DataLoader(valset, batch_size=1, shuffle=False, **loader_args)
        print(f"Validation split: {valset.list_path} ({len(valset)} images)")
        self.save_folder.mkdir(parents=True, exist_ok=True)
        config_name = f"resume_config_{self.start_epoch}.json" if args.resume else "config.json"
        run_config = {**vars(args), "loss": "SLJ", "slj": self.loss_fun.settings,
                      "architecture": self.network.architecture_version, "outputs": "probabilities"}
        (self.save_folder / config_name).write_text(json.dumps(run_config, indent=2, default=str) + "\n")
        self.writer = None
        if args.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(self.save_folder / "runs"))
        parameters = sum(parameter.numel() for parameter in self.model.parameters())
        print(f"Model: HSTNet | device: {self.device} | parameters: {parameters:,}")
        print(f"Loss: SLJ (L_SRD + {args.slj_alpha} * L_L + {args.slj_beta} * L_FL)")
        print(f"Output: {self.save_folder.resolve()}")
        if args.max_train_batches or args.max_val_batches:
            print("Batch limits enabled: this is a partial run, not a complete dataset evaluation.")

    @property
    def network(self):
        return self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model

    def train(self, epoch):
        self.model.train()
        total_loss, samples, batches = 0.0, 0, 0
        auxiliary_count = 0
        limit = self.args.max_train_batches or len(self.train_loader)
        progress = tqdm(self.train_loader, total=min(limit, len(self.train_loader)), desc=f"Train {epoch + 1}")
        for data, target, _, _ in progress:
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            joint = epoch > self.args.warm_epoch
            masks, prediction = self.model(data, joint)
            loss = deep_supervision_loss(masks, prediction, target, criterion=self.loss_fun, joint=joint)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {batches}")
            loss.backward()
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in self.model.parameters()):
                raise FloatingPointError(f"Non-finite gradient at epoch {epoch}, batch {batches}")
            self.optimizer.step()
            total_loss += loss.item() * data.shape[0]
            samples += data.shape[0]
            batches += 1
            auxiliary_count = len(masks)
            progress.set_postfix(loss=f"{total_loss / samples:.6f}")
            if batches >= limit:
                break
        self.scheduler.step()
        return {"train_loss": total_loss / samples, "train_samples": samples,
                "train_batches": batches, "auxiliary_heads": auxiliary_count,
                "joint_slj": int(epoch > self.args.warm_epoch)}

    @torch.no_grad()
    def test(self, epoch):
        self.model.eval()
        metrics = SegmentationMetrics(self.args.threshold)
        total_loss, samples = 0.0, 0
        limit = self.args.max_val_batches or len(self.val_loader)
        if self.args.save_img:
            (self.save_folder / "predictions").mkdir(exist_ok=True)
        for data, target, size, names in tqdm(self.val_loader, total=min(limit, len(self.val_loader)), desc="Validate"):
            data, target = data.to(self.device), target.to(self.device)
            _, prediction = self.model(data, False)
            if not self.args.eval_size:
                width, height = int(size[0][0]), int(size[1][0])
                prediction, target = prediction[:, :, :height, :width], target[:, :, :height, :width]
            if not torch.isfinite(prediction).all():
                raise FloatingPointError("Non-finite validation prediction")
            total_loss += self.loss_fun(prediction, target).item()
            metrics.update(prediction, target)
            samples += 1
            if self.args.save_img:
                binary = (prediction[0, 0].cpu().numpy() > self.args.threshold).astype(np.uint8) * 255
                original_size = (int(size[0][0]), int(size[1][0]))
                Image.fromarray(binary).resize(original_size, Image.Resampling.NEAREST).save(
                    self.save_folder / "predictions" / f"{names[0]}.png")
            if samples >= limit:
                break
        np.savez(self.save_folder / "roc.npz", **metrics.roc())
        return {**metrics.get(), "val_loss": total_loss / samples, "val_samples": samples}

    def run(self):
        try:
            if self.args.mode == "test":
                result = self.test(0)
                (self.save_folder / "test_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
                print(json.dumps(result))
                return
            for epoch in range(self.start_epoch, self.args.epochs):
                learning_rate = self.optimizer.param_groups[0]["lr"]
                result = {"epoch": epoch, "lr": learning_rate, **self.train(epoch), **self.test(epoch)}
                if not all(math.isfinite(value) for value in result.values()):
                    raise FloatingPointError("Non-finite training metrics")
                if result["mIoU"] > self.best_iou:
                    self.best_iou = result["mIoU"]
                    torch.save(self.network.state_dict(), self.save_folder / "weight.pkl")
                checkpoint = {"net": self.network.state_dict(), "optimizer": self.optimizer.state_dict(),
                              "scheduler": self.scheduler.state_dict(),
                              "loss": "SLJ", "slj": self.loss_fun.settings,
                              "architecture": self.network.architecture_version,
                              "epoch": epoch, "iou": self.best_iou, "model_name": "HSTNet"}
                torch.save(checkpoint, self.save_folder / "checkpoint.pkl")
                with (self.save_folder / "metric.jsonl").open("a") as stream:
                    stream.write(json.dumps(result) + "\n")
                if self.writer:
                    for name, value in result.items():
                        self.writer.add_scalar(name, value, epoch)
                print(json.dumps(result))
        finally:
            if self.writer:
                self.writer.close()


if __name__ == "__main__":
    Trainer(parse_args()).run()
