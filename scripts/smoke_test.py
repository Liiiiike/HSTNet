from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="hstnet-smoke-") as temporary:
        output = args.output_dir.resolve() if args.output_dir else Path(temporary)
        output.mkdir(parents=True, exist_ok=True)
        dataset = args.dataset_dir.resolve() if args.dataset_dir else output / "synthetic"
        if not args.dataset_dir:
            (dataset / "images").mkdir(parents=True)
            (dataset / "masks").mkdir()
            rng = np.random.default_rng(42)
            for i in range(4):
                image = rng.integers(0, 80, (args.size, args.size), dtype=np.uint8)
                mask = np.zeros_like(image)
                image[12:15, 12:15] = 255
                mask[12:15, 12:15] = 255
                Image.fromarray(image).save(dataset / f"images/{i}.png")
                Image.fromarray(mask).save(dataset / f"masks/{i}.png")
            (dataset / "trainval.txt").write_text("0\n1\n")
            (dataset / "test.txt").write_text("2\n3\n")
        common = [sys.executable, str(ROOT / "main.py"), "--dataset-dir", str(dataset),
                  "--device", args.device, "--crop-size", str(args.size),
                  "--num-workers", str(args.num_workers), "--output-dir", str(output),
                  "--max-val-batches", "2"]
        training = ["--batch-size", "2", "--max-train-batches", "2"]
        commands = [
            ("train", common + training + ["--epochs", "2", "--run-name", "train", "--save-img"]),
            ("evaluate-best", common + ["--mode", "test", "--weight-path", str(output / "train/weight.pkl"),
                                       "--run-name", "evaluate-best", "--save-img"]),
            ("evaluate-checkpoint", common + ["--mode", "test", "--weight-path", str(output / "train/checkpoint.pkl"),
                                             "--run-name", "evaluate-checkpoint"]),
            ("resume", common + training + ["--epochs", "3", "--resume", str(output / "train/checkpoint.pkl")]),
        ]
        for name, command in commands:
            print(f"Running {name}...", flush=True)
            with (output / f"{name}.log").open("w") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "PYTHONUNBUFFERED": "1"})
            if result.returncode:
                print((output / f"{name}.log").read_text())
                raise SystemExit(f"FAILED: {name} (exit {result.returncode})")
        records = [json.loads(line) for line in (output / "train/metric.jsonl").read_text().splitlines()]
        assert [record["epoch"] for record in records] == [0, 1, 2], records
        assert [record["auxiliary_heads"] for record in records] == [5, 5, 5], records
        assert [record["joint_slj"] for record in records] == [1, 1, 1], records
        config = json.loads((output / "train/config.json").read_text())
        assert config["loss"] == "SLJ" and config["slj"]["alpha"] == 0.3 and config["slj"]["beta"] == 0.7, config
        checkpoint = torch.load(output / "train/checkpoint.pkl", map_location="cpu", weights_only=True)
        assert checkpoint["loss"] == "SLJ" and checkpoint["slj"] == config["slj"]
        assert checkpoint["architecture"] == "hstnet-paper-v2"
        assert config["slj"]["from_logits"] is False
        assert all(value.dtype == torch.float32 for value in checkpoint["net"].values() if value.is_floating_point())
        expected_batches = 2 if args.dataset_dir else 1
        assert all(record["train_batches"] == expected_batches and record["val_samples"] == 2
                   for record in records), records
        checkpoint_result = json.loads((output / "evaluate-checkpoint/test_metrics.json").read_text())
        assert math.isclose(checkpoint_result["val_loss"], records[1]["val_loss"], abs_tol=1e-7), (checkpoint_result, records[1])
        assert len(list((output / "evaluate-best/predictions").glob("*.png"))) == 2
        print(json.dumps({"status": "PASS", "size": args.size, "device": args.device,
                          "dataset": str(dataset), "epochs": records, "artifacts": str(output)}, indent=2))


if __name__ == "__main__":
    main()
