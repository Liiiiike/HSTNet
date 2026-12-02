import sys
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.HSTNet import HSTNet, get_CTranS_config
from model.loss import SLJLoss, deep_supervision_loss
from utils.data import IRSTD_Dataset
from utils.metric import SegmentationMetrics
from utils.util import load_weights, weights_init_kaiming


class PipelineTests(unittest.TestCase):
    def test_slj_matches_hand_calculated_scale_location_and_focal_terms(self):
        # Four pixels with p=1/4 and one target at (1,1) give IoU=1/7.
        logits = torch.full((1, 1, 2, 2), -math.log(3), requires_grad=True)
        target = torch.zeros_like(logits)
        target[:, :, 1, 1] = 1
        criterion = SLJLoss(from_logits=True)
        terms = criterion.components(logits, target)
        self.assertAlmostEqual(terms["scale"].item(), 6 / 7, places=6)
        eps = 1e-8
        # Area-normalized centroids: prediction (.5,.5), target (1,1).
        expected_location = 1 - math.sqrt(0.5 + eps) / (math.sqrt(2 + eps) + eps)
        expected_focal = -0.25 * (0.75 ** 2 * math.log(0.25) + 3 * 0.25 ** 2 * math.log(0.75)) / 4
        self.assertAlmostEqual(terms["location"].item(), expected_location, places=6)
        self.assertAlmostEqual(terms["focal"].item(), expected_focal, places=6)
        expected_joint = 6 / 7 + 0.3 * expected_location + 0.7 * expected_focal
        self.assertAlmostEqual(criterion(logits, target).item(), expected_joint, places=6)
        self.assertAlmostEqual(criterion(logits, target, joint=False).item(), 6 / 7, places=6)
        source_named_loss = SLJLoss(from_logits=True)
        self.assertAlmostEqual(source_named_loss(logits, target, 5, 6).item(), expected_joint, places=6)
        self.assertAlmostEqual(source_named_loss(logits, target, 5, 5).item(), 6 / 7, places=6)
        self.assertAlmostEqual(source_named_loss(logits, target, with_shape=False).item(), 6 / 7, places=6)
        criterion(logits, target).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_slj_stays_finite_for_empty_full_masks_and_extreme_logits(self):
        criterion = SLJLoss(from_logits=True)
        for value in (-1000.0, 1000.0):
            for foreground in (0.0, 1.0):
                with self.subTest(logit=value, foreground=foreground):
                    logits = torch.full((2, 1, 8, 8), value, requires_grad=True)
                    target = torch.full_like(logits, foreground)
                    loss = criterion(logits, target)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    self.assertTrue(torch.isfinite(logits.grad).all())

    def test_sparse_attention_backward_and_checkpoint_roundtrip(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        model = HSTNet(get_CTranS_config(), img_size=64)
        model.apply(weights_init_kaiming)
        image = torch.randn(2, 3, 64, 64)
        target = torch.zeros(2, 1, 64, 64)
        target[:, :, 12:15, 12:15] = 1
        optimizer = torch.optim.Adagrad(model.parameters(), lr=0.05)
        before = model.outc.weight.detach().clone()
        masks, pred = model(image, False)
        self.assertEqual(len(masks), 0)
        masks, pred = model(image, True)
        self.assertEqual(len(masks), 5)
        self.assertEqual(tuple(pred.shape), (2, 1, 64, 64))
        self.assertTrue(all(mask.shape == target.shape for mask in masks))
        loss = deep_supervision_loss(masks, pred, target)
        loss.backward()
        for name in ("outc.weight", "outconv.weight", "mtc.encoder.layer.0.channel_attn.q1.weight",
                     "mtc.encoder.layer.0.channel_attn.q4.weight", "mda1.in_conv.weight"):
            gradient = dict(model.named_parameters())[name].grad
            self.assertIsNotNone(gradient, name)
            self.assertTrue(torch.isfinite(gradient).all(), name)
            self.assertGreater(gradient.abs().sum().item(), 0, name)
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(before, model.outc.weight))
        model.eval()
        with torch.no_grad():
            _, expected = model(image, False)
        with tempfile.TemporaryDirectory() as directory:
            for wrapped in (False, True):
                path = Path(directory) / "weights.pkl"
                state = model.state_dict()
                torch.save({"net": state} if wrapped else state, path)
                restored = HSTNet(get_CTranS_config(), img_size=64).eval()
                load_weights(restored, path, "cpu")
                with torch.no_grad():
                    _, actual = restored(image, False)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_metrics_probability_threshold_and_unmatched_equal_area(self):
        labels = torch.zeros(1, 1, 16, 16)
        labels[:, :, 2:4, 2:4] = 1
        probabilities = labels.clone()
        probabilities[:, :, 10:12, 10:12] = 1
        logits = torch.where(probabilities > 0, 10.0, -10.0)
        metric = SegmentationMetrics(from_logits=True)
        metric.update(logits, labels)
        result = metric.get()
        self.assertEqual(result["mIoU"], 0.5)
        self.assertEqual(result["Pd"], 1.0)
        self.assertEqual(result["Fa"], 4 / 256)
        perfect = SegmentationMetrics(from_logits=True)
        perfect.update(torch.where(labels > 0, 10.0, -10.0), labels)
        self.assertEqual(perfect.get()["mIoU"], 1.0)
        self.assertEqual(perfect.get()["Fa"], 0.0)

    def test_split_formats_binary_masks_and_test_only_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "masks").mkdir()
            Image.fromarray(np.zeros((51, 65, 3), dtype=np.uint8)).save(root / "images/a.jpg")
            mask = np.zeros((51, 65), dtype=np.uint8)
            mask[20:24, 30:34] = 1
            Image.fromarray(mask).save(root / "masks/a.png")
            (root / "trainval.txt").write_text("a.jpg\n")
            (root / "test.txt").write_text("a\n")
            args = SimpleNamespace(dataset_dir=directory, crop_size=32, eval_size=0,
                                   no_augment=True, train_split=None, val_split=None)
            data, target, size, name = IRSTD_Dataset(args, "train")[0]
            self.assertEqual(tuple(data.shape), (3, 32, 32))
            self.assertEqual(size, (65, 51))
            self.assertEqual(name, "a")
            self.assertEqual(set(target.unique().tolist()), {0.0, 1.0})
            (root / "trainval.txt").unlink()
            self.assertEqual(len(IRSTD_Dataset(args, "val")), 1)
            val_image, val_mask, _, _ = IRSTD_Dataset(args, "val")[0]
            self.assertEqual(tuple(val_image.shape), (3, 64, 80))
            self.assertEqual(val_mask[:, 51:, :].sum().item(), 0)
            (root / "img_idx").mkdir()
            (root / "img_idx/train.txt").write_text("a\n")
            self.assertEqual(len(IRSTD_Dataset(args, "train")), 1)

    def test_same_centroid_has_no_location_penalty_and_fa_counts_extra_pixels(self):
        target = torch.zeros(1, 1, 7, 7)
        target[:, :, 2:5, 2:5] = 1
        prediction = torch.zeros_like(target)
        prediction[:, :, 3, 3] = 1
        terms = SLJLoss(from_logits=False).components(prediction, target)
        self.assertLess(terms["location"].item(), 1e-6)
        metric = SegmentationMetrics()
        metric.update(target, prediction)
        self.assertEqual(metric.get()["Pd"], 1.0)
        self.assertAlmostEqual(metric.get()["Fa"], 8 / 49)

    def test_paper_graph_queries_parallel_msde_and_sigmoid_before_fusion(self):
        torch.set_num_threads(2)
        model = HSTNet().eval()
        captured = {}
        hooks = []
        for i, name in enumerate(("inc", "down_encoder1", "down_encoder2", "down_encoder3"), 1):
            hooks.append(getattr(model, name).register_forward_hook(
                lambda module, inputs, output, i=i: captured.update({f"e{i}": output})))
            hooks.append(getattr(model, f"mda{i}").register_forward_pre_hook(
                lambda module, inputs, i=i: captured.update({f"m{i}": inputs[0]})))
        hooks.append(model.gt_conv5.register_forward_hook(lambda m, inp, out: captured.update(native=out)))
        hooks.append(model.outconv.register_forward_pre_hook(lambda m, inp: captured.update(fusion=inp[0])))
        attention = model.mtc.encoder.layer[0].channel_attn
        for i in range(1, 5):
            layer = getattr(attention, f"q{i}")
            self.assertEqual(layer.groups, layer.in_channels)
            hooks.append(layer.register_forward_hook(
                lambda m, inp, out, i=i: captured.update({f"q{i}": out})))
        calls = []
        hooks.append(attention.attn_layer.register_forward_pre_hook(lambda m, inp: calls.append(inp)))
        with torch.no_grad():
            masks, prediction = model(torch.randn(1, 3, 64, 64))
        for hook in hooks:
            hook.remove()
        self.assertTrue(all(captured[f"e{i}"] is captured[f"m{i}"] for i in range(1, 5)))
        keys = torch.cat([captured[f"q{i}"].reshape(1, 1, -1, 16) for i in range(1, 5)], dim=2)
        torch.testing.assert_close(calls[0][1], keys)
        self.assertEqual(calls[0][1].data_ptr(), calls[0][2].data_ptr())
        torch.testing.assert_close(calls[0][1], calls[0][2])
        expected = torch.nn.functional.interpolate(captured["native"].sigmoid(), size=(64, 64),
                                                   mode="bilinear", align_corners=False)
        torch.testing.assert_close(masks[0], expected)
        torch.testing.assert_close(captured["fusion"], torch.cat([*reversed(masks[:4]), prediction], 1))
        self.assertTrue(all((p >= 0).all() and (p <= 1).all() for p in [prediction, *masks]))
        self.assertTrue(all(isinstance(block.activation, torch.nn.LeakyReLU)
                            for block in model.up_decoder1.nConvs))


if __name__ == "__main__":
    unittest.main()
