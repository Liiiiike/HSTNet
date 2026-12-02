import math

import torch
from torch import nn
from torch.nn import functional as F


def SoftIoULoss(pred, target):
    pred = torch.sigmoid(pred.float())
    target = target.float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - intersection
    return 1 - ((intersection + 1e-8) / (union + 1e-8)).mean()


class SLJLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7,
                 focal_alpha=0.25, focal_gamma=2.0, scale_alpha=1.0,
                 scale_beta=1.0, eps=1e-8, from_logits=False):
        super().__init__()
        self.settings = dict(alpha=alpha, beta=beta,
                             focal_alpha=focal_alpha, focal_gamma=focal_gamma,
                             scale_alpha=scale_alpha, scale_beta=scale_beta, eps=eps,
                             from_logits=from_logits)
        if any(value < 0 or not math.isfinite(value) for key, value in self.settings.items() if key not in ("eps", "from_logits")):
            raise ValueError("SLJ coefficients must be finite and nonnegative")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("SLJ eps must be finite and positive")

    def components(self, logits, target, scale_alpha=None, scale_beta=None):
        logits, target = logits.float(), target.float()
        if logits.shape != target.shape or logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError("SLJ expects matching binary logits and targets of shape [B, 1, H, W]")
        probability = logits.sigmoid() if self.settings["from_logits"] else logits
        dims = (1, 2, 3)
        eps = self.settings["eps"]
        pred_area = probability.sum(dims)
        true_area = target.sum(dims)
        intersection = (probability * target).sum(dims)
        iou = (intersection + eps) / (pred_area + true_area - intersection + eps)
        relative_difference = (pred_area - true_area).abs() / (torch.maximum(pred_area, true_area) + eps)
        scale_alpha = self.settings["scale_alpha"] if scale_alpha is None else scale_alpha
        scale_beta = self.settings["scale_beta"] if scale_beta is None else scale_beta
        scale_weight = scale_alpha * torch.exp(-scale_beta * relative_difference)
        scale = (1 - scale_weight * iou).mean()

        height, width = logits.shape[-2:]
        x = torch.arange(width, device=logits.device, dtype=logits.dtype).view(1, 1, 1, width)
        y = torch.arange(height, device=logits.device, dtype=logits.dtype).view(1, 1, height, 1)
        pred_x = (probability * x).sum(dims) / pred_area.clamp_min(eps)
        pred_y = (probability * y).sum(dims) / pred_area.clamp_min(eps)
        true_x = (target * x).sum(dims) / true_area.clamp_min(eps)
        true_y = (target * y).sum(dims) / true_area.clamp_min(eps)
        angle = (4 / math.pi ** 2) * (torch.atan(pred_y / (pred_x + eps)) -
                                     torch.atan(true_y / (true_x + eps))).square()
        pred_length = torch.sqrt(pred_x.square() + pred_y.square() + eps)
        true_length = torch.sqrt(true_x.square() + true_y.square() + eps)
        length_ratio = torch.minimum(pred_length, true_length) / (torch.maximum(pred_length, true_length) + eps)
        location = ((1 - length_ratio + angle) * (true_area > 0)).mean()


        bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none")
               if self.settings["from_logits"] else F.binary_cross_entropy(probability, target, reduction="none"))
        p_t = target * probability + (1 - target) * (1 - probability)

        focal = (self.settings["focal_alpha"] * (1 - p_t).pow(self.settings["focal_gamma"]) * bce).mean()
        return {"scale": scale, "location": location, "focal": focal}

    def forward(self, logits, target, warm_epoch=0, epoch=100, with_shape=True,
                alpha=None, beta=None, *, joint=None):

        if joint is None:
            joint = epoch > warm_epoch
        if not joint:
            probability = logits.float().sigmoid() if self.settings["from_logits"] else logits.float()
            intersection = (probability * target).sum((1, 2, 3))
            union = (probability + target).sum((1, 2, 3)) - intersection
            eps = self.settings["eps"]
            return 1 - ((intersection + eps) / (union + eps)).mean()
        terms = self.components(logits, target, scale_alpha=alpha, scale_beta=beta)
        if not with_shape:
            return terms["scale"]
        return (terms["scale"] + self.settings["alpha"] * terms["location"] +
                self.settings["beta"] * terms["focal"])







def deep_supervision_loss(masks, pred, target, criterion=None, joint=True):
    if criterion is None:
        criterion = SLJLoss(from_logits=False)
    return sum(criterion(logits, target, joint=joint) for logits in [pred, *masks])
