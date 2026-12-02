import numpy as np
from skimage import measure


class SegmentationMetrics:
    def __init__(self, threshold=0.5, bins=10, from_logits=False):
        self.threshold = threshold
        self.from_logits = from_logits
        self.thresholds = np.linspace(0, 1, bins + 1)
        self.intersection = self.union = self.pixels = self.targets = self.matches = self.false_area = 0
        self.tp = np.zeros(bins + 1, dtype=np.float64)
        self.fp = np.zeros(bins + 1, dtype=np.float64)
        self.positive = self.negative = 0

    def update(self, logits, labels):
        predictions = logits.detach().float()
        probabilities = (predictions.sigmoid() if self.from_logits else predictions).cpu().numpy()[:, 0]
        targets = labels.detach().cpu().numpy()[:, 0] > 0.5
        for probability, target in zip(probabilities, targets):
            pred = probability > self.threshold
            self.intersection += int(np.logical_and(pred, target).sum())
            self.union += int(np.logical_or(pred, target).sum())
            self.pixels += target.size
            self.positive += int(target.sum())
            self.negative += int((~target).sum())
            for i, threshold in enumerate(self.thresholds):
                selected = probability > threshold
                self.tp[i] += np.logical_and(selected, target).sum()
                self.fp[i] += np.logical_and(selected, ~target).sum()
            pred_regions = measure.regionprops(measure.label(pred, connectivity=2))
            true_regions = measure.regionprops(measure.label(target, connectivity=2))
            self.targets += len(true_regions)
            matched = set()
            for region in true_regions:
                candidates = [(float(np.linalg.norm(np.asarray(region.centroid) - other.centroid)), i)
                              for i, other in enumerate(pred_regions) if i not in matched]
                if candidates:
                    distance, index = min(candidates)
                    if distance < 3:
                        matched.add(index)
            self.matches += len(matched)
            self.false_area += int(np.logical_and(pred, ~target).sum())

    def get(self):
        return {"mIoU": self.intersection / max(self.union, 1),
                "Pd": self.matches / max(self.targets, 1),
                "Fa": self.false_area / max(self.pixels, 1),
                "Fa_per_million": self.false_area / max(self.pixels, 1) * 1e6,
                "target_count": self.targets, "matched_target_count": self.matches,
                "pixel_count": self.pixels}

    def roc(self):
        return {"thresholds": self.thresholds, "tpr": self.tp / max(self.positive, 1),
                "fpr": self.fp / max(self.negative, 1)}
