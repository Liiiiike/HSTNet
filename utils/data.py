from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset


class IRSTD_Dataset(Dataset):
    def __init__(self, args, mode="train"):
        if mode not in ("train", "val"):
            raise ValueError(f"Unknown dataset mode: {mode}")
        self.root = Path(args.dataset_dir).expanduser().resolve()
        self.mode = mode
        self.eval_size = args.eval_size
        self.crop_size = args.crop_size
        self.augment = not args.no_augment
        explicit = args.train_split if mode == "train" else args.val_split
        candidates = (["img_idx/train.txt", "trainval.txt", "train.txt", "img_idx/trainval.txt"]
                      if mode == "train" else ["img_idx/test.txt", "test.txt", "val.txt"])
        if explicit:
            split = Path(explicit)
            self.list_path = split if split.is_absolute() else self.root / split
        else:
            self.list_path = next((self.root / p for p in candidates if (self.root / p).is_file()), None)
            if self.list_path is None:
                raise FileNotFoundError(f"No {mode} split in {self.root}; tried {candidates}")
        self.names = [line.strip() for line in self.list_path.read_text().splitlines()
                      if line.strip() and not line.lstrip().startswith("#")]
        if not self.names:
            raise ValueError(f"Empty split: {self.list_path}")
        self.samples = [(self._resolve("images", name), self._resolve("masks", name))
                        for name in self.names]

    def _resolve(self, folder, name):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Split entries must be relative image names: {name}")
        base = self.root / folder / relative
        candidates = ([base] if base.suffix else []) + [
            base.with_suffix(ext) for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")]
        for path in candidates:
            if path.is_file():
                return path
        raise FileNotFoundError(f"Missing {folder} file for {name!r} under {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with Image.open(mask_path) as source:

            mask = Image.fromarray((np.asarray(source.convert("L")) > 0).astype(np.uint8) * 255)
        if image.size != mask.size:
            raise ValueError(f"Image/mask dimensions differ: {image_path}, {mask_path}")
        original_size = image.size  # width, height, as required by PIL.resize
        if self.mode == "train":
            image, mask = self._sync_transform(image, mask)
        elif self.eval_size:
            size = self.eval_size
            image = image.resize((size, size), Image.Resampling.BILINEAR)
            mask = mask.resize((size, size), Image.Resampling.NEAREST)
        else:
            width, height = image.size
            border = (0, 0, max(32, (width + 15) // 16 * 16) - width,
                      max(32, (height + 15) // 16 * 16) - height)
            image, mask = ImageOps.expand(image, border=border), ImageOps.expand(mask, border=border)
        image = np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
        # Preserve the supplied local data.py normalization for all three channels.
        image = torch.from_numpy((image - 0.485) / 0.229)
        mask = torch.from_numpy((np.asarray(mask) > 0).astype(np.float32).copy()).unsqueeze(0)
        return image, mask, original_size, Path(self.names[index]).stem

    def _sync_transform(self, image, mask):
        width, height = image.size
        border = (0, 0, max(0, self.crop_size - width), max(0, self.crop_size - height))
        image, mask = ImageOps.expand(image, border=border), ImageOps.expand(mask, border=border)
        width, height = image.size
        left = random.randint(0, width - self.crop_size) if self.augment else (width - self.crop_size) // 2
        top = random.randint(0, height - self.crop_size) if self.augment else (height - self.crop_size) // 2
        box = (left, top, left + self.crop_size, top + self.crop_size)
        image, mask = image.crop(box), mask.crop(box)
        return image, mask
