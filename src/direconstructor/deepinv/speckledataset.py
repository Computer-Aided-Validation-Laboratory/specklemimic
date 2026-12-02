"""
DeepInverse dataset for the speckle datasets rendered by datasetgen/planexecutor.py.

Reads <split>/manifest.csv, so every distorted image (y) is paired with its clean truth (x).
deepinv.datasets.ImageFolder cannot do this: it pairs two globs by sorted position and needs
equal counts, but here one truth is shared by many variants.
"""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import deepinv as dinv


class SpeckleDataset(dinv.datasets.ImageDataset):
    """
    One item per distorted image: {"x": clean, "y": distorted}, each a float tensor of shape
    (1, H, W) in [0, 1].

    root:     a split folder holding manifest.csv (e.g. out/rung1/train).
    mutation: optional suffix prefix filter, e.g. "A" (seen) or "B" (unseen) in a test split.
    transform: optional callable applied to x and y (same random state for both).
    """

    def __init__(self, root, mutation=None, transform=None):
        super().__init__(use_dict_output=True)
        self.root = Path(root)
        self.transform = transform
        with (self.root / "manifest.csv").open(newline="", encoding="utf-8") as file:
            self.rows = [
                row for row in csv.DictReader(file)
                if row["kind"] == "variant" and (mutation is None or row["suffix"].startswith(mutation))
            ]
        if not self.rows:
            raise ValueError(f"no variants in {self.root / 'manifest.csv'} (mutation={mutation!r})")

    def __len__(self):
        return len(self.rows)

    def load(self, relative_path):
        #The BMPs are RGB with three identical channels: read one channel, scale to [0, 1].
        image = np.asarray(Image.open(self.root / relative_path).convert("L"), dtype=np.float32) / 255.0
        return torch.from_numpy(image).unsqueeze(0)

    def __getitem__(self, index):
        row = self.rows[index]
        x = self.load(row["truth_image"])
        y = self.load(row["image"])
        if self.transform is not None:
            state = torch.get_rng_state()
            x = self.transform(x)
            torch.set_rng_state(state)
            y = self.transform(y)
        return {"x": x, "y": y}

    def coefficients(self, index):
        """
        Distortion coefficients actually drawn for item `index` (labels; not used by the model).
        """
        row = self.rows[index]
        return {name: float(row[f"distort_{name}"]) for name in ("k1", "k2", "k3")}
