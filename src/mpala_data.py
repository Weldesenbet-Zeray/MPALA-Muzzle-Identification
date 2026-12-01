"""PyTorch data: a Dataset that iterates <root>/<animal_id>/ folders, an in-memory array Dataset, and a P x K sampler."""
import random
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class CattleMuzzleDataset(Dataset):
    """Iterates the animal folders of ONE split root (root/<animal_id>/<image>), so an animal can only be read by
    the split whose folder contains it. Returns (image_tensor, class_index, sample_index).
    preprocess: callable on RGB uint8 (e.g. CLAHE + unsharp); transform: torchvision v2 on uint8 CHW tensors."""
    def __init__(self, root, transform=None, class_to_idx=None, preprocess=None):
        self.root, self.transform, self.preprocess = Path(root), transform, preprocess
        self.samples = [(p, a.name) for a in sorted(self.root.iterdir()) if a.is_dir()
                        for p in sorted(a.iterdir()) if p.suffix.lower() in EXTS] if self.root.exists() else []
        self.animal_ids = np.array([a for _, a in self.samples], dtype=object)
        self.keys = [p.stem for p, _ in self.samples]
        self.class_to_idx = class_to_idx or {a: i for i, a in enumerate(sorted(set(self.animal_ids)))}
        self.targets = [self.class_to_idx.get(a, -1) for a in self.animal_ids]

    def __len__(self):
        return len(self.samples)

    def load_rgb(self, i):
        return cv2.cvtColor(cv2.imread(str(self.samples[i][0])), cv2.COLOR_BGR2RGB)

    def __getitem__(self, i):
        img = self.load_rgb(i)
        if self.preprocess is not None:
            img = self.preprocess(img)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
        return (self.transform(x) if self.transform else x), self.targets[i], i


class ArrayDataset(Dataset):
    """Same interface over an (N, H, W, 3) uint8 array or np.memmap (used for the JPEG experiment)."""
    def __init__(self, arr, transform=None, preprocess=None):
        self.arr, self.transform, self.preprocess = arr, transform, preprocess

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        img = np.array(self.arr[i])
        if self.preprocess is not None:
            img = self.preprocess(img)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
        return (self.transform(x) if self.transform else x), -1, i


class PKSampler(Sampler):
    """Batches of P animals x K images (with replacement for animals with < K images) for batch-hard triplet mining."""
    def __init__(self, targets, P, K, n_batches, seed=0):
        self.by_cls = {}
        for i, t in enumerate(targets):
            self.by_cls.setdefault(t, []).append(i)
        self.classes = [c for c, v in self.by_cls.items() if len(v) >= 2]
        self.P, self.K, self.n, self.rng = min(P, len(self.classes)), K, n_batches, random.Random(seed)

    def __len__(self):
        return self.n

    def __iter__(self):
        for _ in range(self.n):
            batch = []
            for c in self.rng.sample(self.classes, self.P):
                idx = self.by_cls[c]
                batch += self.rng.sample(idx, self.K) if len(idx) >= self.K else self.rng.choices(idx, k=self.K)
            yield batch


def worker_init(worker_id):
    # NOTE: never call cv2.setNumThreads() here; it deadlocks in a forked worker. The notebook sets it to 0 at import.
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)