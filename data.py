"""Training/validation crop sampler over the page arrays produced by scripts/prepare_data.py."""
import os, json
import numpy as np
import torch
from torch.utils.data import Dataset
from . import masks
from .pde import ns_fill
from .metrics import ink_map


class Crops(Dataset):
    """Random S x S crops (>= 4% ink) with a mask from `masks.sample`.
    The RNG is keyed on (seed, sample index), so batches are reproducible for any number of workers."""

    def __init__(self, data_dir, split, S, n, seed=0, fixed=False, need_ns=True, need_ink=True):
        self.data_dir, self.split, self.S, self.n, self.seed, self.fixed = data_dir, split, S, n, seed, fixed
        self.need_ns, self.need_ink = need_ns, need_ink
        meta = json.load(open(os.path.join(data_dir, 'meta.json')))[split]
        self.idx = [i for i, m in enumerate(meta) if m['ink'] >= 0.02]
        self.a = None

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        if self.a is None:
            self.a = np.load(os.path.join(self.data_dir, f'{self.split}.npy'), mmap_mode='r')
        rng = np.random.default_rng((self.seed + (0 if self.fixed else 100000), k))
        S = self.S
        H, W = self.a.shape[1:]
        for _ in range(20):
            p = self.idx[rng.integers(len(self.idx))]
            y, x = rng.integers(0, H - S), rng.integers(0, W - S)
            c = np.asarray(self.a[p, y:y + S, x:x + S])
            if (c < 128).mean() >= 0.04:
                break
        if not self.fixed and rng.random() < 0.5:
            c = c[:, ::-1]
        c = np.ascontiguousarray(c)
        m, _ = masks.sample(rng, S)
        ink_t = torch.from_numpy(ink_map(c))[None] if self.need_ink else torch.zeros((1, 1, 1), dtype=torch.float32)
        ns_t = torch.from_numpy(ns_fill(c, m))[None] if self.need_ns else torch.zeros((1, 1, 1), dtype=torch.float32)
        return (torch.from_numpy(c.astype(np.float32) / 255.)[None],
                torch.from_numpy(m)[None], ink_t, ns_t)
