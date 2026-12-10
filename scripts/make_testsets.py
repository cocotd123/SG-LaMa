"""Deterministic synthetic test sets from the held-out test volumes.
A: 600 crops of 256 x 256 at training scale (150 per mask family: thin, thick, box, damage)
B: 200 crops of 512 x 512 at training scale (larger field of view)
C: 200 crops of 512 x 512 from 1/2-scale pages (strokes about twice as thick)
D: 300 crops of 256 x 256 with box or woodblock-damage masks covering 30-60% of the crop
Each set is saved as <data_dir>/testset_<X>.npz with img, mask, kind and src (page:y,x)."""
import os, sys, json, argparse
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from sglama import masks


def build(arr, idx, S, n, seed, names, lo=0.03, hi=0.6, types=None):
    rng = np.random.default_rng(seed)
    imgs, ms, kinds, src = [], [], [], []
    order = rng.permutation(len(idx))
    for k in range(n):
        p = idx[order[k % len(idx)]]
        H, W = arr.shape[1:]
        for t in range(50):
            y, x = rng.integers(0, H - S), rng.integers(0, W - S)
            c = np.asarray(arr[p, y:y + S, x:x + S])
            if (c < 128).mean() >= 0.04:
                break
        types_ = types or masks.TYPES
        kd = types_[k % len(types_)]
        m, _ = masks.sample(rng, S, kd, lo, hi)
        imgs.append(c); ms.append(m.astype(np.uint8)); kinds.append(kd); src.append(f'{names[p]}:{y},{x}')
    return dict(img=np.stack(imgs), mask=np.stack(ms), kind=np.array(kinds), src=np.array(src))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data_dir', default='data')
    R = ap.parse_args().data_dir
    a = np.load(f'{R}/test.npy', mmap_mode='r')
    mt = json.load(open(f'{R}/meta.json'))['test']
    names = [n['file'] for n in mt]
    idx = [i for i, m in enumerate(mt) if m['ink'] >= 0.02]
    A = build(a, idx, 256, 600, 11, names)
    B = build(a, idx, 512, 200, 12, names)
    hr = np.load(f'{R}/test_hr.npy', mmap_mode='r')
    hn = json.load(open(f'{R}/test_hr.json'))
    ink = [(np.asarray(hr[i, ::8, ::8]) < 128).mean() for i in range(len(hr))]
    hidx = [i for i in range(len(hr)) if ink[i] >= 0.02]
    C = build(hr, hidx, 512, 200, 13, hn)
    D = build(a, idx, 256, 300, 14, names, 0.3, 0.6, ['box', 'damage'])
    for k, d in (('A', A), ('B', B), ('C', C), ('D', D)):
        np.savez_compressed(f'{R}/testset_{k}.npz', **d)
        r = d['mask'].reshape(len(d['mask']), -1).mean(1)
        print(k, d['img'].shape, 'hole ratio mean %.3f' % r.mean(),
              {t: round(float(r[d['kind'] == t].mean()), 3) for t in masks.TYPES if (d['kind'] == t).any()})


if __name__ == '__main__':
    main()
