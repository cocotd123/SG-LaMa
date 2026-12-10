"""Restore a single scanned page or crop with a trained model.

  python scripts/restore.py --image page.png --mask mask.png --ckpt weights/ours_G.pt --out restored.png

The image is converted to grayscale. The mask is a same-sized image whose nonzero pixels mark missing
regions. Known pixels are copied unchanged into the output.
"""
import os, sys, argparse
import numpy as np, cv2, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from sglama import models
from sglama.inference import load_model, restore


def imread_gray(path):
    # np.fromfile + imdecode handles non-ASCII paths on Windows
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise SystemExit(f'cannot read {path}')
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--image', required=True)
    ap.add_argument('--mask', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--model', default='ours', choices=sorted(models.CONFIGS),
                    help='architecture of the checkpoint: ours (SG-LaMa), ours_noloss (SG-LaMa-P), lama, ...')
    ap.add_argument('--out', default='restored.png')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    img = imread_gray(a.image)
    mask = imread_gray(a.mask)
    if mask.shape != img.shape:
        raise SystemExit(f'mask size {mask.shape[::-1]} differs from image size {img.shape[::-1]}')
    G = load_model(a.model, a.ckpt, device=a.device)
    out = restore(G, img, mask, device=a.device)
    ext = os.path.splitext(a.out)[1] or '.png'
    cv2.imencode(ext, out)[1].tofile(a.out)
    print(f'saved {a.out} ({out.shape[1]} x {out.shape[0]}, {100 * (mask > 0).mean():.1f}% restored)')


if __name__ == '__main__':
    main()
