"""Build the page arrays from scanned volumes of Chinese Buddhist woodblock prints (中国佛教版画).

Expected layout: <scan_dir>/<volume folder containing '第<N>卷'>/*.jpg

Sampling: 110 random pages per volume (Python `random`, seed 2026), grayscale, 1/4 scale (794 x 1122).
Split by volume: test 3, 12, 19, 26, 33, 40; validation 15, 37; training = the other 30 volumes.
Also writes 1/2-scale (1588 x 2244) copies of the first 40 sorted pages of each test volume (Set C).

Outputs in <data_dir>: train.npy, val.npy, test.npy, meta.json, test_hr.npy, test_hr.json
"""
import os, glob, random, json, argparse, re
import numpy as np
from PIL import Image

TEST = [3, 12, 19, 26, 33, 40]
VAL = [15, 37]


def vol_id(name):
    return int(re.search(r'第\s*(\d+)\s*卷', name).group(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scan_dir', required=True)
    ap.add_argument('--data_dir', default='data')
    a = ap.parse_args()
    D = a.data_dir
    os.makedirs(D, exist_ok=True)
    random.seed(2026)
    vols = sorted([v for v in os.listdir(a.scan_dir) if re.search(r'第\s*\d+\s*卷', v)], key=vol_id)
    sel = {}
    for v in vols:
        fs = sorted(glob.glob(os.path.join(a.scan_dir, v, '*.jpg')))
        sel[vol_id(v)] = (v, random.sample(fs, min(110, len(fs))))
    meta = {}
    for split in ['train', 'val', 'test']:
        items = []
        for vid in sorted(sel):
            s = 'test' if vid in TEST else 'val' if vid in VAL else 'train'
            if s == split:
                for f in sorted(sel[vid][1]):
                    items.append((vid, f))
        arr = np.lib.format.open_memmap(os.path.join(D, f'{split}.npy'), mode='w+', dtype=np.uint8, shape=(len(items), 1122, 794))
        mm = []
        for i, (vid, f) in enumerate(items):
            im = Image.open(f); im.draft('L', (im.size[0] // 4, im.size[1] // 4)); im = im.convert('L').resize((794, 1122), Image.LANCZOS)
            x = np.asarray(im); arr[i] = x
            pid = os.path.splitext(f)[0].rsplit('_', 1)[1]
            mm.append({'file': f'v{vid:02d}_{pid}.jpg', 'ink': float((x < 128).mean())})
        arr.flush(); del arr
        meta[split] = mm
        print(split, len(items), flush=True)
    json.dump(meta, open(os.path.join(D, 'meta.json'), 'w'))
    hr = []
    for vid in TEST:
        fs = sorted(sel[vid][1])
        names = sorted([(f'v{vid:02d}_' + os.path.splitext(f)[0].rsplit('_', 1)[1] + '.jpg', f) for f in fs])[:40]
        hr += names
    arr = np.lib.format.open_memmap(os.path.join(D, 'test_hr.npy'), mode='w+', dtype=np.uint8, shape=(len(hr), 2244, 1588))
    for i, (n, f) in enumerate(hr):
        im = Image.open(f); im.draft('L', (im.size[0] // 2, im.size[1] // 2)); arr[i] = np.asarray(im.convert('L').resize((1588, 2244), Image.LANCZOS))
    arr.flush(); del arr
    json.dump([n for n, f in hr], open(os.path.join(D, 'test_hr.json'), 'w'))
    print('hr', len(hr), flush=True)


if __name__ == '__main__':
    main()
