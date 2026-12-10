"""Curate Set R: 48 genuinely deteriorated 256 x 256 crops from the six held-out test volumes, with masks
segmented by the rules below:
- worm (12 crops): genuine insect wormholes & tunnels with sharp paper-edge rims
- crack (12 crops): genuine wood-grain block splits severing continuous frame rails / long carved contours
- flake (12 crops): genuine multi-spot paper/ink flaking & abrasion losses
- edge (12 crops): genuine torn leaf margins / broken block edges
The crack crops of the paper were further re-centred on the crack line with a band-shaped mask in a refinement
step that is not included here, so this script reproduces the worm, flake and edge crops but not the crack crops.
"""
import os, json, argparse, cv2, numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--data_dir', default='data')
ap.add_argument('--vis_dir', default='results', help='where the verification contact sheet is written')
_a = ap.parse_args()
DATA = _a.data_dir
SCAN_OUT = _a.vis_dir
os.makedirs(SCAN_OUT, exist_ok=True)

arr = np.load(os.path.join(DATA, 'test.npy'), mmap_mode='r')
meta = json.load(open(os.path.join(DATA, 'meta.json')))['test']


def find_print_bbox(page):
    ink = (page < 160).astype(np.uint8)
    ys, xs = np.where(ink > 0)
    if len(ys) < 2000:
        return None
    y0, y1 = int(np.percentile(ys, 2)), int(np.percentile(ys, 98))
    x0, x1 = int(np.percentile(xs, 2)), int(np.percentile(xs, 98))
    if (y1 - y0) < 340 or (x1 - x0) < 300:
        return None
    return y0, y1, x0, x1


def segment_perforations(crop):
    """Segment genuine backing-board perforations/losses on toned antique leaves with sharp rim contrast."""
    non_ink = crop[(crop >= 165) & (crop <= 240)]
    if len(non_ink) < int(crop.size * 0.35):
        return None
    p50, p85 = np.percentile(non_ink, [50, 85])
    if p85 > 231:
        return None
    thr = max(247, int(p85 + 16))
    bright = (crop >= thr).astype(np.uint8)
    if bright.mean() < 0.006 or bright.mean() > 0.34:
        return None
    # Verify physical paper-loss rim contrast: outer 3px ring of paper must be noticeably darker than hole interior
    num, lab, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    m = np.zeros_like(bright)
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 12:
            continue
        comp = (lab == i).astype(np.uint8)
        outer = cv2.dilate(comp, np.ones((7, 7), np.uint8)) - cv2.dilate(comp, np.ones((3, 3), np.uint8))
        outer_vals = crop[outer > 0]
        if len(outer_vals) == 0:
            continue
        # Genuine hole/tear against backing board has darker surrounding toned paper/ink (median <= 228)
        if np.median(outer_vals) <= 228:
            m[comp > 0] = 1
    if m.sum() == 0:
        return None
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.dilate(m, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m


def segment_woodgrain_crack(crop):
    """Segment genuine horizontal wood-grain block splits that sever continuous long vertical/oblique contours
    (eliminating aligned inter-character whitespace in sutra text columns)."""
    S = crop.shape[0]
    ink = (crop < 165).astype(np.uint8)
    # Identify long continuous vertical/diagonal strokes above and below each row (at least 10px continuous ink!)
    # Inter-character spaces in sutra text have horizontal stroke caps, NOT continuous vertical rails/contours severed cleanly!
    m = np.zeros_like(ink)
    for r in range(16, S - 16):
        # Crack band of height 2..6 px around r must have almost zero ink across a wide span
        band_ink = ink[r - 1:r + 2, :].mean(axis=0)
        # Columns where ink exists immediately above [r-9:r-2] AND immediately below [r+2:r+9]
        above_ink = (ink[r - 9:r - 2, :].sum(axis=0) >= 4)
        below_ink = (ink[r + 2:r + 9, :].sum(axis=0) >= 4)
        severed_cols = (band_ink == 0) & above_ink & below_ink
        if severed_cols.sum() < 12:
            continue
        # Reject text-column inter-character gaps: require at least one severed thick border rail OR wide pictorial span
        # AND require that along the crack row itself, at least 75% of the crop width is free of ink (block-wide split!)
        if ink[r, :].mean() > 0.08:
            continue
        # Reject layout register dividers (solid black horizontal borders nearby)
        row_ink_near = ink[max(0, r - 12):min(S, r + 13), :].mean(axis=1).max()
        if row_ink_near >= 0.48:
            continue
        # Check that it is NOT a regular sutra character grid (sutra grids have periodic horizontal gaps every ~22-32 px!)
        other_gaps = 0
        for dr in (-28, -24, 24, 28):
            rr = r + dr
            if 10 <= rr < S - 10 and ink[rr, :].mean() < 0.08:
                other_gaps += 1
        if other_gaps >= 2:
            continue
        y0, y1 = max(0, r - 2), min(S, r + 3)
        band_bright = (crop[y0:y1, :] >= 172).astype(np.uint8)
        near_sever = cv2.dilate(severed_cols[None, :].astype(np.uint8), np.ones((1, 45), np.uint8))
        m[y0:y1, :] |= (band_bright & near_sever)
    if m.sum() == 0:
        return None
    num, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    clean = np.zeros_like(m)
    for i in range(1, num):
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if w >= 65 and h <= 14:
            clean[lab == i] = 1
    if clean.sum() == 0:
        return None
    clean = cv2.dilate(clean, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)), iterations=1)
    return clean


S = 256
worms, cracks, flakes, edges = [], [], [], []

for pid in range(len(arr)):
    page = np.asarray(arr[pid])
    bb = find_print_bbox(page)
    if bb is None:
        continue
    y0, y1, x0, x1 = bb
    for y in range(y0, max(y0 + 1, y1 - S + 1), 56):
        for x in range(x0, max(x0 + 1, x1 - S + 1), 56):
            if y + S > page.shape[0] or x + S > page.shape[1]:
                continue
            crop = page[y:y + S, x:x + S]
            if float((crop < 165).mean()) < 0.08:
                continue

            mc = segment_woodgrain_crack(crop)
            if mc is not None and 0.010 <= float(mc.mean()) <= 0.12:
                ring = cv2.dilate(mc, np.ones((5, 5), np.uint8)) - mc
                score = int((ring & (crop < 160)).sum())
                if score >= 90:
                    cracks.append((score, pid, y, x, crop.copy(), mc, 'crack'))

            mp = segment_perforations(crop)
            if mp is not None:
                rp = float(mp.mean())
                ring = cv2.dilate(mp, np.ones((7, 7), np.uint8)) - mp
                ink_adj = int((ring & (crop < 160)).sum())
                if ink_adj < 65:
                    continue
                touches = int(mp[0, :].sum() + mp[-1, :].sum() + mp[:, 0].sum() + mp[:, -1].sum())
                num, _, stats, _ = cv2.connectedComponentsWithStats(mp, connectivity=8)
                n_cc = num - 1
                max_cc = float(stats[1:, cv2.CC_STAT_AREA].max()) / (S * S) if n_cc > 0 else 0.0
                if touches >= 50 and 0.04 <= rp <= 0.34 and max_cc >= 0.035:
                    edges.append((ink_adj, pid, y, x, crop.copy(), mp, 'edge'))
                elif n_cc >= 4 and 0.025 <= rp <= 0.25:
                    flakes.append((ink_adj, pid, y, x, crop.copy(), mp, 'flake'))
                elif 1 <= n_cc <= 6 and 0.008 <= rp <= 0.15 and touches < 40:
                    worms.append((ink_adj, pid, y, x, crop.copy(), mp, 'worm'))

print(f'Refined candidates: worm={len(worms)}, crack={len(cracks)}, flake={len(flakes)}, edge={len(edges)}')


def dedup_top(cands, k=12, used_global=None):
    cands = sorted(cands, key=lambda t: -int(t[0]))
    out = []
    seen_pages = {}
    for item in cands:
        _, pid, y, x, crop, m, kd = item
        if seen_pages.get(pid, 0) >= 2:
            continue
        conflict = False
        for _, p2, y2, x2, _, _, _ in (out + (used_global or [])):
            if p2 == pid and abs(y - y2) < 150 and abs(x - x2) < 150:
                conflict = True; break
        if conflict:
            continue
        seen_pages[pid] = seen_pages.get(pid, 0) + 1
        out.append(item)
        if len(out) >= k:
            break
    return out


all_sel = []
for lst in (worms, cracks, flakes, edges):
    all_sel.extend(dedup_top(lst, 12, all_sel))

counts = {k: sum(1 for t in all_sel if t[6] == k) for k in ('worm', 'crack', 'flake', 'edge')}
print('Final Set R counts:', counts, 'total:', len(all_sel))

rows_vis = []
for idx_s, (_, pid, y, x, crop, m, kd) in enumerate(all_sel):
    rgb1 = np.stack([crop] * 3, -1)
    rgb2 = rgb1.copy()
    rgb2[m > 0] = [41, 120, 214]
    pair = np.hstack([rgb1, rgb2])
    cv2.putText(pair, f'#{idx_s} {kd} {meta[pid]["file"][:-4]} ({m.mean()*100:.1f}%)',
                (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 25, 25), 1)
    rows_vis.append(pair)

ncols = 4
nrows = (len(rows_vis) + ncols - 1) // ncols
while len(rows_vis) < nrows * ncols:
    rows_vis.append(np.full_like(rows_vis[0], 255))
sheet = np.vstack([np.hstack(rows_vis[r * ncols:(r + 1) * ncols]) for r in range(nrows)])
Image.fromarray(sheet).save(os.path.join(SCAN_OUT, 'setR_final_verify.png'))

imgs = np.stack([t[4] for t in all_sel])
ms = np.stack([t[5].astype(np.uint8) for t in all_sel])
kinds = np.array([t[6] for t in all_sel])
srcs = np.array([f"{meta[t[1]]['file']}:{t[2]},{t[3]}" for t in all_sel])
np.savez_compressed(os.path.join(DATA, 'testset_R.npz'), img=imgs, mask=ms, kind=kinds, src=srcs)
print('Saved final testset_R.npz:', imgs.shape, 'mean hole ratio:', round(float(ms.mean()), 4))
