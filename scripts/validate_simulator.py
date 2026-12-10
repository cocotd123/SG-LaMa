"""Quantitative morphological validation of the synthetic woodblock-damage simulator against
genuinely deteriorated historical woodblock prints (Set R, 48 crops across 4 damage mechanisms).
Computes 5 geometric descriptors and Wasserstein-1 distances comparing:
  (1) Real historical damage masks (Set R)
  (2) Proposed woodblock-damage simulator (masks.damage)
  (3) Standard generic LaMa masks (thin/thick random polylines and rectangular boxes)
"""
import os, sys, json, argparse, cv2, numpy as np
from scipy.stats import wasserstein_distance
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from sglama import masks

ap = argparse.ArgumentParser()
ap.add_argument('--data_dir', default='data')
ap.add_argument('--out_dir', default='results')
_a = ap.parse_args()
DATA, OUT = _a.data_dir, _a.out_dir
os.makedirs(OUT, exist_ok=True)


def morph_descriptors(ms):
    """Compute per-mask and per-component morphological descriptors on binary mask stack (N, H, W)."""
    ratios, n_ccs, eccs, align_hv, compact = [], [], [], [], []
    for m in ms:
        mk = (m > 0).astype(np.uint8)
        ratios.append(float(mk.mean()))
        num, lab, stats, _ = cv2.connectedComponentsWithStats(mk, connectivity=8)
        valid_c = 0
        for i in range(1, num):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < 10:
                continue
            valid_c += 1
            comp = (lab == i).astype(np.uint8)
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            perim = float(sum(cv2.arcLength(c, True) for c in cnts))
            compact.append(float((perim ** 2) / max(4.0 * np.pi * area, 1.0)))
            # Second central moments -> eigenvalues & orientation angle
            mom = cv2.moments(comp)
            if mom['m00'] > 0:
                mu20 = mom['mu20'] / mom['m00']
                mu02 = mom['mu02'] / mom['m00']
                mu11 = mom['mu11'] / mom['m00']
                common = np.sqrt((mu20 - mu02) ** 2 + 4 * (mu11 ** 2))
                l1 = max((mu20 + mu02 + common) / 2.0, 1e-6)
                l2 = max((mu20 + mu02 - common) / 2.0, 0.0)
                ecc = float(np.sqrt(max(0.0, 1.0 - l2 / l1)))
                eccs.append(ecc)
                if ecc >= 0.55:
                    theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)
                    # |cos(2*theta)| = 1 for horizontal/vertical (wood-grain aligned), 0 for 45-deg diagonal
                    align_hv.append(float(abs(np.cos(2 * theta))))
        n_ccs.append(float(valid_c))
    return dict(
        hole_ratio=np.array(ratios),
        n_components=np.array(n_ccs),
        eccentricity=np.array(eccs),
        axis_alignment=np.array(align_hv),
        boundary_complexity=np.array(compact),
    )


dR = np.load(os.path.join(DATA, 'testset_R.npz'))
real_desc = morph_descriptors(dR['mask'])

# Subtype breakdown on Set R vs synthetic subtypes
rng = np.random.default_rng(2026)
syn_wb = np.stack([masks.sample(rng, 256, kind='damage', lo=0.01, hi=0.36)[0] for _ in range(300)])
syn_generic = np.stack([masks.sample(rng, 256, kind=rng.choice(['thin', 'thick', 'box']), lo=0.01, hi=0.36)[0] for _ in range(300)])

wb_desc = morph_descriptors(syn_wb)
gen_desc = morph_descriptors(syn_generic)

report = {'descriptors': {}, 'by_real_subtype': {}}
for k in real_desc:
    r_v, w_v, g_v = real_desc[k], wb_desc[k], gen_desc[k]
    scale = max(float(np.std(r_v)), 1e-6)
    w1_wb = float(wasserstein_distance(r_v, w_v) / scale)
    w1_gen = float(wasserstein_distance(r_v, g_v) / scale)
    report['descriptors'][k] = {
        'real_mean_sd': [round(float(r_v.mean()), 3), round(float(r_v.std()), 3)],
        'real_med_iqr': [round(float(np.median(r_v)), 3), round(float(np.percentile(r_v, 75) - np.percentile(r_v, 25)), 3)],
        'sim_wb_mean_sd': [round(float(w_v.mean()), 3), round(float(w_v.std()), 3)],
        'sim_wb_med_iqr': [round(float(np.median(w_v)), 3), round(float(np.percentile(w_v, 75) - np.percentile(w_v, 25)), 3)],
        'generic_mean_sd': [round(float(g_v.mean()), 3), round(float(g_v.std()), 3)],
        'norm_W1_sim_vs_real': round(w1_wb, 3),
        'norm_W1_generic_vs_real': round(w1_gen, 3),
    }

for kd in ('worm', 'crack', 'flake', 'edge'):
    sub_m = dR['mask'][dR['kind'] == kd]
    sd = morph_descriptors(sub_m)
    report['by_real_subtype'][kd] = {
        'count': int(len(sub_m)),
        'hole_ratio_pct': round(float(sd['hole_ratio'].mean() * 100), 2),
        'n_components': round(float(sd['n_components'].mean()), 2),
        'eccentricity': round(float(sd['eccentricity'].mean()), 3),
        'axis_alignment': round(float(sd['axis_alignment'].mean()), 3) if len(sd['axis_alignment']) else None,
        'boundary_complexity': round(float(sd['boundary_complexity'].mean()), 2),
    }

np.savez_compressed(os.path.join(OUT, 'sim_validation_arrays.npz'),
                    **{f'real_{k}': v for k, v in real_desc.items()},
                    **{f'wb_{k}': v for k, v in wb_desc.items()},
                    **{f'gen_{k}': v for k, v in gen_desc.items()})
json.dump(report, open(os.path.join(OUT, 'sim_validation.json'), 'w'), indent=2)
print(json.dumps(report, indent=2))
