"""Aggregate the evaluation outputs into one JSON file used for the paper's tables: per-set means and SDs,
per-mask-family means on Set A, three-seed means and SDs, paired Wilcoxon signed-rank p-values, the
PDE-prior transfer tests, validation curves parsed from the training logs, and the simulator, Set R, OCR
and complexity results.

Output: <results_dir>/all_tables.json
"""
import os, re, json, argparse
import numpy as np
from scipy.stats import wilcoxon

METS = ['psnr', 'psnr_hole', 'ssim', 'l1', 'lpips', 'gmsd', 'ef1', 'skf1', 'iou']
ALL_METHODS = ['telea', 'ns', 'biharmonic', 'gated', 'aot', 'mat', 'ddpm', 'lama',
               'lama_ns', 'aot_ns', 'ours', 'ours_noloss', 'ours_noprior', 'ours_nogate',
               'ours_nostruct', 'ours_gradonly', 'ours_fflonly',
               'lama_s1', 'lama_s2', 'ours_s1', 'ours_s2', 'ours_noloss_s1', 'ours_noloss_s2',
               'lama_20k', 'ours_20k', 'ours_noloss_20k']
# (curve name, training log); the seed-1 logs cover the 20k-iteration continuation
VAL_LOGS = [('gated', 'gated'), ('aot', 'aot'), ('mat', 'mat'), ('ddpm', 'ddpm'),
            ('lama_s0', 'lama'), ('ours_s0', 'ours'), ('ours_noloss_s0', 'ours_noloss'),
            ('ours_noprior', 'ours_noprior'), ('lama_ns', 'lama_ns'), ('aot_ns', 'aot_ns'),
            ('lama_s1_20k', 'lama_s1'), ('ours_s1_20k', 'ours_s1'), ('ours_noloss_s1_20k', 'ours_noloss_s1'),
            ('lama_s2', 'lama_s2'), ('ours_s2', 'ours_s2'), ('ours_noloss_s2', 'ours_noloss_s2')]


def load_csv(out, s, m):
    p = os.path.join(out, f'{s}_{m}.csv')
    if not os.path.exists(p):
        return None
    lines = open(p).read().strip().split('\n')
    ks = lines[0].split(',')
    rows = [dict(zip(ks, l.split(','))) for l in lines[1:]]
    d = {k: np.array([float(r[k]) for r in rows]) for k in ks if k != 'kind'}
    d['kind'] = np.array([r['kind'] for r in rows])
    return d


def w_pval(a, b):
    try:
        return float(wilcoxon(a, b).pvalue)
    except ValueError:  # identical samples
        return 1.0


def load_json(path, **kw):
    return json.load(open(path, **kw)) if os.path.exists(path) else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results_dir', default='results')
    ap.add_argument('--runs_dir', default='runs', help='directory with the training logs')
    a = ap.parse_args()
    OUT = a.results_dir
    sl = load_json(os.path.join(OUT, 'setlevel.json'))

    summary, per_kind_A = {}, {}
    for s in 'ABCD':
        for m in ALL_METHODS:
            d = load_csv(OUT, s, m)
            if d is None:
                continue
            entry = {k: {'mean': float(d[k].mean()), 'std': float(d[k].std())} for k in METS if k in d}
            if f'{s}_{m}' in sl:
                entry['fid'] = {'mean': float(sl[f'{s}_{m}']['fid']), 'std': 0.0}
                entry['kid'] = {'mean': float(sl[f'{s}_{m}']['kid']), 'std': 0.0}
            summary[f'{s}_{m}'] = entry
            if s == 'A':
                keys = ('psnr', 'psnr_hole', 'ef1', 'skf1', 'iou', 'lpips')
                per_kind_A[m] = {kd: {k: float(d[k][d['kind'] == kd].mean()) for k in keys}
                                 for kd in ('thin', 'thick', 'box', 'damage')}
                per_kind_A[m]['std_3fams'] = {k: float(d[k][d['kind'] != 'damage'].mean()) for k in keys}

    multiseed = {}
    for base in ('lama', 'ours', 'ours_noloss'):
        tags = [base, f'{base}_s1', f'{base}_s2']
        multiseed[base] = {}
        for s in 'ABCD':
            avail = [t for t in tags if f'{s}_{t}' in summary]
            if not avail:
                continue
            multiseed[base][s] = {'n_seeds': len(avail)}
            for k in METS + ['fid', 'kid']:
                vals = [summary[f'{s}_{t}'][k]['mean'] for t in avail if k in summary[f'{s}_{t}']]
                if vals:
                    multiseed[base][s][k] = {'mean': float(np.mean(vals)),
                                             'sd': float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0),
                                             'runs': [round(v, 4) for v in vals]}

    pvals = {'ours': {}, 'ours_noloss': {}}
    comps = ['telea', 'ns', 'biharmonic', 'gated', 'aot', 'mat', 'ddpm', 'lama', 'lama_ns', 'aot_ns',
             'ours_noprior', 'ours_nogate', 'ours_nostruct', 'ours_noloss', 'ours']
    for ref in pvals:
        for s in 'ABCD':
            da = load_csv(OUT, s, ref)
            if da is None:
                continue
            pvals[ref][s] = {}
            for m in comps:
                db = None if m == ref else load_csv(OUT, s, m)
                if db is not None:
                    pvals[ref][s][m] = {k: w_pval(da[k], db[k]) for k in ('psnr', 'psnr_hole', 'ssim', 'lpips', 'ef1', 'skf1', 'iou')}

    pde_fairness_p = {}
    for base, ns_m in [('lama', 'lama_ns'), ('aot', 'aot_ns')]:
        pde_fairness_p[f'{ns_m}_vs_{base}'] = {}
        for s in 'ABCD':
            d0, d1 = load_csv(OUT, s, base), load_csv(OUT, s, ns_m)
            if d0 is not None and d1 is not None:
                pde_fairness_p[f'{ns_m}_vs_{base}'][s] = {k: w_pval(d1[k], d0[k]) for k in ('psnr', 'ef1', 'iou', 'lpips')}

    val_curves = {}
    for name, tag in VAL_LOGS:
        lp = os.path.join(a.runs_dir, f'{tag}.log')
        if os.path.exists(lp):
            val_curves[name] = [(int(x), float(y)) for x, y in re.findall(r'VAL it (\d+) psnr(?:32)?=([\d.]+)', open(lp).read())]

    master = {
        'summary': summary,
        'per_kind_A': per_kind_A,
        'multiseed': multiseed,
        'pvals': pvals,
        'pde_fairness_p': pde_fairness_p,
        'val_curves': val_curves,
        'sim_validation': load_json(os.path.join(OUT, 'sim_validation.json')),
        'real_damage': load_json(os.path.join(OUT, 'real_damage_eval.json')),
        'ocr_legibility': load_json(os.path.join(OUT, 'ocr_legibility.json'), encoding='utf-8'),
        'complexity': load_json(os.path.join(OUT, 'complexity_full.json')),
    }
    json.dump(master, open(os.path.join(OUT, 'all_tables.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('wrote all_tables.json with', len(summary), 'set-method summaries')


if __name__ == '__main__':
    main()
