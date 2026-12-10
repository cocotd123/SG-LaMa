"""Character legibility study: Top-1 RapidOCR recognition of occluded characters in the verified strips,
binned by occlusion (<=25%, 25-50%, >50%), and the false-character rate (a confident (>=0.70) wrong
character in a >50%-occluded cell). Requires scripts/prep_ocr_strips.py and the *_comp.npy restorations
written by scripts/evaluate.py for Sets A and D.

Output: <results_dir>/ocr_legibility.json
"""
import os, json, argparse
import numpy as np, cv2
from rapidocr_onnxruntime import RapidOCR

is_cjk = lambda ch: '\u4e00' <= ch <= '\u9fff'
METHODS = ['masked', 'ns', 'biharmonic', 'gated', 'aot', 'mat', 'ddpm', 'lama', 'lama_ns', 'aot_ns', 'ours', 'ours_noloss']


def align_chars(gt_str, pred_str):
    """Needleman-Wunsch alignment: for each ground-truth character, the aligned predicted character or None."""
    n, m = len(gt_str), len(pred_str)
    dp = np.zeros((n + 1, m + 1), dtype=int)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if gt_str[i - 1] == pred_str[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j - 1] + cost, dp[i - 1, j] + 1, dp[i, j - 1] + 1)
    mapping = [None] * n
    i, j = n, m
    while i > 0 and j > 0:
        cost = 0 if gt_str[i - 1] == pred_str[j - 1] else 1
        if dp[i, j] == dp[i - 1, j - 1] + cost:
            mapping[i - 1] = pred_str[j - 1]
            i -= 1; j -= 1
        elif dp[i, j] == dp[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return mapping


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--results_dir', default='results')
    a = ap.parse_args()
    OUT = a.results_dir
    ocr = RapidOCR()
    strips = json.load(open(os.path.join(OUT, 'ocr_gt_strips.json'), encoding='utf-8'))
    sets_data = {s: np.load(os.path.join(a.data_dir, f'testset_{s}.npz')) for s in ('A', 'D')}

    results, examples = {}, []
    for mname in METHODS:
        comps = {}
        if mname != 'masked':
            if not all(os.path.exists(os.path.join(OUT, f'{s}_{mname}_comp.npy')) for s in ('A', 'D')):
                continue
            for s in ('A', 'D'):
                comps[s] = np.load(os.path.join(OUT, f'{s}_{mname}_comp.npy'), mmap_mode='r')

        bins = {'minor_1_25': [0, 0], 'mod_25_50': [0, 0], 'sev_gt50': [0, 0], 'all_occ': [0, 0]}
        halluc_sev = [0, 0]
        unocc = [0, 0]
        for st in strips:
            s, k = st['set'], st['idx']
            if mname == 'masked':
                # Holes filled with paper tone (225) rather than black, so they do not read as ink
                g, mk = sets_data[s]['img'][k], sets_data[s]['mask'][k]
                im = np.where(mk > 0, 225, g).astype(np.uint8)
            else:
                im = comps[s][k]
            im2 = cv2.resize(im, (512, 512), interpolation=cv2.INTER_CUBIC)
            x0, y0, x1, y1 = st['bbox512']
            crop_s = im2[y0:y1, x0:x1]
            strip_h = cv2.rotate(crop_s, cv2.ROTATE_90_COUNTERCLOCKWISE) if st['vert'] else crop_s
            r_rec, _ = ocr(strip_h, use_det=False, use_cls=False, use_rec=True)
            pred_txt = ''.join(c for c in r_rec[0][0] if is_cjk(c)) if r_rec else ''
            pred_sc = float(r_rec[0][1]) if r_rec else 0.0
            mapped = align_chars(st['gt_text'], pred_txt)
            for ch_gt, ch_pr, occ in zip(st['gt_text'], mapped, st['char_occ']):
                hit = int(ch_pr == ch_gt)
                if occ <= 0.01:
                    unocc[0] += hit; unocc[1] += 1
                    continue
                bins['all_occ'][0] += hit; bins['all_occ'][1] += 1
                b = 'minor_1_25' if occ <= 0.25 else 'mod_25_50' if occ <= 0.50 else 'sev_gt50'
                bins[b][0] += hit; bins[b][1] += 1
                if b == 'sev_gt50':
                    halluc_sev[1] += 1
                    if ch_pr is not None and ch_pr != ch_gt and pred_sc >= 0.70:
                        halluc_sev[0] += 1
                        if mname in ('ours_noloss', 'aot', 'ddpm') and len(examples) < 20:
                            examples.append({'method': mname, 'set': s, 'idx': k, 'gt_col': st['gt_text'],
                                             'pred_col': pred_txt, 'gt_char': ch_gt, 'halluc_char': ch_pr,
                                             'occ': occ, 'conf': round(pred_sc, 3)})
        pct = lambda v: round(100.0 * v[0] / max(1, v[1]), 2)
        results[mname] = {
            'unoccluded_acc_pct': pct(unocc),
            'minor_1_25_acc_pct': pct(bins['minor_1_25']),
            'mod_25_50_acc_pct': pct(bins['mod_25_50']),
            'sev_gt50_acc_pct': pct(bins['sev_gt50']),
            'overall_occ_acc_pct': pct(bins['all_occ']),
            'severe_halluc_rate_pct': pct(halluc_sev),
            'counts': {k: v[1] for k, v in bins.items()},
        }
        r = results[mname]
        print(f'{mname:12s}: <=25%={r["minor_1_25_acc_pct"]:5.1f}% | 25-50%={r["mod_25_50_acc_pct"]:5.1f}% | '
              f'>50%={r["sev_gt50_acc_pct"]:5.1f}% | false characters={r["severe_halluc_rate_pct"]:5.1f}%', flush=True)

    json.dump({'summary': results, 'hallucination_examples': examples},
              open(os.path.join(OUT, 'ocr_legibility.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('saved ocr_legibility.json')


if __name__ == '__main__':
    main()
