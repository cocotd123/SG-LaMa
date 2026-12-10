"""Extract verified text-column strips from the ground truth of Test Sets A and D for the character
legibility study. A strip is kept only if RapidOCR reads the clean strip with confidence >= 0.80 and the
re-recognised text agrees exactly with the detection pass, and at least one of its characters is occluded.

Output: <results_dir>/ocr_gt_strips.json
"""
import os, json, argparse
import numpy as np, cv2
from rapidocr_onnxruntime import RapidOCR

is_cjk = lambda ch: '\u4e00' <= ch <= '\u9fff'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--results_dir', default='results')
    a = ap.parse_args()
    os.makedirs(a.results_dir, exist_ok=True)
    ocr = RapidOCR()

    strips_db = []
    for sname in ('A', 'D'):
        d = np.load(os.path.join(a.data_dir, f'testset_{sname}.npz'))
        imgs, ms = d['img'], d['mask']
        for k in range(len(imgs)):
            im2 = cv2.resize(imgs[k], (512, 512), interpolation=cv2.INTER_CUBIC)
            m2 = cv2.resize(ms[k].astype(np.float32), (512, 512), interpolation=cv2.INTER_NEAREST)
            res, _ = ocr(im2)
            if not res:
                continue
            for box, txt, sc in res:
                if float(sc) < 0.80:
                    continue
                cjk_txt = ''.join(c for c in txt if is_cjk(c))
                if len(cjk_txt) < 2:
                    continue
                pts = np.array(box, dtype=np.float32)
                x0, y0 = np.clip(pts.min(0).astype(int), 0, 510)
                x1, y1 = np.clip(pts.max(0).astype(int), x0 + 2, 512)
                strip = im2[y0:y1, x0:x1]
                vert = strip.shape[0] > 1.4 * strip.shape[1]
                strip_h = cv2.rotate(strip, cv2.ROTATE_90_COUNTERCLOCKWISE) if vert else strip
                r_fix, _ = ocr(strip_h, use_det=False, use_cls=False, use_rec=True)
                if not r_fix:
                    continue
                rec_txt, rec_sc = r_fix[0][0], float(r_fix[0][1])
                rec_cjk = ''.join(c for c in rec_txt if is_cjk(c))
                if rec_cjk != cjk_txt or rec_sc < 0.80:
                    continue
                L = len(rec_cjk)
                # Per-character occlusion along the reading axis; for vertical columns j = 0 is the top character.
                m_strip = m2[y0:y1, x0:x1]
                char_occ = []
                for j in range(L):
                    if vert:
                        a0 = int(round(j * m_strip.shape[0] / L))
                        a1 = max(a0 + 1, int(round((j + 1) * m_strip.shape[0] / L)))
                        occ = float(m_strip[a0:a1, :].mean())
                    else:
                        a0 = int(round(j * m_strip.shape[1] / L))
                        a1 = max(a0 + 1, int(round((j + 1) * m_strip.shape[1] / L)))
                        occ = float(m_strip[:, a0:a1].mean())
                    char_occ.append(round(occ, 4))
                if max(char_occ) > 0.01:
                    strips_db.append({'set': sname, 'idx': int(k), 'bbox512': [int(x0), int(y0), int(x1), int(y1)],
                                      'vert': bool(vert), 'gt_text': rec_cjk, 'gt_conf': round(rec_sc, 4),
                                      'char_occ': char_occ})

    all_occ = [o for s in strips_db for o in s['char_occ'] if o > 0.01]
    b1 = sum(1 for o in all_occ if o <= 0.25)
    b2 = sum(1 for o in all_occ if 0.25 < o <= 0.50)
    b3 = sum(1 for o in all_occ if o > 0.50)
    print(f'Verified occluded text strips: {len(strips_db)}, occluded characters: {len(all_occ)} '
          f'(<=25%: {b1}, 25-50%: {b2}, >50%: {b3})')
    json.dump(strips_db, open(os.path.join(a.results_dir, 'ocr_gt_strips.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
