"""Evaluate classical and learned methods on Sets A-D (per-image metrics, LPIPS, FID, KID), on Set R
(reference-free real-damage metrics) and benchmark end-to-end complexity.

Outputs in --out_dir:
  <set>_<method>.csv          per-image PSNR, hole PSNR, SSIM, hole L1, GMSD, Edge-F1, skeleton F1, Ink-IoU, LPIPS
  <set>_<method>_comp.npy     composited restorations (uint8; main methods only, used by the OCR study)
  setlevel.json               FID and KID x 10^3 per set and method
  real_damage_eval.json       Set R metrics
  complexity_full.json        parameters, GFLOPs, CPU NS time, GPU latency and peak memory
Checkpoints are read from --runs_dir as <tag>_G.pt; missing checkpoints are skipped.
"""
import os, sys, json, time, argparse
import numpy as np, cv2, torch, torch.nn.functional as F
from skimage.restoration import inpaint_biharmonic
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from sglama import models as tmodels
from sglama.pde import ns_fill, telea_fill
from sglama.metrics import metrics, fid, kid_x1000, real_damage_metrics
from sglama.inference import ns_batch, run_learned as _run_learned

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
CLASSIC = ['telea', 'ns', 'biharmonic']
# (result tag, model config, checkpoint file)
MAIN_LEARNED = [
    ('gated', 'gated', 'gated_G.pt'),
    ('aot', 'aot', 'aot_G.pt'),
    ('mat', 'mat', 'mat_G.pt'),
    ('ddpm', 'ddpm', 'ddpm_G.pt'),
    ('lama', 'lama', 'lama_G.pt'),
    ('lama_ns', 'lama_ns', 'lama_ns_G.pt'),
    ('aot_ns', 'aot_ns', 'aot_ns_G.pt'),
    ('ours', 'ours', 'ours_G.pt'),
    ('ours_noloss', 'ours_noloss', 'ours_noloss_G.pt'),
    ('ours_noprior', 'ours_noprior', 'ours_noprior_G.pt'),
    ('ours_nogate', 'ours_nogate', 'ours_nogate_G.pt'),
    ('ours_nostruct', 'ours_nostruct', 'ours_nostruct_G.pt'),
    ('ours_gradonly', 'ours_gradonly', 'ours_gradonly_G.pt'),
    ('ours_fflonly', 'ours_fflonly', 'ours_fflonly_G.pt'),
]
SEED_AND_CONV = [
    ('lama_s1', 'lama', 'lama_s1_G.pt'),
    ('lama_s2', 'lama', 'lama_s2_G.pt'),
    ('ours_s1', 'ours', 'ours_s1_G.pt'),
    ('ours_s2', 'ours', 'ours_s2_G.pt'),
    ('ours_noloss_s1', 'ours_noloss', 'ours_noloss_s1_G.pt'),
    ('ours_noloss_s2', 'ours_noloss', 'ours_noloss_s2_G.pt'),
    ('lama_20k', 'lama', 'lama_s1_20k_G.pt'),
    ('ours_20k', 'ours', 'ours_s1_20k_G.pt'),
    ('ours_noloss_20k', 'ours_noloss', 'ours_noloss_s1_20k_G.pt'),
]
REAL_METHODS = ('gated', 'aot', 'mat', 'ddpm', 'lama', 'lama_ns', 'aot_ns', 'ours', 'ours_noloss')


def run_classic(name, imgs, ms):
    outs = []
    for i, m in zip(imgs, ms):
        u8 = (i * 255 + 0.5).astype(np.uint8); mk = (m > 0).astype(np.uint8)
        if name == 'telea':
            o = telea_fill(u8, mk)
        elif name == 'ns':
            o = ns_fill(u8, mk)
        else:
            i_obs = np.where(mk > 0, 0.0, i).astype(np.float32)
            o = inpaint_biharmonic(i_obs, mk.astype(bool)).astype(np.float32)
        outs.append(o)
    return np.stack(outs)


def run_learned(G, imgs, ms, ns_pre=None):
    return _run_learned(G, imgs, ms, ns_pre=ns_pre, device=dev)


def get_lpips():
    import lpips
    return lpips.LPIPS(net='alex', verbose=False).to(dev).eval()


def get_incep():
    import torchvision
    p = os.path.join(torch.hub.get_dir(), 'checkpoints')
    f = [x for x in os.listdir(p) if x.startswith('inception_v3')]
    net = torchvision.models.inception_v3(weights=None, aux_logits=True, init_weights=False)
    net.load_state_dict(torch.load(os.path.join(p, f[0]), map_location='cpu'))
    net.fc = torch.nn.Identity()
    return net.to(dev).eval()


@torch.no_grad()
def incep_feats(net, x):
    fs = []
    mu = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    sd = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    for k in range(0, len(x), 32):
        t = torch.from_numpy(x[k:k + 32])[:, None].to(dev).repeat(1, 3, 1, 1)
        t = F.interpolate(t, size=(299, 299), mode='bilinear', align_corners=False)
        fs.append(net((t - mu) / sd).cpu().double().numpy())
    return np.concatenate(fs)


@torch.no_grad()
def lpips_mean(net, a, b):
    v = []
    for k in range(0, len(a), 16):
        x = torch.from_numpy(a[k:k + 16])[:, None].to(dev).repeat(1, 3, 1, 1) * 2 - 1
        y = torch.from_numpy(b[k:k + 16])[:, None].to(dev).repeat(1, 3, 1, 1) * 2 - 1
        v += net(x, y).flatten().tolist()
    return v


def load(mcfg, path):
    G = tmodels.build(mcfg).to(dev)
    G.load_state_dict(torch.load(path, map_location=dev), strict=True)
    return G.eval()


def write_csv(path, rows):
    keys = list(rows[0].keys())
    with open(path, 'w') as fh:
        fh.write(','.join(keys) + '\n')
        for r in rows:
            fh.write(','.join(str(r[k]) for k in keys) + '\n')


def benchmark_complexity(data_dir, out_dir):
    """End-to-end latency (CPU NS pre-fill + GPU network in bf16 and fp32), GFLOPs, parameters and peak VRAM."""
    from torch.utils.flop_counter import FlopCounterMode
    cpu_ns = {}
    arr = np.load(os.path.join(data_dir, 'test.npy'), mmap_mode='r')
    for shape, label in [((256, 256), '256'), ((512, 512), '512'), ((1128, 800), 'page_quarter')]:
        H, W = shape
        samples = []
        for idx in range(12):
            im = np.asarray(arr[idx])
            u8 = im[:H, :W].copy() if H <= im.shape[0] and W <= im.shape[1] else cv2.resize(im, (W, H))
            mk = np.zeros((H, W), np.uint8)
            cv2.circle(mk, (W // 2, H // 2), int(min(H, W) * 0.2), 1, -1)
            mk[0:20, 0:40] = 1
            samples.append((u8, mk))
        ns_fill(*samples[0])
        t0 = time.perf_counter()
        for u8, mk in samples:
            ns_fill(u8, mk)
        cpu_ns[label] = round((time.perf_counter() - t0) / len(samples) * 1000.0, 2)

    bench = {'cpu_ns_ms': cpu_ns, 'models': {}}
    for name in ['gated', 'aot', 'mat', 'ddpm', 'lama', 'ours_nogate', 'ours']:
        G = tmodels.build(name).to(dev).eval()
        is_diff = getattr(G, 'is_diffusion', False)
        prior = getattr(G, 'prior', False)
        info = {'params_M': round(sum(p.numel() for p in G.parameters()) / 1e6, 3)}
        for S in (256, 512):  # one network pass; x25 for 25-step DDIM
            x = torch.rand(1, 1, S, S, device=dev)
            m = (torch.rand(1, 1, S, S, device=dev) > 0.85).float()
            with torch.no_grad():
                fc = FlopCounterMode(display=False)
                with fc:
                    if is_diff:
                        G.net(x, x, m, torch.zeros(1, device=dev, dtype=torch.long))
                    else:
                        G(x, m, x if prior else None)
            info[f'gflops_{S}'] = round(fc.get_total_flops() / 1e9 * (25.0 if is_diff else 1.0), 2)
        for shape, slabel in [((256, 256), '256'), ((512, 512), '512'), ((1128, 800), 'page_quarter')]:
            H, W = shape
            n_rep = (3 if slabel == 'page_quarter' else 5) if is_diff else 30
            x = torch.rand(1, 1, H, W, device=dev)
            m = (torch.rand(1, 1, H, W, device=dev) > 0.85).float()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                for _ in range(2):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        G(x, m, x if prior else None)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(n_rep):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        G(x, m, x if prior else None)
                torch.cuda.synchronize()
            gpu_bf16 = (time.perf_counter() - t0) / n_rep * 1000.0
            info[f'gpu_bf16_ms_{slabel}'] = round(gpu_bf16, 2)
            info[f'e2e_bf16_ms_{slabel}'] = round(gpu_bf16 + (cpu_ns[slabel] if prior else 0.0), 2)
            info[f'peak_vram_mb_{slabel}'] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
            if slabel in ('256', '512') and not is_diff:
                with torch.no_grad():
                    for _ in range(2):
                        G(x, m, x if prior else None)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(20):
                        G(x, m, x if prior else None)
                    torch.cuda.synchronize()
                info[f'gpu_fp32_ms_{slabel}'] = round((time.perf_counter() - t0) / 20 * 1000.0, 2)
        bench['models'][name] = info
        del G
        torch.cuda.empty_cache()
    json.dump(bench, open(os.path.join(out_dir, 'complexity_full.json'), 'w'), indent=2)
    print('saved complexity_full.json', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--runs_dir', default='runs')
    ap.add_argument('--out_dir', default='results')
    ap.add_argument('--sets', default='A,B,C,D', help='synthetic sets to evaluate')
    ap.add_argument('--skip_synthetic', action='store_true', help='skip Sets A-D')
    ap.add_argument('--methods', default='', help='comma-separated method tags (default: all)')
    ap.add_argument('--skip_real', action='store_true', help='skip Set R')
    ap.add_argument('--skip_complexity', action='store_true')
    ap.add_argument('--overwrite', action='store_true', help='recompute results that already exist')
    a = ap.parse_args()
    DATA, OUT = a.data_dir, a.out_dir
    os.makedirs(OUT, exist_ok=True)
    only = set(filter(None, a.methods.split(',')))
    want = lambda tag: not only or tag in only
    LP, IN = get_lpips(), get_incep()
    sl_path = os.path.join(OUT, 'setlevel.json')
    setlevel = json.load(open(sl_path)) if os.path.exists(sl_path) else {}

    for s in ([] if a.skip_synthetic else filter(None, a.sets.split(','))):
        d = np.load(os.path.join(DATA, f'testset_{s}.npz'))
        imgs = d['img'].astype(np.float32) / 255.0
        ms = d['mask'].astype(np.float32)
        kinds = d['kind']
        gt_feats = incep_feats(IN, imgs)
        ns_pre = ns_batch(imgs, ms)  # shared NS pre-fill for NS itself and every prior-using model
        jobs = [(c, None, None) for c in CLASSIC] + MAIN_LEARNED + SEED_AND_CONV
        main_tags = set(CLASSIC) | {x[0] for x in MAIN_LEARNED}
        for tag, mcfg, ckpt in jobs:
            if not want(tag):
                continue
            csv_p = os.path.join(OUT, f'{s}_{tag}.csv')
            if not a.overwrite and os.path.exists(csv_p) and f'{s}_{tag}' in setlevel:
                continue
            if mcfg is None:
                outs = ns_pre if tag == 'ns' else run_classic(tag, imgs, ms)
            else:
                ckpt_p = os.path.join(a.runs_dir, ckpt)
                if not os.path.exists(ckpt_p):
                    continue
                G = load(mcfg, ckpt_p)
                outs = run_learned(G, imgs, ms, ns_pre=ns_pre)
                del G
            comps = np.clip(outs * ms + imgs * (1 - ms), 0, 1).astype(np.float32)
            if tag in main_tags:
                np.save(os.path.join(OUT, f'{s}_{tag}_comp.npy'), (comps * 255 + 0.5).astype(np.uint8))
            rows = [metrics(c, g, m) | {'kind': str(k), 'ratio': float(m.mean())} for c, g, m, k in zip(comps, imgs, ms, kinds)]
            for r, v in zip(rows, lpips_mean(LP, comps, imgs)):
                r['lpips'] = v
            write_csv(csv_p, rows)
            cf = incep_feats(IN, comps)
            setlevel[f'{s}_{tag}'] = {'fid': fid(cf, gt_feats), 'kid': kid_x1000(cf, gt_feats)}
            json.dump(setlevel, open(sl_path, 'w'), indent=2)
            print(f'[{s}] {tag:15s} PSNR={np.mean([r["psnr"] for r in rows]):.3f} '
                  f'HolePSNR={np.mean([r["psnr_hole"] for r in rows]):.2f} EF1={np.mean([r["ef1"] for r in rows]):.4f} '
                  f'KID={setlevel[f"{s}_{tag}"]["kid"]:.2f}', flush=True)

    if not a.skip_real:
        dR = np.load(os.path.join(DATA, 'testset_R.npz'))
        imgsR = dR['img'].astype(np.float32) / 255.0
        msR = dR['mask'].astype(np.float32)
        kindsR = dR['kind']
        ns_preR = ns_batch(imgsR, msR)
        # KID against the 600 undamaged Set A crops of the same test volumes
        ref_feats = incep_feats(IN, np.load(os.path.join(DATA, 'testset_A.npz'))['img'].astype(np.float32) / 255.0)
        rp = os.path.join(OUT, 'real_damage_eval.json')
        real_summary = json.load(open(rp)) if os.path.exists(rp) else {}
        for tag, mcfg, ckpt in [('ns', None, None), ('biharmonic', None, None)] + [x for x in MAIN_LEARNED if x[0] in REAL_METHODS]:
            if not want(tag):
                continue
            if mcfg is None:
                outs = ns_preR if tag == 'ns' else run_classic(tag, imgsR, msR)
            else:
                ckpt_p = os.path.join(a.runs_dir, ckpt)
                if not os.path.exists(ckpt_p):
                    continue
                G = load(mcfg, ckpt_p)
                outs = run_learned(G, imgsR, msR, ns_pre=ns_preR)
                del G
            comps = np.clip(outs * msR + imgsR * (1 - msR), 0, 1).astype(np.float32)
            np.save(os.path.join(OUT, f'R_{tag}_comp.npy'), (comps * 255 + 0.5).astype(np.uint8))
            rr = [real_damage_metrics(c, g, m) | {'kind': str(kd)} for c, g, m, kd in zip(comps, imgsR, msR, kindsR)]
            cf = incep_feats(IN, comps)
            real_summary[tag] = {
                'pts': round(float(np.mean([r['pts'] for r in rr])), 3),
                'bgr': round(float(np.mean([r['bgr'] for r in rr])), 3),
                'scr': round(float(np.mean([r['scr'] for r in rr])), 2),
                'sharp': round(float(np.mean([r['sharp'] for r in rr])), 2),
                'kid_clean': round(kid_x1000(cf, ref_feats), 2),
                'by_kind_scr': {kd: round(float(np.mean([r['scr'] for r in rr if r['kind'] == kd])), 2)
                                for kd in ('worm', 'crack', 'flake', 'edge')},
            }
            json.dump(real_summary, open(rp, 'w'), indent=2)
            print(f'[Set R] {tag:12s} SCR={real_summary[tag]["scr"]:.1f}% PTS={real_summary[tag]["pts"]:.2f}% '
                  f'BGR={real_summary[tag]["bgr"]:.3f} KID={real_summary[tag]["kid_clean"]:.2f}', flush=True)

    if not a.skip_complexity:
        if dev != 'cuda':
            print('complexity benchmark needs a CUDA GPU; skipped', flush=True)
        else:
            benchmark_complexity(DATA, OUT)


if __name__ == '__main__':
    main()
