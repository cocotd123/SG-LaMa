"""Train one generator (GAN-based models, or the conditional diffusion model with EMA 0.999).

Defaults reproduce the paper: 10,000 iterations, batch 8, 256 x 256 crops, Adam (lr 1e-3 for G, 1e-4 for D),
500-iteration warm-up then cosine decay to 5%, bfloat16 autocast. --ext_iters 10000 continues the same run to
20,000 iterations after saving the 10k checkpoint (<tag>_G.pt) and writes <tag>_20k_G.pt.
Training crops use a per-sample RNG keyed on (seed, index), so runs are reproducible for any number of workers.

Example:  python scripts/train.py --model ours --data_dir data --runs_dir runs
"""
import os, sys, copy, time, json, math, argparse, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from sglama import models as tmodels
from sglama.data import Crops


class VGGFeat(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        v = torchvision.models.vgg16()
        v.load_state_dict(torch.load(os.path.join(torch.hub.get_dir(), 'checkpoints', 'vgg16-397923af.pth'), map_location='cpu'))
        self.f = v.features[:23].eval()
        for p in self.f.parameters():
            p.requires_grad_(False)
        self.ids = [3, 8, 15, 22]
        self.register_buffer('mu', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('sd', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x.repeat(1, 3, 1, 1) - self.mu) / self.sd
        out = []
        for i, l in enumerate(self.f):
            x = l(x)
            if i in self.ids:
                out.append(x)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=sorted(tmodels.CONFIGS))
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--runs_dir', default='runs')
    ap.add_argument('--tag', default='')
    ap.add_argument('--iters', type=int, default=10000)
    ap.add_argument('--ext_iters', type=int, default=0)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--percep', type=int, default=-1)
    a = ap.parse_args()
    tag = a.tag or (a.model if a.seed == 0 else f'{a.model}_s{a.seed}')

    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    dev = 'cuda'
    RUNS = a.runs_dir
    os.makedirs(RUNS, exist_ok=True)
    cfg = tmodels.CONFIGS[a.model]
    G = tmodels.build(a.model).to(dev)
    is_diff = getattr(G, 'is_diffusion', False)
    PRIOR = cfg.get('prior', False)
    STRUCT = cfg.get('struct', False)
    EXTRA_GRAD = cfg.get('extra_grad', cfg.get('extra', False))
    EXTRA_FFL = cfg.get('extra_ffl', cfg.get('extra', False))

    total_iters = a.iters + a.ext_iters
    log = open(os.path.join(RUNS, f'{tag}.log'), 'w')
    def P(*s):
        print(*s, file=log, flush=True); print(*s, flush=True)

    dl = DataLoader(Crops(a.data_dir, 'train', a.size, total_iters * a.bs, seed=a.seed, fixed=False,
                          need_ns=PRIOR, need_ink=STRUCT),
                    batch_size=a.bs, num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=(a.workers > 0))
    val = DataLoader(Crops(a.data_dir, 'val', a.size, 96, seed=7, fixed=True, need_ns=PRIOR, need_ink=False),
                     batch_size=16, num_workers=0)
    vb = [b for b in val]

    if is_diff:
        lr_d = 2e-4 if a.lr == 1e-3 else a.lr
        P(f'{tag} ({a.model}) DIFFUSION params {sum(p.numel() for p in G.parameters())/1e6:.3f}M '
          f'seed={a.seed} iters={a.iters}+{a.ext_iters} bs={a.bs} lr={lr_d}')
        G_ema = copy.deepcopy(G).eval()
        for p in G_ema.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(G.parameters(), lr=lr_d, weight_decay=1e-4)
        def lr_fn(it):
            if it < 500: return (it + 1) / 500
            p = (it - 500) / max(1, total_iters - 500)
            return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p))
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

        def validate_diff():
            ps = []
            with torch.no_grad():
                for img, m, _, _ in vb[:2]:   # 32 val crops for fast DDIM monitoring
                    img, m = img.to(dev), m.to(dev)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        o = G_ema(img, m, steps=25, seed=0)['out'].float().clamp(0, 1)
                    c = o * m + img * (1 - m)
                    mse = ((c - img) ** 2).flatten(1).mean(1).clamp_min(1e-10)
                    ps += (10 * torch.log10(1 / mse)).tolist()
            return float(np.mean(ps))

        t0 = time.time(); losses = []
        for it, (img, m, _, _) in enumerate(dl):
            img, m = img.to(dev, non_blocking=True), m.to(dev, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = G.loss(img, m)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            opt.step(); sch.step()
            with torch.no_grad():
                decay = min(0.999, (1 + it) / (10 + it))
                for pe, p in zip(G_ema.parameters(), G.parameters()):
                    pe.mul_(decay).add_(p, alpha=1 - decay)
            losses.append(float(loss.detach()))
            if (it + 1) % 200 == 0:
                P(f'it {it+1} {time.time()-t0:.0f}s diff_mse={np.mean(losses[-200:]):.5f}')
            if (it + 1) % 2000 == 0 or (it + 1) == a.iters or (it + 1) == total_iters:
                P(f'VAL it {it+1} psnr32={validate_diff():.3f}')
                if (it + 1) <= a.iters:
                    torch.save(G_ema.state_dict(), os.path.join(RUNS, f'{tag}_G.pt'))
                if a.ext_iters > 0 and (it + 1) == total_iters:
                    torch.save(G_ema.state_dict(), os.path.join(RUNS, f'{tag}_20k_G.pt'))
        P(f'DONE {time.time()-t0:.0f}s')
        return

    D = tmodels.PatchD().to(dev)
    vggp = os.path.join(torch.hub.get_dir(), 'checkpoints', 'vgg16-397923af.pth')
    use_p = (a.percep == 1) or (a.percep == -1 and os.path.exists(vggp))
    V = VGGFeat().to(dev) if use_p else None
    W = dict(rec=1.0, adv=0.1, fm=1.0, per=0.1, grad=1.0, ffl=5.0, struct=0.5, r1=0.001)
    P(f'{tag} ({a.model}) G params {sum(p.numel() for p in G.parameters())/1e6:.3f}M '
      f'D {sum(p.numel() for p in D.parameters())/1e6:.3f}M seed={a.seed} '
      f'grad={EXTRA_GRAD} ffl={EXTRA_FFL} struct={STRUCT} prior={PRIOR} percep={use_p} '
      f'iters={a.iters}+{a.ext_iters} bs={a.bs} size={a.size}')
    oG = torch.optim.Adam(G.parameters(), lr=a.lr, betas=(0.9, 0.999))
    oD = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.999))

    def lr_f(it):
        if it < 500:
            return (it + 1) / 500
        if it < a.iters:
            p = (it - 500) / max(1, a.iters - 500)
            return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p))
        # Phase 2 continuation (10k -> 20k): smooth cosine decay from 0.05 to 0.01
        p2 = (it - a.iters) / max(1, a.ext_iters)
        return 0.01 + 0.04 * 0.5 * (1 + math.cos(math.pi * p2))

    sG = torch.optim.lr_scheduler.LambdaLR(oG, lr_f)
    sD = torch.optim.lr_scheduler.LambdaLR(oD, lr_f)
    sob = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=dev) / 4
    sob = torch.stack([sob, sob.t()])[:, None]

    def validate():
        G.eval(); ps = []
        with torch.no_grad():
            for img, m, _, ini in vb:
                img, m = img.to(dev), m.to(dev)
                ini = ini.to(dev) if PRIOR else None
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    o = G(img, m, ini)['out'].float().clamp(0, 1)
                c = o * m + img * (1 - m)
                mse = ((c - img) ** 2).flatten(1).mean(1).clamp_min(1e-10)
                ps += (10 * torch.log10(1 / mse)).tolist()
        G.train(); return float(np.mean(ps))

    t0 = time.time(); hist = []
    for it, (img, m, ink, ini) in enumerate(dl):
        img = img.to(dev, non_blocking=True)
        m = m.to(dev, non_blocking=True)
        ink = ink.to(dev, non_blocking=True) if STRUCT else None
        ini = ini.to(dev, non_blocking=True) if PRIOR else None
        w = (1 + 5 * m); w = w / w.mean()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            res = G(img, m, ini)
            out = res['out'].float()
            L = {}
            L['rec'] = (w * (out - img).abs()).mean()
            dl_f, df = D(out)
            L['adv'] = F.softplus(-dl_f.float()).mean()
            with torch.no_grad():
                _, dr = D(img)
            L['fm'] = sum((f.float() - r.float()).abs().mean() for f, r in zip(df, dr)) / len(df)
            if V is not None:
                with torch.no_grad():
                    fi = V(img)
                fo = V(out)
                L['per'] = sum(F.mse_loss(x.float(), y.float()) for x, y in zip(fo, fi)) / len(fo)
        if EXTRA_GRAD:
            g = F.conv2d(F.pad(out, (1, 1, 1, 1), mode='reflect'), sob) - F.conv2d(F.pad(img, (1, 1, 1, 1), mode='reflect'), sob)
            L['grad'] = (w * g.abs()).mean()
        if EXTRA_FFL:
            z = torch.fft.rfft2(out - img, norm='ortho')
            amp = z.abs()
            wf = (amp / amp.flatten(1).amax(1).view(-1, 1, 1, 1).clamp_min(1e-8)).detach()
            L['ffl'] = (wf * amp ** 2).mean()
        if STRUCT:
            tgt = F.avg_pool2d(ink, 8)
            sl = res['slogit'].float()
            s = torch.sigmoid(sl)
            num = 2 * (s * tgt).flatten(1).sum(1) + 1.0
            den = s.flatten(1).sum(1) + tgt.flatten(1).sum(1) + 1.0
            dice = (1.0 - num / den).mean()
            L['struct'] = F.binary_cross_entropy_with_logits(sl, tgt) + dice
        lossG = sum(W[k] * v for k, v in L.items())
        oG.zero_grad(set_to_none=True); lossG.backward(); oG.step(); sG.step()

        img.requires_grad_(True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            dr_, _ = D(img)
            dfk, _ = D(out.detach())
        dr_, dfk = dr_.float(), dfk.float()
        md = F.interpolate(F.max_pool2d(m, 8), size=dfk.shape[-2:], mode='nearest')
        lD = F.softplus(-dr_).mean() + (F.softplus(dfk) * md).mean() + (F.softplus(-dfk) * (1 - md)).mean()
        gr, = torch.autograd.grad(dr_.sum(), img, create_graph=True)
        r1 = gr.pow(2).flatten(1).sum(1).mean()
        oD.zero_grad(set_to_none=True); (lD + W['r1'] * r1).backward(); oD.step(); sD.step()

        hist.append({k: float(v.detach()) for k, v in L.items()} | {'D': float(lD.detach())})
        if (it + 1) % 200 == 0:
            mh = {k: np.mean([h[k] for h in hist[-200:]]) for k in hist[-1]}
            P(f'it {it+1} {time.time()-t0:.0f}s ' + ' '.join(f'{k}={v:.4f}' for k, v in mh.items()))
        if (it + 1) % 2000 == 0 or (it + 1) == a.iters or (it + 1) == total_iters:
            P(f'VAL it {it+1} psnr={validate():.3f}')
            if (it + 1) <= a.iters:
                torch.save(G.state_dict(), os.path.join(RUNS, f'{tag}_G.pt'))
            elif (it + 1) == total_iters:
                torch.save(G.state_dict(), os.path.join(RUNS, f'{tag}_20k_G.pt'))
    P(f'DONE {time.time()-t0:.0f}s')
    log.close()


if __name__ == '__main__':
    main()
