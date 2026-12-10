"""Generators and discriminator used in the paper.
- LaMa (fast Fourier convolution) baseline, SG-LaMa, SG-LaMa-P, ablations and the LaMa+NS control
- Gated-convolution U-Net (DeepFill v2-style)
- AOT-GAN generator (Zeng et al.) and the AOT-GAN+NS control
- MAT-style mask-aware shifted-window transformer (Li et al., CVPR 2022)
- Conditional denoising diffusion inpainting ResUNet with DDIM sampling
- PatchGAN discriminator
Use build(name) with a key of CONFIGS.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ radial spectral gating
_BASIS = {}


def radial_basis(H, Wf, K, device):
    key = (H, Wf, K, str(device))
    if key not in _BASIS:
        fy = torch.fft.fftfreq(H, device=device)[:, None] * 2
        fx = torch.arange(Wf, device=device)[None, :] / max(1, Wf - 1)
        r = torch.clamp(torch.sqrt(fy ** 2 + fx ** 2) / math.sqrt(2), 0, 1) * (K - 1)
        lo = torch.floor(r).long()
        hi = torch.clamp(lo + 1, max=K - 1)
        w = r - lo
        A = torch.zeros(H, Wf, K, device=device)
        A.scatter_add_(2, lo[..., None], (1 - w)[..., None])
        A.scatter_add_(2, hi[..., None], w[..., None])
        _BASIS[key] = A
    return _BASIS[key]


class FourierUnit(nn.Module):
    def __init__(self, c, gate=False, K=8):
        super().__init__()
        self.conv = nn.Conv2d(2 * c, 2 * c, 1, bias=False)
        self.bn = nn.BatchNorm2d(2 * c)
        self.gate, self.K = gate, K
        if gate:
            self.theta = nn.Parameter(torch.zeros(K, c))
            self.phi = nn.Parameter(torch.zeros(K, c))

    def forward(self, x, rho=None):
        N, C, H, W = x.shape
        with torch.autocast('cuda', enabled=False):
            z = torch.fft.rfft2(x.float(), norm='ortho')
            if self.gate:
                A = radial_basis(H, W // 2 + 1, self.K, x.device)
                a = A @ self.theta
                b = A @ self.phi
                logit = a[None] + rho.view(-1, 1, 1, 1) * b[None]
                g = 2 * torch.sigmoid(logit).permute(0, 3, 1, 2)
                z = z * g
            y = torch.cat([z.real, z.imag], 1)
        y = F.relu(self.bn(self.conv(y)))
        with torch.autocast('cuda', enabled=False):
            y = y.float()
            z = torch.complex(y[:, :C], y[:, C:])
            return torch.fft.irfft2(z, s=(H, W), norm='ortho')


class SpectralTransform(nn.Module):
    def __init__(self, ci, co, gate=False):
        super().__init__()
        h = co // 2
        self.c1 = nn.Sequential(nn.Conv2d(ci, h, 1, bias=False), nn.BatchNorm2d(h), nn.ReLU(True))
        self.fu = FourierUnit(h, gate)
        self.c2 = nn.Conv2d(h, co, 1, bias=False)

    def forward(self, x, rho=None):
        x = self.c1(x)
        return self.c2(x + self.fu(x, rho))


def conv(ci, co, k=3, s=1, d=1, bias=False):
    return nn.Conv2d(ci, co, k, s, padding=d * (k // 2), dilation=d, bias=bias, padding_mode='reflect')


class FFC(nn.Module):
    def __init__(self, c, ratio=0.75, gate=False):
        super().__init__()
        self.cg = int(c * ratio); self.cl = c - self.cg
        self.l2l = conv(self.cl, self.cl); self.g2l = conv(self.cg, self.cl)
        self.l2g = conv(self.cl, self.cg); self.g2g = SpectralTransform(self.cg, self.cg, gate)
        self.bl = nn.BatchNorm2d(self.cl); self.bg = nn.BatchNorm2d(self.cg)

    def forward(self, xl, xg, rho=None):
        yl = self.l2l(xl) + self.g2l(xg)
        yg = self.l2g(xl) + self.g2g(xg, rho)
        return F.relu(self.bl(yl)), F.relu(self.bg(yg))


class FFCBlock(nn.Module):
    def __init__(self, c, gate=False):
        super().__init__()
        self.f1 = FFC(c, gate=gate); self.f2 = FFC(c, gate=gate); self.cl = self.f1.cl

    def forward(self, x, rho=None):
        xl, xg = x[:, :self.cl], x[:, self.cl:]
        yl, yg = self.f1(xl, xg, rho)
        yl, yg = self.f2(yl, yg, rho)
        return x + torch.cat([yl, yg], 1)


class SPADE(nn.Module):
    def __init__(self, c, hid=32):
        super().__init__()
        self.bn = nn.BatchNorm2d(c, affine=False)
        self.sh = nn.Sequential(nn.Conv2d(1, hid, 3, padding=1), nn.ReLU(True))
        self.g = nn.Conv2d(hid, c, 3, padding=1); self.b = nn.Conv2d(hid, c, 3, padding=1)
        for m in (self.g, self.b):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, h, s):
        a = self.sh(F.interpolate(s, size=h.shape[-2:], mode='bilinear', align_corners=False))
        return self.bn(h) * (1 + self.g(a)) + self.b(a)


class LaMaG(nn.Module):
    def __init__(self, ngf=32, nblocks=9, gate=False, struct=False, prior=False):
        super().__init__()
        self.gate, self.struct, self.prior = gate, struct, prior
        c = [ngf, ngf * 2, ngf * 4, ngf * 8]
        self.enc = nn.Sequential(
            nn.Conv2d(2, c[0], 7, padding=3, padding_mode='reflect', bias=False), nn.BatchNorm2d(c[0]), nn.ReLU(True),
            nn.Conv2d(c[0], c[1], 3, 2, 1, bias=False), nn.BatchNorm2d(c[1]), nn.ReLU(True),
            nn.Conv2d(c[1], c[2], 3, 2, 1, bias=False), nn.BatchNorm2d(c[2]), nn.ReLU(True),
            nn.Conv2d(c[2], c[3], 3, 2, 1, bias=False), nn.BatchNorm2d(c[3]), nn.ReLU(True))
        self.blocks = nn.ModuleList([FFCBlock(c[3], gate) for _ in range(nblocks)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[3], c[2], 3, 2, 1, 1, bias=False),
                                 nn.ConvTranspose2d(c[2], c[1], 3, 2, 1, 1, bias=False),
                                 nn.ConvTranspose2d(c[1], c[0], 3, 2, 1, 1, bias=False)])
        if struct:
            self.shead = nn.Sequential(nn.Conv2d(c[3], 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, 1, 3, padding=1))
            self.norms = nn.ModuleList([SPADE(c[2]), SPADE(c[1]), SPADE(c[0])])
        else:
            self.norms = nn.ModuleList([nn.BatchNorm2d(c[2]), nn.BatchNorm2d(c[1]), nn.BatchNorm2d(c[0])])
        self.out = nn.Conv2d(c[0] + (1 if struct else 0), 1, 7, padding=3, padding_mode='reflect')
        if prior:
            nn.init.normal_(self.out.weight, std=1e-3); nn.init.zeros_(self.out.bias)

    def forward(self, img, mask, init=None):
        rho = mask.flatten(1).mean(1)
        base = init * mask + img * (1 - mask) if self.prior else img * (1 - mask)
        h = self.enc(torch.cat([base, mask], 1))
        for b in self.blocks:
            h = b(h, rho)
        res = {}
        s = None
        if self.struct:
            sl = self.shead(h)
            s = torch.sigmoid(sl)
            res['slogit'] = sl
        for up, nm in zip(self.up, self.norms):
            h = up(h)
            h = F.relu(nm(h, s) if self.struct else nm(h))
        if self.struct:
            h = torch.cat([h, F.interpolate(s, size=h.shape[-2:], mode='bilinear', align_corners=False)], 1)
        o = self.out(h)
        res['out'] = base + 0.5 * torch.tanh(o) if self.prior else torch.sigmoid(o)
        return res


# ------------------------------------------------------------------ Gated conv U-Net (DeepFill v2-style)
class GConv(nn.Module):
    def __init__(self, ci, co, k=3, s=1, d=1):
        super().__init__()
        self.c = nn.Conv2d(ci, 2 * co, k, s, d * (k // 2), dilation=d)

    def forward(self, x):
        f, g = self.c(x).chunk(2, 1)
        return F.elu(f) * torch.sigmoid(g)


class GatedUNet(nn.Module):
    def __init__(self, ngf=48, prior=False):
        super().__init__()
        self.prior = prior
        c = [ngf, ngf * 2, ngf * 4, ngf * 4]
        self.e0 = GConv(2, c[0], 5); self.e1 = GConv(c[0], c[1], 3, 2); self.e2 = GConv(c[1], c[2], 3, 2); self.e3 = GConv(c[2], c[3], 3, 2)
        self.mid = nn.Sequential(*[GConv(c[3], c[3], 3, d=d) for d in (2, 4, 8, 16, 1, 1)])
        self.d3 = GConv(c[3] + c[2], c[2]); self.d2 = GConv(c[2] + c[1], c[1]); self.d1 = GConv(c[1] + c[0], c[0])
        self.out = nn.Conv2d(c[0], 1, 3, padding=1)
        if prior:
            nn.init.normal_(self.out.weight, std=1e-3); nn.init.zeros_(self.out.bias)

    def forward(self, img, mask, init=None):
        base = init * mask + img * (1 - mask) if self.prior else img * (1 - mask)
        x = torch.cat([base, mask], 1)
        h0 = self.e0(x); h1 = self.e1(h0); h2 = self.e2(h1); h3 = self.e3(h2)
        h = self.mid(h3)
        up = lambda t: F.interpolate(t, scale_factor=2, mode='nearest')
        h = self.d3(torch.cat([up(h), h2], 1))
        h = self.d2(torch.cat([up(h), h1], 1))
        h = self.d1(torch.cat([up(h), h0], 1))
        o = self.out(h)
        return {'out': base + 0.5 * torch.tanh(o) if self.prior else torch.sigmoid(o)}


# ------------------------------------------------------------------ AOT-GAN generator (Zeng et al.)
class AOTBlock(nn.Module):
    def __init__(self, c, rates=(1, 2, 4, 8)):
        super().__init__()
        self.br = nn.ModuleList([nn.Sequential(nn.ReflectionPad2d(r), nn.Conv2d(c, c // 4, 3, dilation=r), nn.ReLU(True)) for r in rates])
        self.fuse = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3))
        self.gate = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3))

    def forward(self, x):
        y = self.fuse(torch.cat([b(x) for b in self.br], 1))
        g = self.gate(x)
        mu = g.mean((2, 3), keepdim=True); sd = g.std((2, 3), keepdim=True) + 1e-9
        g = torch.sigmoid(5 * (2 * (g - mu) / sd - 1))
        return x * (1 - g) + y * g


class AOTG(nn.Module):
    def __init__(self, ngf=64, nblocks=8, prior=False):
        super().__init__()
        self.prior = prior
        self.enc = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(2, ngf, 7), nn.ReLU(True),
                                 nn.Conv2d(ngf, ngf * 2, 4, 2, 1), nn.ReLU(True),
                                 nn.Conv2d(ngf * 2, ngf * 4, 4, 2, 1), nn.ReLU(True))
        self.mid = nn.Sequential(*[AOTBlock(ngf * 4) for _ in range(nblocks)])
        self.dec = nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(ngf * 4, ngf * 2, 3, padding=1), nn.ReLU(True),
                                 nn.Upsample(scale_factor=2), nn.Conv2d(ngf * 2, ngf, 3, padding=1), nn.ReLU(True),
                                 nn.Conv2d(ngf, 1, 3, padding=1))
        nn.init.normal_(self.dec[-1].weight, std=1e-3); nn.init.zeros_(self.dec[-1].bias)

    def forward(self, img, mask, init=None):
        base = init * mask + img * (1 - mask) if self.prior else img * (1 - mask)
        x = torch.cat([base, mask], 1)
        o = self.dec(self.mid(self.enc(x)))
        return {'out': base + 0.5 * torch.tanh(o) if self.prior else torch.sigmoid(o)}


# ------------------------------------------------------------------ Mask-Aware Swin Transformer Inpainting (MAT-style, Li et al. 2022)
def _win_part(x, ws):
    B, H, W, C = x.shape
    return x.view(B, H // ws, ws, W // ws, ws, C).permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, C)


def _win_unpart(w, ws, H, W):
    Bn, N, C = w.shape
    B = Bn // ((H // ws) * (W // ws))
    return w.view(B, H // ws, W // ws, ws, ws, C).permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, C)


class MaskAwareWindowBlock(nn.Module):
    """Shifted-window multi-head self-attention with mask-validity bias and depthwise-conv FFN (MAT-style)."""
    def __init__(self, dim, heads=8, ws=8, shift=0, mlp_ratio=2.5):
        super().__init__()
        self.dim, self.heads, self.ws, self.shift = dim, heads, ws, shift
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        # 2D relative position bias
        self.rel_bias = nn.Parameter(torch.zeros((2 * ws - 1) * (2 * ws - 1), heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)
        coords = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing='ij')).flatten(1)
        rel = coords[:, :, None] - coords[:, None, :]
        rel[0] += ws - 1; rel[1] += ws - 1
        rel_idx = rel[0] * (2 * ws - 1) + rel[1]
        self.register_buffer('rel_idx', rel_idx.view(-1))
        self.mask_tau = nn.Parameter(torch.ones(1, heads, 1, 1) * 2.0)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hid)
        self.dw = nn.Conv2d(hid, hid, 3, padding=1, groups=hid)
        self.fc2 = nn.Linear(hid, dim)

    def forward(self, x, val):
        # x: B,C,H,W ; val: B,1,H,W in [0,1] (1 = valid/known)
        B, C, H, W = x.shape
        ws = self.ws
        pad_h = (ws - H % ws) % ws; pad_w = (ws - W % ws) % ws
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
            val = F.pad(val, (0, pad_w, 0, pad_h), mode='replicate')
        _, _, Hp, Wp = x.shape
        xh = self.norm1(x.permute(0, 2, 3, 1))
        vh = val.permute(0, 2, 3, 1)
        if self.shift > 0:
            xh = torch.roll(xh, shifts=(-self.shift, -self.shift), dims=(1, 2))
            vh = torch.roll(vh, shifts=(-self.shift, -self.shift), dims=(1, 2))
        xw = _win_part(xh, ws)                                     # Bn, L, C
        vw = _win_part(vh, ws)                                     # Bn, L, 1
        Bn, L, _ = xw.shape
        qkv = self.qkv(xw).view(Bn, L, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scale = (C // self.heads) ** -0.5
        attn = (q * scale) @ k.transpose(-2, -1)
        rb = self.rel_bias[self.rel_idx].view(L, L, self.heads).permute(2, 0, 1).unsqueeze(0)
        # Penalize unreliable/masked key tokens while progressively propagating validity
        mbias = -F.softplus(self.mask_tau) * (1.0 - vw.transpose(1, 2).unsqueeze(1))
        if self.shift > 0:
            img_mask = torch.zeros((1, Hp, Wp, 1), device=x.device)
            s = self.shift
            cnt = 0
            for hs in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
                for ws_ in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
                    img_mask[:, hs, ws_, :] = cnt; cnt += 1
            mw = _win_part(img_mask, ws).squeeze(-1)               # nW, L
            sw_mask = (mw.unsqueeze(1) - mw.unsqueeze(2)).ne(0).float() * (-100.0)
            attn = attn.view(B, -1, self.heads, L, L) + sw_mask.unsqueeze(0).unsqueeze(2)
            attn = attn.view(Bn, self.heads, L, L)
        attn = (attn + rb + mbias).softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(Bn, L, C)
        out = self.proj(out)
        # Update validity map via attention-weighted propagation of valid context
        new_vw = (attn.mean(1) @ vw).clamp(0, 1)
        new_vw = torch.maximum(vw, new_vw)
        xh = _win_unpart(out, ws, Hp, Wp)
        vh = _win_unpart(new_vw, ws, Hp, Wp)
        if self.shift > 0:
            xh = torch.roll(xh, shifts=(self.shift, self.shift), dims=(1, 2))
            vh = torch.roll(vh, shifts=(self.shift, self.shift), dims=(1, 2))
        x = x[:, :, :H, :W] + xh[:, :H, :W, :].permute(0, 3, 1, 2)
        val_out = vh[:, :H, :W, :].permute(0, 3, 1, 2)
        # Conv-FFN
        y = self.fc1(self.norm2(x.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        y = F.gelu(y + self.dw(y))
        y = self.fc2(y.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return x + y, val_out


class MATG(nn.Module):
    """Mask-Aware Transformer inpainting generator (~7.1M params, matched to LaMa/SG-LaMa)."""
    def __init__(self, ngf=48, dim=256, depth=8, heads=8, ws=8, prior=False):
        super().__init__()
        self.prior = prior
        self.e0 = nn.Sequential(conv(2, ngf, 7), nn.GELU())
        self.e1 = nn.Sequential(conv(ngf, ngf * 2, 3, 2), nn.GELU())
        self.e2 = nn.Sequential(conv(ngf * 2, ngf * 4, 3, 2), nn.GELU())
        self.e3 = nn.Sequential(conv(ngf * 4, dim, 3, 2), nn.GELU())
        self.blocks = nn.ModuleList([
            MaskAwareWindowBlock(dim, heads=heads, ws=ws, shift=0 if i % 2 == 0 else ws // 2)
            for i in range(depth)
        ])
        self.d2 = nn.Sequential(conv(dim + ngf * 4, ngf * 4, 3), nn.GELU(), conv(ngf * 4, ngf * 4, 3), nn.GELU())
        self.d1 = nn.Sequential(conv(ngf * 4 + ngf * 2, ngf * 2, 3), nn.GELU(), conv(ngf * 2, ngf * 2, 3), nn.GELU())
        self.d0 = nn.Sequential(conv(ngf * 2 + ngf, ngf, 3), nn.GELU(), conv(ngf, ngf, 3), nn.GELU())
        self.out = conv(ngf, 1, 7, bias=True)
        nn.init.normal_(self.out.weight, std=1e-3); nn.init.zeros_(self.out.bias)

    def forward(self, img, mask, init=None):
        base = init * mask + img * (1 - mask) if self.prior else img * (1 - mask)
        h0 = self.e0(torch.cat([base, mask], 1))
        h1 = self.e1(h0)
        h2 = self.e2(h1)
        h = self.e3(h2)
        val = 1.0 - F.avg_pool2d(mask, 8)
        for blk in self.blocks:
            h, val = blk(h, val)
        h = self.d2(torch.cat([F.interpolate(h, size=h2.shape[-2:], mode='bilinear', align_corners=False), h2], 1))
        h = self.d1(torch.cat([F.interpolate(h, size=h1.shape[-2:], mode='bilinear', align_corners=False), h1], 1))
        h = self.d0(torch.cat([F.interpolate(h, size=h0.shape[-2:], mode='bilinear', align_corners=False), h0], 1))
        o = self.out(h)
        return {'out': base + 0.5 * torch.tanh(o) if self.prior else torch.sigmoid(o)}


# ------------------------------------------------------------------ Conditional Denoising Diffusion Inpainting (DDPM / DDIM)
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -emb)
        emb = t.float()[:, None] * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class DiffResBlock(nn.Module):
    def __init__(self, ci, co, tdim):
        super().__init__()
        self.n1 = nn.GroupNorm(min(16, ci), ci)
        self.c1 = nn.Conv2d(ci, co, 3, padding=1)
        self.tmlp = nn.Sequential(nn.SiLU(), nn.Linear(tdim, co * 2))
        self.n2 = nn.GroupNorm(min(16, co), co)
        self.c2 = nn.Conv2d(co, co, 3, padding=1)
        self.skip = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.tmlp(temb).unsqueeze(-1).unsqueeze(-1).chunk(2, 1)
        h = self.c2(F.silu(self.n2(h) * (1 + scale) + shift))
        return h + self.skip(x)


class DiffAttn(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(min(16, c), c)
        self.qkv = nn.Conv2d(c, c * 3, 1)
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(self.norm(x)).view(B, 3, self.heads, C // self.heads, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        out = F.scaled_dot_product_attention(q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1))
        out = out.transpose(-2, -1).contiguous().view(B, C, H, W)
        return x + self.proj(out)


class DDPMG(nn.Module):
    """Conditional denoising diffusion U-Net for image inpainting (Palette/LDM conditioning [x_t, x_obs, mask]).
    Uses lossless 2x2 PixelUnshuffle stem into a 4-scale ResUNet with self-attention at 1/8 and 1/16 resolutions,
    trained with epsilon-prediction under cosine noise schedule (T=1000) and evaluated via 25-step DDIM sampling.
    """
    def __init__(self, base_c=64, T=1000):
        super().__init__()
        self.T = T
        self.is_diffusion = True
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        ac = torch.cos((steps + 0.008) / 1.008 * math.pi * 0.5) ** 2
        ac = ac / ac[0]
        betas = torch.clamp(1 - ac[1:] / ac[:-1], 1e-4, 0.999).float()
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        self.register_buffer('abar', abar)
        self.register_buffer('sqrt_abar', torch.sqrt(abar))
        self.register_buffer('sqrt_1m_abar', torch.sqrt(1.0 - abar))

        tdim = base_c * 4
        self.temb = nn.Sequential(SinusoidalPosEmb(base_c), nn.Linear(base_c, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.unshuf = nn.PixelUnshuffle(2)                         # 3 x H x W -> 12 x H/2 x W/2 (lossless)
        self.shuf = nn.PixelShuffle(2)                             # 4 x H/2 x W/2 -> 1 x H x W (lossless)
        c = [base_c, base_c * 2, base_c * 3, base_c * 4]
        self.in_conv = nn.Conv2d(12, c[0], 3, padding=1)
        self.e0 = DiffResBlock(c[0], c[0], tdim)                   # H/2
        self.down1 = nn.Conv2d(c[0], c[0], 3, 2, 1)
        self.e1 = DiffResBlock(c[0], c[1], tdim)                   # H/4
        self.down2 = nn.Conv2d(c[1], c[1], 3, 2, 1)
        self.e2 = nn.ModuleList([DiffResBlock(c[1], c[2], tdim), DiffAttn(c[2])])   # H/8
        self.down3 = nn.Conv2d(c[2], c[2], 3, 2, 1)
        self.e3 = nn.ModuleList([DiffResBlock(c[2], c[3], tdim), DiffAttn(c[3])])   # H/16
        self.mid = nn.ModuleList([DiffResBlock(c[3], c[3], tdim), DiffAttn(c[3]), DiffResBlock(c[3], c[3], tdim)])
        self.u2 = DiffResBlock(c[3] + c[2], c[2], tdim)
        self.u1 = DiffResBlock(c[2] + c[1], c[1], tdim)
        self.u0 = DiffResBlock(c[1] + c[0], c[0], tdim)
        self.out = nn.Sequential(nn.GroupNorm(16, c[0]), nn.SiLU(), nn.Conv2d(c[0], 4, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def net(self, xt, x_obs, mask, t):
        te = self.temb(t)
        x_in = self.unshuf(torch.cat([xt, x_obs, mask], 1))
        h0 = self.e0(self.in_conv(x_in), te)
        h1 = self.e1(self.down1(h0), te)
        h2 = self.e2[1](self.e2[0](self.down2(h1), te))
        h3 = self.e3[1](self.e3[0](self.down3(h2), te))
        h = self.mid[2](self.mid[1](self.mid[0](h3, te)), te)
        h = self.u2(torch.cat([F.interpolate(h, size=h2.shape[-2:], mode='nearest'), h2], 1), te)
        h = self.u1(torch.cat([F.interpolate(h, size=h1.shape[-2:], mode='nearest'), h1], 1), te)
        h = self.u0(torch.cat([F.interpolate(h, size=h0.shape[-2:], mode='nearest'), h0], 1), te)
        return self.shuf(self.out(h))

    def loss(self, img, mask):
        B = img.shape[0]
        x0 = img * 2.0 - 1.0
        x_obs = (img * (1.0 - mask)) * 2.0 - 1.0
        t = torch.randint(0, self.T, (B,), device=img.device)
        noise = torch.randn_like(x0)
        xt = self.sqrt_abar[t].view(B, 1, 1, 1) * x0 + self.sqrt_1m_abar[t].view(B, 1, 1, 1) * noise
        pred = self.net(xt, x_obs, mask, t)
        w = (1.0 + 5.0 * mask)
        w = w / w.mean()
        return (w * (pred.float() - noise) ** 2).mean()

    @torch.no_grad()
    def forward(self, img, mask, init=None, steps=25, seed=0):
        B, _, H, W = img.shape
        x_obs01 = img * (1.0 - mask)
        x_obs = x_obs01 * 2.0 - 1.0
        g = torch.Generator(device=img.device)
        g.manual_seed(seed)
        xt = torch.randn((B, 1, H, W), generator=g, device=img.device, dtype=img.dtype)
        ts = torch.linspace(self.T - 1, 0, steps, device=img.device).long()
        for idx, t_cur in enumerate(ts):
            tb = torch.full((B,), int(t_cur), device=img.device, dtype=torch.long)
            eps = self.net(xt, x_obs, mask, tb).float()
            ab = self.abar[t_cur]
            x0_pred = ((xt.float() - torch.sqrt(1.0 - ab) * eps) / torch.sqrt(ab)).clamp(-1.0, 1.0)
            # Enforce exact observed context at x0 level before DDIM step
            x0_pred = mask * x0_pred + (1.0 - mask) * x_obs.float()
            if idx < len(ts) - 1:
                ab_prev = self.abar[ts[idx + 1]]
                xt = (torch.sqrt(ab_prev) * x0_pred + torch.sqrt(1.0 - ab_prev) * eps).to(img.dtype)
            else:
                xt = x0_pred
        return {'out': ((xt.float() + 1.0) * 0.5).clamp(0.0, 1.0)}


# ------------------------------------------------------------------ discriminator
class PatchD(nn.Module):
    def __init__(self, ndf=64):
        super().__init__()
        def blk(ci, co, s):
            return nn.Sequential(nn.Conv2d(ci, co, 4, s, 1), nn.LeakyReLU(0.2, True))
        self.b = nn.ModuleList([blk(1, ndf, 2), blk(ndf, ndf * 2, 2), blk(ndf * 2, ndf * 4, 2), blk(ndf * 4, ndf * 8, 1)])
        self.out = nn.Conv2d(ndf * 8, 1, 4, 1, 1)

    def forward(self, x):
        feats = []
        for b in self.b:
            x = b(x); feats.append(x)
        return self.out(x), feats


CONFIGS = {
    'lama': dict(cls='lama'),
    'lama_ns': dict(cls='lama', prior=True),
    'ours': dict(cls='lama', gate=True, struct=True, prior=True, extra=True),
    'ours_noprior': dict(cls='lama', gate=True, struct=True, prior=False, extra=True),
    'ours_nogate': dict(cls='lama', gate=False, struct=True, prior=True, extra=True),
    'ours_nostruct': dict(cls='lama', gate=True, struct=False, prior=True, extra=True),
    'ours_noloss': dict(cls='lama', gate=True, struct=True, prior=True, extra=False),
    'ours_gradonly': dict(cls='lama', gate=True, struct=True, prior=True, extra_grad=True, extra_ffl=False),
    'ours_fflonly': dict(cls='lama', gate=True, struct=True, prior=True, extra_grad=False, extra_ffl=True),
    'gated': dict(cls='gated'),
    'gated_ns': dict(cls='gated', prior=True),
    'aot': dict(cls='aot'),
    'aot_ns': dict(cls='aot', prior=True),
    'mat': dict(cls='mat'),
    'mat_ns': dict(cls='mat', prior=True),
    'ddpm': dict(cls='ddpm'),
}


def build(name):
    c = CONFIGS[name]
    if c['cls'] == 'lama':
        return LaMaG(gate=c.get('gate', False), struct=c.get('struct', False), prior=c.get('prior', False))
    if c['cls'] == 'gated':
        return GatedUNet(prior=c.get('prior', False))
    if c['cls'] == 'aot':
        return AOTG(prior=c.get('prior', False))
    if c['cls'] == 'mat':
        return MATG(prior=c.get('prior', False))
    if c['cls'] == 'ddpm':
        return DDPMG()
    raise ValueError(f'Unknown config {name}')
