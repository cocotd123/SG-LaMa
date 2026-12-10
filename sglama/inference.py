"""Model loading and batched inference helpers."""
import numpy as np
import torch
import torch.nn.functional as F
from . import models
from .pde import ns_fill


def ns_batch(imgs, ms):
    """Leak-free Navier-Stokes pre-fill for a stack of float images in [0, 1] and masks."""
    return np.stack([ns_fill((i * 255 + 0.5).astype(np.uint8), m) for i, m in zip(imgs, ms)])


def load_model(name, ckpt, device='cuda'):
    G = models.build(name).to(device)
    G.load_state_dict(torch.load(ckpt, map_location=device), strict=True)
    return G.eval()


@torch.no_grad()
def run_learned(G, imgs, ms, ns_pre=None, bs=8, device='cuda'):
    """Raw network outputs for float images (N, H, W) in [0, 1] and masks (N, H, W), 1 = missing.
    Composite with `out * m + img * (1 - m)` to keep known pixels."""
    is_diff = getattr(G, 'is_diffusion', False)
    if is_diff and imgs.shape[1] >= 512:
        bs = 4
    use_amp = str(device).startswith('cuda')
    outs = []
    for k in range(0, len(imgs), bs):
        i = torch.from_numpy(imgs[k:k + bs])[:, None].to(device)
        m = torch.from_numpy(ms[k:k + bs])[:, None].to(device)
        ini = None
        if getattr(G, 'prior', False):
            arr_ini = ns_pre[k:k + bs] if ns_pre is not None else ns_batch(imgs[k:k + bs], ms[k:k + bs])
            ini = torch.from_numpy(arr_ini)[:, None].to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            o = G(i, m, ini)['out']
        outs.append(o.float().clamp(0, 1)[:, 0].cpu().numpy())
    return np.concatenate(outs)


def restore(G, img_u8, mask, device='cuda'):
    """Restore one grayscale uint8 image of any size. `mask` is nonzero where pixels are missing.
    The image is reflect-padded to a multiple of 8 (three stride-2 stages) and cropped back."""
    H, W = img_u8.shape
    ph, pw = (-H) % 8, (-W) % 8
    img = np.pad(img_u8, ((0, ph), (0, pw)), mode='reflect').astype(np.float32) / 255.0
    m = np.pad((mask > 0).astype(np.float32), ((0, ph), (0, pw)), mode='reflect')
    out = run_learned(G, img[None], m[None], bs=1, device=device)[0]
    comp = out * m + img * (1 - m)
    return (np.clip(comp[:H, :W], 0, 1) * 255 + 0.5).astype(np.uint8)
