"""Image-quality, stroke-structure and reference-free real-damage metrics used in the paper.
All images are float32 arrays in [0, 1]; masks are arrays with 1 = missing pixel."""
import numpy as np
import cv2
from skimage.metrics import structural_similarity
from skimage.morphology import skeletonize


def ink_map(u8):
    """Binary ink map (1 = ink) by adaptive mean thresholding; also the ISP training target."""
    return cv2.adaptiveThreshold(u8, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10).astype(np.float32)


def psnr(a, b):
    return float(10 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-10)))


def psnr_hole(a, b, m):
    mm = m > 0
    if not mm.any():
        return 50.0
    mse = max(float(((a[mm] - b[mm]) ** 2).mean()), 1e-10)
    return float(10 * np.log10(1.0 / mse))


def gmsd(a, b):
    k = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], np.float32) / 3
    def gm(x):
        return np.sqrt(cv2.filter2D(x, -1, k) ** 2 + cv2.filter2D(x, -1, k.T) ** 2)
    g1, g2 = gm(a), gm(b); c = 0.0026
    return float(((2 * g1 * g2 + c) / (g1 ** 2 + g2 ** 2 + c)).std())


def edge_f1(pred, gt, m, tol=1):
    """F1 of Canny edge pixels inside the (dilated) hole, matched within `tol` pixels."""
    e1 = cv2.Canny((pred * 255).astype(np.uint8), 50, 150) > 0
    e2 = cv2.Canny((gt * 255).astype(np.uint8), 50, 150) > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    mm = cv2.dilate(m.astype(np.uint8), k) > 0
    e1 &= mm; e2 &= mm
    if e1.sum() == 0 and e2.sum() == 0:
        return 1.0
    d1 = cv2.dilate(e1.astype(np.uint8), k) > 0; d2 = cv2.dilate(e2.astype(np.uint8), k) > 0
    p = (e1 & d2).sum() / max(1, e1.sum()); r = (e2 & d1).sum() / max(1, e2.sum())
    return float(2 * p * r / max(p + r, 1e-8))


def skel_f1(pred, gt, m, tol=1):
    b1 = ink_map((pred * 255).astype(np.uint8)) > 0
    b2 = ink_map((gt * 255).astype(np.uint8)) > 0
    mm = m > 0
    s1 = skeletonize(b1) & mm
    s2 = skeletonize(b2) & mm
    if s1.sum() == 0 and s2.sum() == 0:
        return 1.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    d1 = cv2.dilate(s1.astype(np.uint8), k) > 0
    d2 = cv2.dilate(s2.astype(np.uint8), k) > 0
    p = (s1 & d2).sum() / max(1, s1.sum())
    r = (s2 & d1).sum() / max(1, s2.sum())
    return float(2 * p * r / max(p + r, 1e-8))


def ink_iou(pred, gt, m):
    a = ink_map((pred * 255).astype(np.uint8)) > 0
    b = ink_map((gt * 255).astype(np.uint8)) > 0
    mm = m > 0; a &= mm; b &= mm; u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def metrics(c, g, m):
    """Per-image metrics of composite `c` against ground truth `g` with hole mask `m`."""
    return dict(
        psnr=psnr(c, g),
        psnr_hole=psnr_hole(c, g, m),
        ssim=float(structural_similarity(g, c, data_range=1.0)),
        l1=float(np.abs(c - g)[m > 0].mean() * 100),
        gmsd=gmsd(c, g),
        ef1=edge_f1(c, g, m),
        skf1=skel_f1(c, g, m),
        iou=ink_iou(c, g, m),
    )


def fid(f1, f2):
    from scipy import linalg
    m1, m2 = f1.mean(0), f2.mean(0); s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


def kid_x1000(f1, f2):
    """Unbiased polynomial-kernel MMD (degree 3) x 10^3 (Binkowski et al., ICLR 2018)."""
    d = f1.shape[1]
    kxx = (f1 @ f1.T / d + 1.0) ** 3
    kyy = (f2 @ f2.T / d + 1.0) ** 3
    kxy = (f1 @ f2.T / d + 1.0) ** 3
    n, m = len(f1), len(f2)
    sum_xx = (kxx.sum() - np.trace(kxx)) / max(1, n * (n - 1))
    sum_yy = (kyy.sum() - np.trace(kyy)) / max(1, m * (m - 1))
    return float((sum_xx + sum_yy - 2.0 * kxy.mean()) * 1000.0)


def real_damage_metrics(comp, orig, m):
    """Reference-free metrics on genuinely damaged crops (Set R): paper-tone shift (pts, %), seam boundary-to-ring
    gradient ratio (bgr), stroke continuation rate (scr, %) and hole intensity span (sharp, %)."""
    mk = (m > 0).astype(np.uint8)
    u_comp = (comp * 255 + 0.5).astype(np.uint8)
    u_orig = (orig * 255 + 0.5).astype(np.uint8)
    ring12 = cv2.dilate(mk, np.ones((25, 25), np.uint8)) - cv2.dilate(mk, np.ones((3, 3), np.uint8))
    ring_paper = orig[(ring12 > 0) & (u_orig >= 165)]
    hole_paper = comp[(mk > 0) & (u_comp >= 165)]
    if len(ring_paper) >= 20 and len(hole_paper) >= 10:
        pts = float(abs(np.median(hole_paper) - np.median(ring_paper)) * 100.0)
    else:
        pts = 0.0
    gx = cv2.Sobel(comp, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(comp, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.hypot(gx, gy)
    seam = cv2.dilate(mk, np.ones((3, 3), np.uint8)) - cv2.erode(mk, np.ones((3, 3), np.uint8))
    bgr = float(gm[seam > 0].mean() / max(float(gm[ring12 > 0].mean()), 1e-4))
    # stroke continuation: ink entering the hole across its outer rim and reaching >= 3 px inside after restoration
    ink_o = ink_map(u_orig) > 0
    ink_c = ink_map(u_comp) > 0
    outer_rim = (cv2.dilate(mk, np.ones((5, 5), np.uint8)) - mk) > 0
    entry = ink_o & outer_rim
    num_e, lab_e = cv2.connectedComponents(entry.astype(np.uint8), connectivity=8)
    inner_core = cv2.erode(mk, np.ones((5, 5), np.uint8)) > 0
    if not inner_core.any():
        inner_core = mk > 0
    bridged = 0
    total_e = max(0, num_e - 1)
    if total_e > 0:
        union_ink = (ink_c & ((mk > 0) | outer_rim)).astype(np.uint8)
        _, lab_u = cv2.connectedComponents(union_ink, connectivity=8)
        for eid in range(1, num_e):
            em = (lab_e == eid)
            ulabs = set(lab_u[em].tolist()) - {0}
            for ul in ulabs:
                if ((lab_u == ul) & inner_core).sum() >= 2:
                    bridged += 1
                    break
        scr = 100.0 * bridged / total_e
    else:
        scr = 100.0
    vals_h = comp[mk > 0]
    sharp = float((np.percentile(vals_h, 90) - np.percentile(vals_h, 10)) * 100.0) if len(vals_h) > 10 else 0.0
    return dict(pts=pts, bgr=bgr, scr=scr, sharp=sharp)
