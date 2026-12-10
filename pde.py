"""Leak-free classical PDE inpainting with homogeneous Neumann boundary conditions.

OpenCV's cv2.inpaint internally pads `src` with BORDER_REPLICATE and `mask` with 0 (known)
on the 1-pixel outer frame. Passing an unmasked image leaks ground-truth border pixels whenever
a hole touches the image edge, whereas passing a zero-masked image without padding injects an
artificial black Dirichlet boundary outside the crop. Reflecting both the masked image and the
mask beyond the maximum hole radius imposes homogeneous Neumann boundary conditions (du/dn = 0)
with strictly zero dependence on hidden pixels inside the mask.
"""
import numpy as np
import cv2


def pde_inpaint(u8_img, mask, radius=5, flag=cv2.INPAINT_NS):
    mk = (mask > 0).astype(np.uint8)
    if not mk.any():
        return u8_img.copy()
    # Strictly erase hidden ground-truth pixels before any PDE step
    u_obs = np.where(mk > 0, 0, u8_img).astype(np.uint8)
    touches_border = (mk[0, :].any() or mk[-1, :].any() or mk[:, 0].any() or mk[:, -1].any())
    if not touches_border:
        return cv2.inpaint(u_obs, mk, radius, flag)
    dmax = int(np.ceil(cv2.distanceTransform(mk, cv2.DIST_L2, 5).max()) * 2) + radius + 4
    dmax = min(dmax, max(u_obs.shape) - 1)
    u_pad = np.pad(u_obs, dmax, mode='reflect')
    m_pad = np.pad(mk, dmax, mode='reflect')
    out = cv2.inpaint(u_pad, m_pad, radius, flag)
    return out[dmax:-dmax, dmax:-dmax]


def ns_fill(u8_img, mask, radius=5):
    return pde_inpaint(u8_img, mask, radius=radius, flag=cv2.INPAINT_NS).astype(np.float32) / 255.0


def telea_fill(u8_img, mask, radius=5):
    return pde_inpaint(u8_img, mask, radius=radius, flag=cv2.INPAINT_TELEA).astype(np.float32) / 255.0
