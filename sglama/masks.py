"""Mask generators. Sizes are expressed relative to a 128-px reference and scaled by S/128.
Types: thin (narrow strokes), thick (wide strokes, LaMa-style), box (LaMa box masks),
damage (woodblock-print deterioration: wormholes, grain-aligned cracks, ink flaking, edge loss)."""
import numpy as np
import cv2

TYPES = ['thin', 'thick', 'box', 'damage']


def _strokes(rng, S, n, wmin, wmax, maxlen, maxv=5):
    m = np.zeros((S, S), np.uint8)
    for _ in range(n):
        x, y = rng.integers(0, S, 2)
        for _ in range(rng.integers(1, maxv + 1)):
            a = rng.uniform(0, 2 * np.pi)
            l = rng.uniform(maxlen * 0.3, maxlen)
            w = int(rng.uniform(wmin, wmax))
            x2 = int(np.clip(x + l * np.cos(a), 0, S - 1)); y2 = int(np.clip(y + l * np.sin(a), 0, S - 1))
            cv2.line(m, (int(x), int(y)), (x2, y2), 1, max(1, w))
            x, y = x2, y2
    return m


def thin(rng, S):
    k = S / 128
    return _strokes(rng, S, rng.integers(2, 6), 2 * k, 6 * k, 40 * k)


def thick(rng, S):
    k = S / 128
    return _strokes(rng, S, rng.integers(1, 4), 8 * k, 20 * k, 50 * k, maxv=4)


def box(rng, S):
    m = np.zeros((S, S), np.uint8)
    for _ in range(rng.integers(1, 3)):
        h, w = (rng.uniform(0.15, 0.55, 2) * S).astype(int)
        y, x = rng.integers(0, S - h), rng.integers(0, S - w)
        m[y:y + h, x:x + w] = 1
    return m


def damage(rng, S):
    k = S / 128
    m = np.zeros((S, S), np.uint8)
    kinds = rng.choice(['worm', 'crack', 'flake', 'edge'], size=rng.integers(1, 3), replace=False)
    for kd in kinds:
        if kd == 'worm':  # clustered wormholes / insect tunnels
            for _ in range(rng.integers(1, 3)):
                cx, cy = rng.integers(0, S, 2)
                for _ in range(rng.integers(4, 14)):
                    px = int(cx + rng.normal(0, 14 * k)); py = int(cy + rng.normal(0, 14 * k))
                    ax = int(rng.uniform(1.5, 7) * k); ay = int(ax * rng.uniform(0.5, 1.5))
                    cv2.ellipse(m, (px, py), (max(1, ax), max(1, ay)), rng.uniform(0, 180), 0, 360, 1, -1)
                if rng.random() < 0.6:  # tunnel connecting holes
                    pts = np.cumsum(rng.normal(0, 6 * k, (8, 2)), 0) + [cx, cy]
                    cv2.polylines(m, [pts.astype(np.int32)], False, 1, max(1, int(rng.uniform(2, 5) * k)))
        elif kd == 'crack':  # cracks along the wood grain of the printing block
            vertical = rng.random() < 0.5
            for _ in range(rng.integers(1, 4)):
                t = rng.integers(0, S)
                n = 24
                s_ = np.linspace(0, S, n)
                off = t + np.cumsum(rng.normal(0, 1.5 * k, n))
                pts = np.stack([off, s_], 1) if vertical else np.stack([s_, off], 1)
                cv2.polylines(m, [pts.astype(np.int32)], False, 1, max(1, int(rng.uniform(1, 4) * k)))
        elif kd == 'flake':  # ink/paper flaking: thresholded smooth noise
            g = rng.random((S // 8 + 2, S // 8 + 2)).astype(np.float32)
            g = cv2.resize(g, (S, S), interpolation=cv2.INTER_CUBIC)
            g = cv2.GaussianBlur(g, (0, 0), 3 * k)
            thr = np.quantile(g, 1 - rng.uniform(0.05, 0.25))
            m |= (g > thr).astype(np.uint8)
        else:  # broken block edge / torn margin
            side = rng.integers(4)
            depth = rng.uniform(0.1, 0.35) * S
            prof = np.clip(depth + np.cumsum(rng.normal(0, 2 * k, S)), 2, S * 0.5).astype(int)
            e = np.zeros((S, S), np.uint8)
            for i in range(S):
                e[i, :prof[i]] = 1
            e = np.rot90(e, side)
            m |= e
    return m


GEN = {'thin': thin, 'thick': thick, 'box': box, 'damage': damage}


def sample(rng, S, kind=None, lo=0.03, hi=0.6):
    for _ in range(50):
        kd = kind or rng.choice(TYPES, p=[0.25, 0.25, 0.2, 0.3])
        m = GEN[kd](rng, S)
        r = m.mean()
        if lo <= r <= hi:
            return m.astype(np.float32), kd
    return m.astype(np.float32), kd
