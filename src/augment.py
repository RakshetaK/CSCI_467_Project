"""Data augmentation for OptDigits and PenDigits.

The augmentation works on the *raw* data, not on the features. The transformed
digit is then passed through the same preprocessing that built the UCI files:

- OptDigits: the 32x32 bitmaps in optdigits-orig.*.Z.
  transform -> re-normalize to the original NIST frame -> 4x4 block counts.
- PenDigits: the stroke trajectories in pendigits-orig.*.Z.
  transform -> generate_dataset/features.py:pen_features (resample to 8 points,
  min-max scale each axis to 0..100).

Both preprocessing pipelines normalize position and size:
- NIST stretches every bitmap so the digit fills the full 32-pixel height.
- pen_features scales x and y independently to 0..100.
So shifting or scaling a digit does nothing (or produces digits unlike any
real one). The transforms that survive are the ones that change shape: slant
(shear), rotation, local wobble, pen thickness and stroke order.

Usage:
    raw = load_raw("pendigits", "tra")            # aligned with data.load rows
    X_aug, y_aug = augment_set("pendigits", raw, y, idx, AugConfig(), k=4, seed=0)
"""
import importlib.util
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from src import data

# Reuse the preprocessing that generate_dataset/verify.py checks against every UCI row.
_FEATURES_PY = Path(__file__).resolve().parent.parent / "generate_dataset" / "features.py"
_spec = importlib.util.spec_from_file_location("pen_preprocessing", _FEATURES_PY)
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

TRANSFORMS = ("rotate", "shear", "wobble", "thickness", "order")
VALID = {"optdigits": {"rotate", "shear", "wobble", "thickness"},
         "pendigits": {"rotate", "shear", "wobble", "order"}}


@dataclass(frozen=True)
class AugConfig:
    """Which transforms to apply and how strong they are.

    strength multiplies every continuous magnitude below, so one number can be
    tuned on the validation set.
    """
    transforms: frozenset = field(default_factory=lambda: frozenset(TRANSFORMS))
    strength: float = 1.0
    rot_deg: float = 8.0        # std of rotation angle, degrees
    shear: float = 0.15         # std of horizontal shear (slant), dx/dy
    wobble: float = 0.04        # std of smooth local displacement, fraction of digit height
    p_thick: float = 0.3        # OptDigits: chance of a thicker or thinner pen (each p/2)
    p_order: float = 0.5        # PenDigits: chance of reordering/reversing strokes

    def uses(self, name):
        return set(self.transforms) & VALID[name]

    def label(self, name=None):
        ts = sorted(self.uses(name) if name else self.transforms)
        return ("+".join(ts) or "none") + (f"@{self.strength:g}" if ts else "")


def config(transforms=TRANSFORMS, strength=1.0, **kw):
    return AugConfig(transforms=frozenset(transforms), strength=strength, **kw)


# ----------------------------------------------------------------- raw data

def _read_optical_orig(text):
    bitmaps, labels, rows = [], [], []
    for line in text.splitlines():
        s = line.strip()
        if len(s) == 32 and set(s) <= {"0", "1"}:
            rows.append([int(c) for c in s])
        elif len(rows) == 32 and s.isdigit():
            bitmaps.append(rows)
            labels.append(int(s))
            rows = []
    return np.array(bitmaps, dtype=np.uint8), np.array(labels)


# optdigits.tra is the authors' training, validation and writer-dependent test
# files concatenated; optdigits.tes is their writer-independent test file.
_OPT_PARTS = {"tra": ["tra", "cv", "wdep"], "tes": ["windep"]}


def load_raw(name, split):
    """Raw digits for name/split, row-aligned with data.load(name, split).

    OptDigits: uint8 array (n, 32, 32). PenDigits: list of stroke lists, each
    stroke an (m, 2) float array in tablet units, y pointing up.
    """
    _, y, _ = data.load(name, split)
    if name == "optdigits":
        parts = [_read_optical_orig(data._read_compressed(data.OPT_DIR / f"optdigits-orig.{p}.Z"))
                 for p in _OPT_PARTS[split]]
        raw = np.concatenate([b for b, _ in parts])
        labels = np.concatenate([l for _, l in parts])
    elif name == "pendigits":
        samples = F.read_unipen(data._read_compressed(data.PEN_DIR / f"pendigits-orig.{split}.Z"))
        raw = [[np.array(s, dtype=float)[:, :2] for s in smp["strokes"]] for smp in samples]
        labels = np.array([smp["label"] for smp in samples])
    else:
        raise ValueError(name)
    assert np.array_equal(labels, y), "raw files are not aligned with the processed rows"
    return raw


def featurize(name, raw_digit):
    """Raw digit -> the UCI feature vector (unscaled integers)."""
    if name == "optdigits":
        return F.block_counts(raw_digit)
    return F.pen_features(raw_digit)


# ----------------------------------------------------------- shared geometry

def _affine(rng, cfg, s):
    """Random 2x2 linear map: rotation after shear (slant)."""
    A = np.eye(2)
    if "shear" in cfg.transforms:
        A = np.array([[1.0, rng.normal(0, cfg.shear * s)], [0.0, 1.0]]) @ A
    if "rotate" in cfg.transforms:
        t = np.deg2rad(rng.normal(0, cfg.rot_deg * s))
        A = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ A
    return A


def _smooth_field(rng, sigma, n_ctrl=4):
    """Smooth random 2-D displacement field d(u) on the unit square.

    Bilinear interpolation of Gaussian offsets on an n_ctrl x n_ctrl grid of
    control points, so nearby points move together (a wobbly pen, not noise).
    Returns a function mapping (m, 2) points in [0, 1]^2 to (m, 2) offsets.
    """
    ctrl = rng.normal(0, sigma, (n_ctrl, n_ctrl, 2))

    def field_at(u):
        g = np.clip(u, 0, 1) * (n_ctrl - 1)
        i = np.minimum(g.astype(int), n_ctrl - 2)
        f = g - i
        c00 = ctrl[i[:, 0], i[:, 1]]
        c10 = ctrl[i[:, 0] + 1, i[:, 1]]
        c01 = ctrl[i[:, 0], i[:, 1] + 1]
        c11 = ctrl[i[:, 0] + 1, i[:, 1] + 1]
        fx, fy = f[:, :1], f[:, 1:]
        return (c00 * (1 - fx) * (1 - fy) + c10 * fx * (1 - fy)
                + c01 * (1 - fx) * fy + c11 * fx * fy)
    return field_at


# ----------------------------------------------------------------- OptDigits

def _shift(b, dr, dc):
    out = np.zeros_like(b)
    out[max(dr, 0):b.shape[0] + min(dr, 0), max(dc, 0):b.shape[1] + min(dc, 0)] = \
        b[max(-dr, 0):b.shape[0] + min(-dr, 0), max(-dc, 0):b.shape[1] + min(-dc, 0)]
    return out


def _dilate(b):
    return b | _shift(b, 1, 0) | _shift(b, -1, 0) | _shift(b, 0, 1) | _shift(b, 0, -1)


def _erode(b):
    out = b & _shift(b, 1, 0) & _shift(b, -1, 0) & _shift(b, 0, 1) & _shift(b, 0, -1)
    return out if out.sum() >= 0.5 * b.sum() else b   # don't erase thin digits


def _bilinear(img, x, y):
    """Sample img (rows=y, cols=x, value at pixel centres) at float coords; 0 outside."""
    h, w = img.shape
    pad = np.pad(img.astype(float), 1)
    xs, ys = x - 0.5 + 1, y - 0.5 + 1          # pixel-centre coords in the padded image
    x0 = np.clip(np.floor(xs).astype(int), 0, w)
    y0 = np.clip(np.floor(ys).astype(int), 0, h)
    fx = np.clip(xs - x0, 0, 1)
    fy = np.clip(ys - y0, 0, 1)
    return (pad[y0, x0] * (1 - fx) * (1 - fy) + pad[y0, x0 + 1] * fx * (1 - fy)
            + pad[y0 + 1, x0] * (1 - fx) * fy + pad[y0 + 1, x0 + 1] * fx * fy)


def _bbox(b):
    rows, cols = np.flatnonzero(b.any(1)), np.flatnonzero(b.any(0))
    # continuous extent: [left, right) x [top, bottom)
    return np.array([cols[0], rows[0]], float), np.array([cols[-1] + 1, rows[-1] + 1], float)


def augment_bitmap(b, rng, cfg):
    """Distort a 32x32 0/1 bitmap and re-normalize it into its original frame.

    NIST stretched every digit's bounding box to fill the frame, so after the
    distortion we map the new bounding box back onto the original one. The
    slant/rotation/wobble remains visible in the stroke shapes, but the digit
    stays the same size and position as real OptDigits samples.
    """
    s = cfg.strength
    b = b.astype(bool)
    if "thickness" in cfg.transforms:
        r = rng.random()
        if r < cfg.p_thick / 2:
            b = _dilate(b)
        elif r < cfg.p_thick:
            b = _erode(b)
    if not b.any():
        return b.astype(np.uint8)
    target_lo, target_hi = _bbox(b)

    # Forward map of a point p (x=col, y=row, centred on c): p -> A (p - c) + wobble.
    A = _affine(rng, cfg, s)
    A_inv = np.linalg.inv(A)
    c = np.array([16.0, 16.0])
    wob = (_smooth_field(rng, cfg.wobble * s * 32)
           if "wobble" in cfg.transforms else None)

    # Extent of the distorted ink: forward-map the corners of every ink pixel.
    r_, c_ = np.nonzero(b)
    corners = np.concatenate([np.c_[c_ + dx, r_ + dy] for dx in (0, 1) for dy in (0, 1)])
    fwd = (corners - c) @ A.T
    if wob is not None:
        fwd = fwd + wob(corners / 32)
    lo, hi = fwd.min(0), fwd.max(0)

    # Output pixel centre q -> position in the distorted frame -> source pixel.
    qy, qx = np.mgrid[0:32, 0:32] + 0.5
    q = np.c_[qx.ravel(), qy.ravel()]
    u = (q - target_lo) / (target_hi - target_lo)
    t = lo + u * (hi - lo)
    src = t @ A_inv.T + c
    if wob is not None:
        # Invert the small wobble by fixed-point iteration: p = A^-1 (t - wob(p)) + c.
        for _ in range(3):
            src = (t - wob(src / 32)) @ A_inv.T + c
    out = _bilinear(b, src[:, 0], src[:, 1]).reshape(32, 32) >= 0.5
    return out.astype(np.uint8)


# ----------------------------------------------------------------- PenDigits

def augment_strokes(strokes, rng, cfg):
    """Distort a trajectory (list of (m, 2) arrays, tablet units)."""
    s = cfg.strength
    strokes = [st.copy() for st in strokes]
    if "order" in cfg.transforms and len(strokes) > 1 and rng.random() < cfg.p_order:
        # Writers differ in which stroke comes first (the bar of a 7, the two
        # halves of a 4 or 5) and in which direction they draw it.
        strokes = [strokes[i] for i in rng.permutation(len(strokes))]
        i = rng.integers(len(strokes))
        strokes[i] = strokes[i][::-1]

    pts = np.concatenate(strokes)
    lo, hi = pts.min(0), pts.max(0)
    size = max(hi[1] - lo[1], hi[0] - lo[0], 1.0)
    c = (lo + hi) / 2
    A = _affine(rng, cfg, s)
    wob = (_smooth_field(rng, cfg.wobble * s * size)
           if "wobble" in cfg.transforms else None)
    out = []
    for st in strokes:
        p = (st - c) @ A.T + c
        if wob is not None:
            p = p + wob((st - lo) / size)
        out.append(p)
    return out


# ------------------------------------------------------------------ datasets

def augment_one(name, raw_digit, rng, cfg):
    if name == "optdigits":
        return augment_bitmap(raw_digit, rng, cfg)
    return augment_strokes(raw_digit, rng, cfg)


def augment_set(name, raw, y, idx, cfg, k, seed=0, include_original=True):
    """Features for the rows idx plus k augmented copies of each.

    Returns X (n * (k + include_original), d) in raw feature units and y.
    Pass the result through the same / FEATURE_MAX rescaling as the original.
    """
    cfg = replace(cfg, transforms=frozenset(cfg.uses(name)))
    rng = np.random.default_rng(seed)
    X_parts, y_parts = [], []
    if include_original:
        X_parts.append(np.array([featurize(name, raw[i]) for i in idx]))
        y_parts.append(y[idx])
    for _ in range(k):
        X_parts.append(np.array([featurize(name, augment_one(name, raw[i], rng, cfg))
                                 for i in idx]))
        y_parts.append(y[idx])
    return np.concatenate(X_parts).astype(float), np.concatenate(y_parts)


def augment_pool(name, raw, y, idx, cfg, k, seed=0):
    """(k + 1, n, d) array: view 0 is the original, views 1..k augmented copies.

    For training with fresh augmentation every epoch: pick one view per
    sample each epoch (see src/run_mlp_aug.py).
    """
    X, _ = augment_set(name, raw, y, idx, cfg, k, seed)
    return X.reshape(k + 1, len(idx), -1)
