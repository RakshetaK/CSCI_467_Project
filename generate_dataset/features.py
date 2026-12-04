"""Turn one pen trajectory into both representations used by Alpaydin et al.

A sample is a list of strokes; a stroke is a list of (x, y) points in tablet
units, 0..500 inside the writing box, with y pointing UP (origin bottom-left),
the same convention as the UCI pendigits-orig files.

Dynamic (pen-based, "pendigits"):
    all strokes joined in writing order -> T=8 points spaced evenly along the
    arc length (linear interpolation) -> truncated to integers -> each axis
    min-max scaled to 0..100 -> rounded. 16 integers.
    verify.py checks this reproduces every row of the UCI pendigits files.

Static (optical, "optdigits"):
    the trajectory is drawn as a thick line into a 32x32 binary bitmap using
    the NIST normalization seen in optdigits-orig (bounding box stretched to
    20 wide x 32 tall, centered horizontally), then "low-pass filtered and
    undersampled" by counting ink in non-overlapping 4x4 blocks -> 8x8
    integers in 0..16. 64 integers.
"""
import numpy as np
from PIL import Image, ImageDraw

TABLET_RES = 500   # box resolution in tablet units, as in the paper
T_POINTS = 8       # resampled points; the paper found T=8 the best trade-off

BITMAP = 32        # optdigits-orig bitmap size
BOX_W, BOX_H = 20, 32   # NIST size-normalization box inside the 32x32 bitmap
BLOCK = 4          # 32/4 = 8x8 feature grid, each value 0..16
# Pen width in bitmap pixels. Chosen so that rendered pendigits trajectories
# have the same mean ink count as optdigits-orig (~316 of 1024 pixels).
STROKE_WIDTH = 5.3
SUPERSAMPLE = 8


def _points(strokes):
    return np.array([p[:2] for s in strokes for p in s], dtype=float)


def resample(points, T=T_POINTS):
    """T points regularly spaced in arc length, endpoints included."""
    seg = np.hypot(*np.diff(points, axis=0).T)
    dist = np.r_[0.0, np.cumsum(seg)]
    t = np.linspace(0.0, dist[-1], T)
    return np.c_[np.interp(t, dist, points[:, 0]), np.interp(t, dist, points[:, 1])]


def pen_features(strokes, T=T_POINTS):
    """16 integers (x1, y1, ..., x8, y8) in 0..100, exactly as in pendigits."""
    q = np.trunc(resample(_points(strokes), T))
    lo = q.min(0)
    rng = q.max(0) - lo
    rng[rng == 0] = 1   # a perfectly straight vertical/horizontal stroke
    return np.round((q - lo) / rng * 100).astype(int).ravel()


def render_bitmap(strokes, width=STROKE_WIDTH, ss=SUPERSAMPLE):
    """32x32 0/1 array (row 0 = top), drawn from the trajectory."""
    pts = _points(strokes)
    lo = pts.min(0)
    rng = pts.max(0) - lo
    rng[rng == 0] = 1
    # Place the pen centre-line so the *ink* (centre-line +/- width/2) fills
    # the 20x32 box centred in the bitmap.
    x0, xs = (BITMAP - BOX_W) / 2 + width / 2, BOX_W - width
    y0, ys = (BITMAP - BOX_H) / 2 + width / 2, BOX_H - width
    img = Image.new("L", (BITMAP * ss, BITMAP * ss), 0)
    draw = ImageDraw.Draw(img)
    r = width * ss / 2
    for stroke in strokes:
        u = (np.array([p[:2] for p in stroke], dtype=float) - lo) / rng
        xy = list(zip((x0 + u[:, 0] * xs) * ss,
                      (y0 + (1 - u[:, 1]) * ys) * ss))   # y up -> row down
        if len(xy) > 1:
            draw.line(xy, fill=255, width=max(1, round(width * ss)))
        for x, y in xy:   # round caps and joints
            draw.ellipse([x - r, y - r, x + r, y + r], fill=255)
    cover = np.asarray(img, dtype=float).reshape(BITMAP, ss, BITMAP, ss).mean((1, 3))
    return (cover >= 127.5).astype(int)


def block_counts(bitmap):
    """32x32 bitmap -> 64 integers in 0..16 (ink per 4x4 block, row-major)."""
    n = BITMAP // BLOCK
    return bitmap.reshape(n, BLOCK, n, BLOCK).sum((1, 3)).ravel()


def optical_features(strokes):
    bitmap = render_bitmap(strokes)
    return bitmap, block_counts(bitmap)


# ---------------------------------------------------------------- file formats
# Rows of every output file are in the same order, so row i of the pen file
# and row i of the optical file are the same handwritten digit.

def write_unipen(path, samples):
    """pendigits-orig style. samples: dicts with label, writer, index, strokes."""
    with open(path, "w") as f:
        f.write('.LEXICON "0" "1" "2" "3" "4" "5" "6" "7" "8" "9"\n')
        f.write(".HIERARCHY      DIGIT\n")
        for i, s in enumerate(samples):
            f.write(f'\n.SEGMENT DIGIT    {i} ? "{s["label"]}"\n')
            f.write(f'.COMMENT {s["label"]} {s["writer"]}  {s["index"]}\n')
            for stroke in s["strokes"]:
                f.write(".PEN_DOWN\n")
                for p in stroke:
                    f.write(f" {int(p[0]):3d}  {int(p[1]):3d}\n")
                f.write(".PEN_UP\n")


def read_unipen(text):
    """Parse pendigits-orig style text -> list of dicts (label, writer, index, strokes)."""
    samples, cur = [], None
    for line in text.splitlines():
        if line.startswith(".SEGMENT"):
            cur = {"label": int(line.split('"')[1]), "strokes": []}
            samples.append(cur)
        elif line.startswith(".COMMENT") and cur is not None:
            _, _, writer, index = line.split()
            cur["writer"], cur["index"] = int(writer), int(index)
        elif line.startswith(".PEN_DOWN"):
            cur["strokes"].append([])
        elif line.strip() and not line.startswith(".") and cur and cur["strokes"]:
            cur["strokes"][-1].append(tuple(int(v) for v in line.split()))
    return samples


def write_pen_csv(path, rows, labels):
    with open(path, "w") as f:
        for r, y in zip(rows, labels):
            f.write(",".join(f"{v:3d}" for v in r) + f",{y:2d}\n")


def write_optical_orig(path, bitmaps, labels, title):
    with open(path, "w") as f:
        f.write(f"{title}\n\nentwidth = 32\nentheight = 32\ndepth = 1\n"
                f"ndigit = {len(labels)}\n")
        for b, y in zip(bitmaps, labels):
            f.writelines("".join(map(str, row)) + "\n" for row in b)
            f.write(f" {y}\n")


def write_optical_csv(path, rows, labels):
    with open(path, "w") as f:
        for r, y in zip(rows, labels):
            f.write(",".join(str(v) for v in r) + f",{y}\n")
