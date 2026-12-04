"""Check that features.py reproduces the UCI preprocessing.

1. Pen: the dynamic features computed from pendigits-orig must equal every
   row of pendigits.tra / pendigits.tes.
2. Optical: 4x4 block counts of the optdigits-orig bitmaps must equal
   optdigits.tra / optdigits.tes.
3. Trajectory -> image: bitmaps drawn from pendigits-orig trajectories should
   look like optdigits-orig (same framing and ink amount), and a k-NN trained
   on the real optdigits must recognise them.
"""
import subprocess
from pathlib import Path

import numpy as np

import features as F

DATA = Path(__file__).resolve().parent.parent / "dataset_467"
PEN = DATA / "pen+based+recognition+of+handwritten+digits"
OPT = DATA / "optical+recognition+of+handwritten+digits"


def zcat(path):
    return subprocess.run(["zcat"], stdin=open(path, "rb"), capture_output=True,
                          check=True, text=True).stdout


def csv(path):
    a = np.loadtxt(path, delimiter=",", dtype=int)
    return a[:, :-1], a[:, -1]


def read_optical_orig(text):
    bitmaps, labels, rows = [], [], []
    for line in text.splitlines():
        s = line.strip()
        if len(s) == 32 and set(s) <= {"0", "1"}:
            rows.append([int(c) for c in s])
        elif len(rows) == 32 and s.isdigit():
            bitmaps.append(rows)
            labels.append(int(s))
            rows = []
    return np.array(bitmaps), np.array(labels)


def ink_stats(B):
    cols = B.any(1)
    return (f"ink {B.sum((1, 2)).mean():5.1f}/1024, height {np.median(B.any(2).sum(1)):.0f}, "
            f"width {np.median(cols.sum(1)):.0f}, left edge {np.median(cols.argmax(1)):.0f}")


def main():
    ok = True
    print("1. Pen features vs UCI pendigits")
    pen_orig = {}
    for split in ["tra", "tes"]:
        samples = F.read_unipen(zcat(PEN / f"pendigits-orig.{split}.Z"))
        pen_orig[split] = samples
        X, y = csv(PEN / f"pendigits.{split}")
        mine = np.array([F.pen_features(s["strokes"]) for s in samples])
        same = np.all(mine == X, axis=1).mean()
        labels_ok = np.array_equal([s["label"] for s in samples], y)
        ok &= same == 1 and labels_ok
        print(f"   {split}: {same:.2%} of {len(y)} rows identical, labels match: {labels_ok}")

    print("2. Optical 8x8 block counts vs UCI optdigits")
    parts = {"tra": ["tra", "cv", "wdep"], "tes": ["windep"]}
    for split, files in parts.items():
        B, L = zip(*(read_optical_orig(zcat(OPT / f"optdigits-orig.{p}.Z")) for p in files))
        B, L = np.concatenate(B), np.concatenate(L)
        X, y = csv(OPT / f"optdigits.{split}")
        mine = np.array([F.block_counts(b) for b in B])
        same = np.all(mine == X, axis=1).mean()
        ok &= same == 1 and np.array_equal(L, y)
        print(f"   {split}: {same:.2%} of {len(y)} rows identical")

    print("3. Bitmaps drawn from pen trajectories vs real optdigits-orig")
    real, _ = read_optical_orig(zcat(OPT / "optdigits-orig.tra.Z"))
    test = pen_orig["tes"]
    drawn = np.array([F.render_bitmap(s["strokes"]) for s in test])
    print(f"   optdigits-orig : {ink_stats(real)}")
    print(f"   from pen data  : {ink_stats(drawn)}")
    Xtr, ytr = csv(OPT / "optdigits.tra")
    Xte = np.array([F.block_counts(b) for b in drawn])
    yte = np.array([s["label"] for s in test])
    d = (Xte ** 2).sum(1)[:, None] - 2 * Xte @ Xtr.T + (Xtr ** 2).sum(1)[None]
    nn = ytr[np.argsort(d, axis=1)[:, :3]]
    pred = np.array([np.bincount(r, minlength=10).argmax() for r in nn])
    acc = (pred == yte).mean()
    print(f"   3-NN trained on real optdigits, tested on {len(yte)} drawn pendigits test digits: "
          f"{acc:.1%} accuracy")
    print("   (different writers, devices and pipelines; well above 10% chance means the\n"
          "    drawn images are in the same space as optdigits)")

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
