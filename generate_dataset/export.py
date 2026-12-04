"""Build pen-based and optical datasets from the raw sessions of collect.py.

For every collected digit (practice digits dropped) this writes, in the same
formats as the UCI files in ../dataset_467:

  pendigits-orig.<split>   raw trajectories, UNIPEN (.COMMENT digit writer index)
  pendigits.<split>        16 pen features (8 resampled x,y in 0..100) + class
  optdigits-orig.<split>   32x32 bitmaps drawn from the trajectory + class
  optdigits.<split>        64 optical features (8x8 block counts, 0..16) + class
  preview.<split>.png      the bitmaps of the first digits, for a visual check

Row i is the same digit in all four files. Splits are by writer, like the
paper (30 writers for training, 14 different ones for writer-independent
testing):
    python3 export.py                       # everything -> *.all
    python3 export.py --test-writers 5 9    # those writers -> *.tes, rest -> *.tra
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import features as F

HERE = Path(__file__).resolve().parent


def load_sessions(raw_dir):
    samples = []
    for path in sorted(Path(raw_dir).glob("writer_*.json")):
        with open(path) as f:
            s = json.load(f)
        done = len(s["samples"])
        print(f"{path.name}: writer {s['writer']}, {done}/{len(s['prompts'])} written")
        for d in s["samples"]:
            if d["warmup"] or not any(d["strokes"]):
                continue
            samples.append({"label": d["label"], "writer": s["writer"], "index": d["index"],
                            "strokes": [[p[:2] for p in st] for st in d["strokes"] if st]})
    return samples


def preview(path, bitmaps, labels, n=100):
    k = min(n, len(bitmaps))
    cols = 20
    rows = -(-k // cols)
    sheet = np.ones((rows * 34, cols * 34), dtype=np.uint8) * 255
    for i in range(k):
        r, c = divmod(i, cols)
        sheet[r * 34 + 1:r * 34 + 33, c * 34 + 1:c * 34 + 33] = 255 - 255 * bitmaps[i]
    Image.fromarray(sheet).resize((cols * 34 * 2, rows * 34 * 2), Image.NEAREST).save(path)
    print(f"  preview of first {k} bitmaps (labels: {''.join(map(str, labels[:k]))})")


def export(samples, out_dir, split):
    if not samples:
        print(f"  {split}: no digits, skipped")
        return
    labels = [s["label"] for s in samples]
    pen = [F.pen_features(s["strokes"]) for s in samples]
    bitmaps, optical = zip(*(F.optical_features(s["strokes"]) for s in samples))
    F.write_unipen(out_dir / f"pendigits-orig.{split}", samples)
    F.write_pen_csv(out_dir / f"pendigits.{split}", pen, labels)
    F.write_optical_orig(out_dir / f"optdigits-orig.{split}", bitmaps, labels,
                         f"Digits collected with collect.py ({split})")
    F.write_optical_csv(out_dir / f"optdigits.{split}", optical, labels)
    preview(out_dir / f"preview.{split}.png", bitmaps, labels)
    counts = np.bincount(labels, minlength=10)
    writers = sorted({s["writer"] for s in samples})
    print(f"  {split}: {len(samples)} digits from {len(writers)} writers {writers}; "
          f"per class {counts.tolist()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=HERE / "data" / "raw")
    ap.add_argument("--out", type=Path, default=HERE / "data" / "processed")
    ap.add_argument("--test-writers", type=int, nargs="*", default=None,
                    help="writer IDs for the writer-independent test split")
    args = ap.parse_args(argv)

    samples = load_sessions(args.raw)
    if not samples:
        raise SystemExit(f"No collected digits in {args.raw}. Run collect.py first.")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.test_writers is None:
        export(samples, args.out, "all")
    else:
        test = set(args.test_writers)
        export([s for s in samples if s["writer"] not in test], args.out, "tra")
        export([s for s in samples if s["writer"] in test], args.out, "tes")
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
