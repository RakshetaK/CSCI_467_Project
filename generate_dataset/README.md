# Collecting our own pen-based + optical digits (Wacom tablet)

This replicates how Alpaydin, Kaynak & Alimoğlu built their datasets
([*Cascading multiple classifiers and representations for optical and pen-based
handwritten digit recognition*](https://pure.rug.nl/ws/portalfiles/portal/2950171/paper-045-alpaydin.pdf), IWFHR 2000, §3.2).
Like the paper, we only need a tablet. The **dynamic** (pen) representation is
the trajectory itself. The **static** (optical) representation is "the image
generated as a result of the movement of the pen tip": we draw the trajectory
into a bitmap, then blur and downsample it.

## Steps

```bash
pip install -r ../requirements.txt                    # numpy, pillow (tkinter ships with Python)
python3 verify.py                                     # check the preprocessing against the UCI files
python3 pad.py                                        # practice pad: write, see features + prediction (saves nothing)
python3 collect.py --writer 1                         # one session per writer
python3 collect.py --writer 2
python3 export.py --test-writers 2                    # writer 2 -> *.tes, the rest -> *.tra
```

## 1. Collection (`collect.py`)

The protocol follows the `pendigits.names` description:

| Paper | Here |
|---|---|
| 250 digits per writer, random order | 25 of each digit, shuffled (seed saved in the session file) |
| screens of 5 boxes, digit shown above each | same |
| box = 500 × 500 tablet pixels | the box on screen is mapped to integers 0..500, y up (same as `pendigits-orig`) |
| "Clear" button per box | same; the number of clears is recorded |
| first 10 digits ignored, writer not told | 10 practice digits first, marked `warmup` and dropped by `export.py` |
| write only inside the boxes | a stroke belongs to the box it starts in; points that leave the box are clamped to its edge |

- **What is saved.** Each writer gets `data/raw/writer_NNN.json`. It holds every stroke as `[x, y, t_ms]`, recorded at the tablet's native event rate. The tablet's points are much denser than the "100 ms" in the UCI docs; the real `pendigits-orig` files are dense too.
- **Saving and resuming.** The file is saved after every screen. If you quit and run the same `--writer` again, it resumes where it stopped.
- **Next button.** It is enabled only once every box on the screen has ink. Enter also advances.
- **Tablet setup.**
  - A pen display (Cintiq) works like the paper's LCD tablet.
  - With a plain tablet (Intuos), map the tablet to the screen in the Wacom settings, in pen (absolute) mode rather than mouse mode.
- **Not recorded.** Tkinter does not get pen pressure, and the paper ignores pressure anyway.

## 2. Features (`features.py`, used by `export.py`)

**Pen-based.** 16 integers, the same as `pendigits.tra`:

1. Join all strokes in writing order.
2. Resample to 8 points evenly spaced along the arc length, using linear interpolation.
3. Truncate to integers.
4. Min–max scale each axis to 0..100.
5. Round.

- **Matches the UCI files exactly.** `verify.py` confirms this reproduces **every row** of the UCI `pendigits.tra` and `pendigits.tes` (10,992 rows) from `pendigits-orig`.
- **Differs from the written docs.** The docs say the aspect ratio is kept. In the released data, x and y are scaled separately: every row spans 0–100 on both axes.

**Optical.** 64 integers, the same as `optdigits.tra`:

1. Draw the trajectory as a thick line (5.3 px, round caps) into a 32×32 binary bitmap.
   - The bitmap uses the NIST normalization visible in `optdigits-orig`: the bounding box is stretched to 20 wide × 32 tall and centered horizontally.
   - The 5.3 px width gives the same mean ink count as `optdigits-orig` (≈312 vs 316 of 1024 pixels).
2. Count ink in each non-overlapping 4×4 block, giving an 8×8 grid of values 0..16.
   - `verify.py` confirms this block count reproduces every row of the UCI `optdigits` files from their 32×32 bitmaps.

**Sanity check.** `verify.py` draws the 3,498 `pendigits` test trajectories and classifies them with a 3-NN trained on the real `optdigits.tra`. It gets **79.2%** accuracy, even though the writers, devices and pipelines all differ. So the drawn images are in the same feature space as `optdigits`.

## 3. Output (`data/processed/`)

| File | Format (same as the UCI file of the same name) |
|---|---|
| `pendigits-orig.<split>` | UNIPEN trajectories; `.COMMENT <digit> <writer> <index>` |
| `pendigits.<split>` | 16 pen features + class |
| `optdigits-orig.<split>` | 32×32 bitmaps + class |
| `optdigits.<split>` | 64 optical features + class |
| `preview.<split>.png` | the first 100 bitmaps, for a visual check |

- **Same order in every file.** Row *i* is the same handwritten digit in all four files, so the optical files share the writer IDs stored in `pendigits-orig`.
- **Splits.** `<split>` is `all` by default. With `--test-writers`, it is `tra`/`tes`, split by writer as in the paper (30 writers for training, 14 different ones for testing).
- **Not compressed.** The orig files are plain text, not `.Z`.
