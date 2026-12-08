# Modification #1: Data Augmentation

Goal: make the models depend less on the exact pixel and coordinate positions, so they handle new writers better.

## Method

**Augment the raw digit, then rerun the original preprocessing.** We never perturb the features directly.

- **OptDigits:** the 32×32 bitmaps in `optdigits-orig.*.Z` → distort → re-normalize into the digit's original NIST frame → 4×4 block counts.
- **PenDigits:** the stroke trajectories in `pendigits-orig.*.Z` → distort → `generate_dataset/features.py` (resample to 8 points, scale to 0–100).
- **Check:** with every transform switched off, this pipeline reproduces 100% of the UCI rows for both datasets.

Both preprocessing pipelines already normalize position and size. NIST stretches every digit to the full 32-pixel height, and PenDigits scales x and y independently to 0–100. So shifting or scaling a digit has no effect, and we only use transforms that change its shape:

| Transform | What it does | Used on |
|---|---|---|
| `rotate` | rotation, std 8° | both |
| `shear` | slant, std 0.15 | both |
| `wobble` | smooth random local warp, std 4% of digit size | both |
| `thickness` | thicker or thinner pen (dilate/erode), 30% of digits | OptDigits |
| `order` | shuffle stroke order and reverse one stroke, 50% of multi-stroke digits | PenDigits |

`strength` multiplies all of the magnitudes above.

## Experimental protocol

1. Augment only the training split. Validation and test are never augmented.
2. Candidates: no augmentation, each transform alone, and all transforms together at strength 0.5 / 1 / 1.5. Pick the best by validation accuracy, breaking ties by validation loss.
3. Keep model hyperparameters at the baselines' values (softmax λ/η from `results/softmax/*.json`; MLP λ/η from the report), so any change comes from augmentation alone.
4. Retrain on the full `.tra` file and test once.

- **Softmax:** each training digit plus 4 augmented copies, fixed before training.
- **MLP:** 8 augmented copies of each training digit are made in advance. Each epoch, every digit is drawn at random from {original, copy 1–8}, so the model sees a fresh mix every epoch.
- **MLP baseline:** the "no augmentation" MLP is retrained by the same code and on the same writer-independent split, so the comparison is fair. Its numbers differ slightly from the report.

## Results (test set)

Single run (seed 0). The MLP rows are rechecked over 5 seeds [below](#mlp-over-5-seeds).

| Model | Dataset | No aug | Aug | Δ | Chosen |
|---|---|---|---|---|---|
| Softmax | OptDigits | 95.16% | 95.27% | +0.1 | wobble |
| Softmax | PenDigits | 90.97% | 90.88% | −0.1 | wobble |
| MLP | OptDigits | 95.55% | **97.61%** | **+2.1** | wobble |
| MLP | PenDigits | 97.46% | 97.03% | −0.4 | wobble |

Main changes in the confusions:

- **MLP OptDigits:** every digit improved, most of all 8 (89.1 → 95.4%), 3 (90.7 → 94.5%) and 7 (90.5 → 93.9%). Errors fell for 8→1 (8 → 3), 3→8 (5 → 1) and 8→9 (6 → 4).
- **MLP PenDigits:** 1 got worse (98.1 → 94.8%). The pairs from the baseline (0→8, 7→4) didn't change.
- **Softmax:** both datasets' confusion patterns are almost the same as the baseline's (PenDigits still has 1→5: 53 → 57 and 0→8: 38 → 39).

### MLP over 5 seeds

The single-seed numbers above can be lucky or unlucky, so we reran both MLPs with seeds 0–4. The seed changes the weight initialization, the augmented copies and which copy is drawn each epoch. The writer split is fixed. Results are in `results/augment/mlp_*_seeds*.json`.

**Test accuracy** (mean ± std over 5 seeds; Δ is the paired difference from no augmentation):

| Dataset | No aug | Aug | Δ | Seeds improved |
|---|---|---|---|---|
| OptDigits | 96.29 ± 0.50% | wobble: **97.79 ± 0.26%** | **+1.49 ± 0.32** | 5/5 |
| PenDigits | 97.06 ± 0.27% | wobble: 97.19 ± 0.25% | +0.14 ± 0.34 | 4/5 |
| PenDigits | 97.06 ± 0.27% | rotate: 97.27 ± 0.27% | +0.22 ± 0.28 | 4/5 |

**Validation accuracy** (mean ± std over 5 seeds):

| Transform | OptDigits | PenDigits |
|---|---|---|
| none | 97.48 ± 0.42% | 98.24 ± 0.42% |
| rotate | 98.35 ± 0.12% | **98.57 ± 0.18%** |
| shear | 98.01 ± 0.24% | 98.45 ± 0.15% |
| wobble | **98.90 ± 0.22%** | 98.38 ± 0.39% |
| thickness / order | 97.84 ± 0.21% (thickness) | 97.50 ± 0.17% (order) |
| all, strength 0.5 | 98.67 ± 0.21% | 97.82 ± 0.33% |
| all, strength 1 | 98.88 ± 0.16% | 97.74 ± 0.24% |
| all, strength 1.5 | 98.54 ± 0.12% | 97.64 ± 0.14% |

- **OptDigits: the gain is real, but smaller than one run suggested.** Wobble improved every seed, by +1.49 ± 0.32 points. The single-seed +2.1 was inflated because seed 0 had the weakest baseline (95.55%).
- **PenDigits: no clear gain.** The best transform on validation (rotate) adds +0.22 ± 0.28 points on test, smaller than the variation between seeds.
- **Seed spread:** augmentation also roughly halves how much results vary between seeds, so models trained with it are more stable.
- **Stroke order is the worst transform on every seed.**

## Figures

All figures are in `results/augment/`. Each `*.json` file there also holds the full validation grid, per-class accuracy, per-writer accuracy (PenDigits) and the change in the baseline's top confusions.

### Augmentation previews

Each row is one random training digit. The first column is the original and the next six are augmented copies. They check that the augmented digits still look like real handwriting of the same digit. For PenDigits, the points run from orange (first pen point) to green (last).

| OptDigits | PenDigits |
|---|---|
| ![OptDigits augmentation preview](results/augment/preview_optdigits.png) | ![PenDigits augmentation preview](results/augment/preview_pendigits.png) |

### Test confusion matrices (chosen augmented model)

Rows are true digits and columns are predictions. The bold diagonal counts correct predictions; darker off-diagonal cells are more frequent mistakes.

| | OptDigits | PenDigits |
|---|---|---|
| **Softmax** | ![Softmax OptDigits confusion matrix](results/augment/softmax_optdigits_confusion.png) | ![Softmax PenDigits confusion matrix](results/augment/softmax_pendigits_confusion.png) |
| **MLP** | ![MLP OptDigits confusion matrix](results/augment/mlp_optdigits_confusion.png) | ![MLP PenDigits confusion matrix](results/augment/mlp_pendigits_confusion.png) |

## Evaluation

- **Augmentation helps when the model has spare capacity and overfits.**
  - The OptDigits MLP has the smallest training set (1,934 digits) and the largest train–validation gap. It gained +1.49 ± 0.32 points over 5 seeds, better on every seed, making it the best OptDigits model so far.
  - This weakens the report's idea that OptDigits is limited by its 8×8 features: much of the gap came from too little varied training data.
- **Softmax doesn't benefit.** It underfits (the baseline's best λ was 0), and augmentation is a form of regularization, so it has nothing to fix.
- **Which transform works depends on the data.** For OptDigits, wobble (or all transforms together) is best: local shape changes matter most once NIST has removed position and size. For PenDigits, rotation is best on validation, though the gain is small.
- **Shuffling stroke order hurts:** −3.7 points on validation for softmax, −0.7 for the MLP (5-seed average). Writers are consistent about stroke order, so made-up orders look unlike real test data. Errors caused by stroke order need a different representation, not augmentation.
- **PenDigits gains are small at best.** Over 5 seeds, the best transform (rotate) beats no augmentation on test by +0.22 ± 0.28 points. That is within the variation between seeds. Most PenDigits errors (0→8, 7→4) aren't caused by the variation these transforms add.

## Limitations and next steps

- The softmax results come from one seed, but softmax training is deterministic apart from the augmented copies.
- The OptDigits figures and the single-seed table above are from seed 0, which happens to show a larger gain than the 5-seed average.
- The MLP's best epochs (962 and 973) are close to the 1,000 cap, so more epochs may help.
- λ wasn't retuned with augmentation on. Augmentation already regularizes, so a smaller λ may now be better.
- OptDigits validation shares writers with training, so its validation scores are optimistic.

## How to run

From the repo root:

```bash
python3 -m src.augment_preview    # preview figures, ~10 s
python3 -m src.run_softmax_aug    # softmax experiment, ~35 min
python3 -m src.run_mlp_aug        # MLP experiment, ~6 min, needs torch
```

| File | Purpose |
|---|---|
| `src/augment.py` | Loads raw bitmaps and strokes, distorts them, and rebuilds features with the original preprocessing |
| `src/augment_preview.py` | Saves original-vs-augmented preview figures |
| `src/aug_experiment.py` | Shared code: splits, candidate augmentations, validation selection, test metrics |
| `src/run_softmax_aug.py` | Softmax experiment (4 fixed augmented copies per digit) |
| `src/mlp.py` | 128→64 MLP, L2, full-batch Adam, best-epoch selection |
| `src/mlp_dropout.py` | 128→64→32 MLP, L2, full-batch Adam, dropout, best-epoch selection |
| `src/run_mlp_aug.py` | MLP experiment (fresh augmented copy each epoch) plus the matching no-aug baseline |
| `src/run_mlp_seeds.py` | Repeats the MLP experiment over several seeds (`python3 -m src.run_mlp_seeds optdigits --seeds 5 --test wobble@1`, ~10 min) |
