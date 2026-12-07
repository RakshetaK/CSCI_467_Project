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
  - The OptDigits MLP has the smallest training set (1,934 digits) and the largest train–validation gap. It gained 2.1 points, its biggest improvement so far.
  - This weakens the report's idea that OptDigits is limited by its 8×8 features: much of the gap came from too little varied training data.
- **Softmax doesn't benefit.** It underfits (the baseline's best λ was 0), and augmentation is a form of regularization, so it has nothing to fix.
- **Wobble is the most useful transform.** It was chosen in all four cases. Local shape variation matters more than global slant or rotation, because both datasets already normalize much of the global variation.
- **Shuffling stroke order hurts** (−3 to −4 points on validation for both models). Writers are consistent about stroke order, so made-up orders look unlike real test data. Errors caused by stroke order need a different representation, not augmentation.
- **PenDigits gains are within noise.** The validation differences are a handful of digits out of 1,497, from one random seed. The test result (−0.4) is no evidence of a real effect in either direction.

## Limitations and next steps

- Every result uses one seed. Rerun the PenDigits MLP over several seeds before drawing conclusions.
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
| `src/run_mlp_aug.py` | MLP experiment (fresh augmented copy each epoch) plus the matching no-aug baseline |
