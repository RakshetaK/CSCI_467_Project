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

## Models

- **Softmax regression:** linear multiclass classifier trained using full-batch gradient descent.
- **Original MLP:** two hidden layers, `d → 128 → 64 → 10`.
- **Dropout MLP:** three hidden layers, `d → 128 → 64 → 32 → 10`, with dropout after each hidden layer.

Both MLPs use ReLU activations, full-batch Adam, and L2 regularization on weights only. When validation data is supplied, the weights from the epoch with the lowest validation cross-entropy are restored.

Dropout probability `p` controls the fraction of hidden activations dropped during training. Dropout is disabled during evaluation. Setting `p=0` disables dropout but retains the three-hidden-layer architecture.

## How to run

Run all commands from the repository root, which contains the `src/` folder.

Install dependencies if needed:

```bash
pip install numpy torch matplotlib seaborn
```

### Augmentation previews

Generate examples showing original and augmented digits:

```bash
python -m src.augment_preview
```

### Softmax augmentation experiment

Compare augmentation configurations for softmax regression:

```bash
python -m src.run_softmax_aug
```

### MLP augmentation experiments

Run the original MLP on one dataset:

```bash
python -m src.run_mlp_aug --dataset optdigits --model original
```

Run the three-hidden-layer MLP with dropout:

```bash
python -m src.run_mlp_aug --dataset pendigits --model dropout --dropout 0.1
```

Use `--dataset both` to run both datasets.

These experiments compare augmentation candidates using validation data, then retrain and evaluate the selected configuration and no-augmentation baseline.

Learning rate and L2 regularization default to the dataset-specific values in `HYPER` in `src/run_mlp_aug.py`.

Results for different model variants should use separate output paths or filenames. Different dropout rates are stored in separate output directories.

### Repeat experiments over multiple seeds

Original MLP with OptDigits wobble augmentation:

```bash
python -m src.run_mlp_seeds optdigits --model original --seeds 5 --test wobble@1 --only-tested --tag wobble
```

Dropout MLP with PenDigits rotation augmentation:

```bash
python -m src.run_mlp_seeds pendigits --model dropout --dropout 0.1 --seeds 5 --test rotate@1 --only-tested --tag rotate
```

- `--seeds 5` uses seeds 0–4.
- `--test` selects augmentation configurations for official test evaluation.
- The no-augmentation configuration is always included.
- `--only-tested` limits training to the requested configurations and the no-augmentation baseline.
- Without `--only-tested`, all augmentation candidates are evaluated on validation data.
- `--tag` adds a suffix to the output filename.

The writer split remains fixed across seeds. The seed changes initialization, augmented copies, and the views selected during training.

This script imports `HYPER`, `EPOCHS`, and `K` from `src/run_mlp_aug.py`. Command-line overrides used in a separate augmentation run do not carry over to the seeds experiment.

### Hyperparameter search: original MLP and softmax

Search three learning rates and the configured L2 regularization strengths:

```bash
python -m src.run_baseline_grid --model mlp --dataset optdigits
python -m src.run_baseline_grid --model softmax --dataset pendigits
```

Run both models on both datasets:

```bash
python -m src.run_baseline_grid --model both --dataset both
```

Search values are defined in `LEARNING_RATES` and `L2_VALUES`.

Outputs are saved in `results/baseline_grid/`, including JSON results and a development-accuracy heatmap for each model and dataset.

The original MLP restores its best validation checkpoint. The supplied softmax implementation evaluates its final weights after convergence or the epoch limit.

### Hyperparameter search: dropout MLP

Search dropout probability, learning rate, and L2 regularization:

```bash
python -m src.run_mlp_dropout_grid --dataset optdigits
python -m src.run_mlp_dropout_grid --dataset pendigits
```

Run both datasets:

```bash
python -m src.run_mlp_dropout_grid --dataset both
```

Search values are defined in `DROPOUT_RATES`, `LEARNING_RATES`, and `L2_VALUES`.

With five dropout rates, three learning rates, and five L2 strengths, the search trains 75 configurations per dataset. Adding a sixth L2 strength increases this to 90.

Outputs are saved in `results/dropout_grid/`. The combined heatmap uses learning rate as columns and dropout–L2 combinations as rows.

Both grid-search scripts:
- Use the normal training and validation splits without augmentation.
- Rank configurations by validation accuracy, breaking ties by validation cross-entropy.
- Save results after each completed configuration.
- Leave official test data unused for model selection.
- Use a single fixed MLP seed.

### Train one configuration and evaluate custom data

Train the original MLP without augmentation:

```bash
python -m src.run_single_mlp --dataset pendigits --model original --augmentation none --lr 0.001 --l2 0.00001 --extra-test custom_pendigits_test.csv --output results/single_pendigits_original
```

Train the dropout MLP with rotation augmentation:

```bash
python -m src.run_single_mlp --dataset pendigits --model dropout --dropout 0.1 --augmentation rotate@1 --lr 0.001 --l2 0.00001 --extra-test custom_pendigits_test.csv --output results/single_pendigits_dropout
```

The script:
1. Trains on the normal training split and selects the epoch with lowest development loss.
2. Retrains the frozen configuration on all official training data.
3. Evaluates the same final model on the official test set and custom test set.

Neither test set is used for training or model selection.

Additional options:
- `--epochs`: maximum development training epochs; default 1000.
- `--seed`: random seed; default `E.SEED`.
- `--extra-normalized`: custom features are already normalized.
- `--delimiter whitespace`: custom file uses spaces or tabs instead of commas.
- `--visualize-errors`: save misclassified examples.

The output directory must not already exist.

#### Custom test file format

The custom file must have no header and contain one example per row, with the digit label in the final column:

- **OptDigits:** 64 features followed by a label from 0–9.
- **PenDigits:** 16 features followed by a label from 0–9.

By default, the script applies the official dataset's feature normalization. Use `--extra-normalized` if it has already been applied.

When comparing OptDigits-trained and PenDigits-trained systems, use paired representations of the same handwritten examples.

#### Single-run outputs

| Output | Contents |
|---|---|
| `results.json` | Configuration, validation metrics, and results for both test sets |
| `loss_vs_epoch.png` | Training and development cross-entropy against epoch |
| `official_confusion.png` | Official test confusion matrix |
| `additional_confusion.png` | Custom test confusion matrix |

The loss plot comes from the development training run. Training loss may include the effects of dropout and augmentation; development loss is evaluated with dropout disabled and without augmentation. The plotted losses exclude the explicit L2 penalty.

### Visualize misclassified examples

Append `--visualize-errors` to a single-model command:

```bash
python -m src.run_single_mlp --dataset pendigits --model dropout --dropout 0.1 --augmentation rotate@1 --lr 0.001 --l2 0.00001 --extra-test custom_pendigits_test.csv --output results/pendigits_errors --visualize-errors
```

This saves paginated images and an `errors.csv` file in:

```text
official_test_misclassified/
custom_test_misclassified/
```

Each image shows the true and predicted digit. Custom examples also show the writer.

Writer identification assumes 1,250 custom examples arranged in consecutive blocks:

| Example rows | Writer |
|---|---|
| 1–250 | 1 |
| 251–500 | 2 |
| 501–750 | 3 |
| 751–1000 | 4 |
| 1001–1250 | 5 |

Keep custom examples in this order when using error visualization. Error visualization is disabled by default; loss graphs and confusion matrices are still generated.

### Per-digit accuracy

Read a single-model results file and print per-digit accuracy for both test sets:

```bash
python -m src.per_digit_accuracy results/single_pendigits_dropout/results.json
```

Print only custom test results:

```bash
python -m src.per_digit_accuracy results/single_pendigits_dropout/results.json --split additional_test
```

Use `--split official_test` for the official test set.

Per-digit accuracy is the proportion of actual examples of a digit classified correctly, also called class recall. Digits with no examples are reported as `N/A`.

## File guide

| File | Purpose |
|---|---|
| `src/augment.py` | Loads raw bitmaps and strokes, applies transforms, and rebuilds features using the original preprocessing |
| `src/augment_preview.py` | Saves original-versus-augmented preview figures |
| `src/aug_experiment.py` | Shared splits, augmentation candidates, selection rules, and test reporting |
| `src/softmax.py` | Multiclass softmax regression with full-batch gradient descent and L2 regularization |
| `src/run_softmax.py` | Baseline softmax experiment and shared confusion-matrix plotting function |
| `src/run_softmax_aug.py` | Softmax augmentation experiment using four fixed augmented copies per digit |
| `src/mlp.py` | Original MLP: two hidden layers, 128 → 64 |
| `src/mlp_dropout.py` | MLP with three hidden layers, 128 → 64 → 32, and configurable dropout |
| `src/run_mlp_aug.py` | Compares MLP augmentation configurations using precomputed views sampled each epoch |
| `src/run_mlp_seeds.py` | Repeats MLP augmentation experiments over multiple seeds |
| `src/run_baseline_grid.py` | Learning-rate and L2 searches for the original MLP and softmax, with heatmaps |
| `src/run_mlp_dropout_grid.py` | Dropout, learning-rate, and L2 search for the deeper MLP, with a combined heatmap |
| `src/run_single_mlp.py` | Trains one configuration; evaluates official and custom test sets; saves loss plots, confusion matrices, and optional error visualizations |
| `src/per_digit_accuracy.py` | Reads single-run JSON results and prints per-digit accuracy |
| `generate_dataset/features.py` | Converts raw custom pen trajectories into the PenDigits feature representation |
