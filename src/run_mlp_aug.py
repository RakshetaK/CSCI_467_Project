"""MLP with data augmentation (Modification #1).

Augmentation is applied freshly every epoch: K augmented copies of each training
digit are made once, and each epoch every digit is drawn from {original, copy 1..K}.
λ and η are the values the report's grid search chose for the MLP.
The no-augmentation row is the MLP baseline, trained by the same code.

Needs torch. Run from the repo root:  python3 -m src.run_mlp_aug
Writes results/augment/mlp_{optdigits,pendigits}.json and a confusion matrix.
"""
import json
import time
from pathlib import Path

import numpy as np

from src import augment, mlp
from src import aug_experiment as E
from src.run_softmax import plot_confusion

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "augment"
K = 8          # augmented copies per training digit (views drawn per epoch)
EPOCHS = 1000
# Chosen by the report's grid search: λ ∈ {0, 1e-5, ..., 1e-1} × η ∈ {1e-4, 5e-4, 1e-3}.
HYPER = {"optdigits": {"l2": 1e-4, "lr": 1e-3},
         "pendigits": {"l2": 1e-5, "lr": 1e-3}}


def views(S, idx, cfg, seed):
    k = K if cfg.uses(S["name"]) else 0
    return augment.augment_pool(S["name"], S["raw"], S["y_full"], idx, cfg, k, seed) / S["scale"]


def run(name):
    hp = HYPER[name]
    S = E.load_splits(name)
    y_tr = S["y_full"][S["train_idx"]]
    X_val = S["X_full"][S["val_idx"]] / S["scale"]
    y_val = S["y_full"][S["val_idx"]]

    grid, models = [], {}
    for cfg in E.candidate_configs(name):
        start = time.perf_counter()
        model = mlp.train(views(S, S["train_idx"], cfg, E.SEED), y_tr, hp["lr"], hp["l2"],
                          EPOCHS, X_val, y_val, seed=E.SEED)
        val_acc, val_loss = mlp.val_scores(model, X_val, y_val)
        row = {**E.config_dict(cfg, name), "val_acc": val_acc, "val_loss": val_loss,
               "best_epoch": model.best_epoch, "seconds": time.perf_counter() - start}
        grid.append(row)
        models[row["label"]] = cfg
    best = E.pick_best(grid)
    none = grid[0]   # candidate_configs puts "no augmentation" first

    # Retrain on all of .tra for the chosen number of epochs, then test once.
    full = np.arange(len(S["y_full"]))
    final = {}
    for row in ([none, best] if best is not none else [none]):
        cfg = models[row["label"]]
        model = mlp.train(views(S, full, cfg, E.SEED), S["y_full"], hp["lr"], hp["l2"],
                          row["best_epoch"], seed=E.SEED)
        final[row["label"]] = (model, mlp.predict(model, S["X_te"] / S["scale"]))

    base_model, base_pred = final[none["label"]]
    baseline = E.test_report(S, base_pred)
    model, y_pred = final[best["label"]]
    report = E.test_report(S, y_pred, baseline)
    E.print_summary("mlp", name, grid, best, report)

    result = {"dataset": name, "model": "mlp", "copies_per_digit": K,
              "hyperparameters": {**hp, "max_epochs": EPOCHS, "optimizer": "Adam, full batch"},
              "n_params": model.n_params,
              "augmentation_grid": grid,
              "chosen": {k: best[k] for k in ("label", "transforms", "strength", "best_epoch")},
              "val_acc": best["val_acc"],
              "baseline": {"val_acc": none["val_acc"], "best_epoch": none["best_epoch"],
                           **baseline},
              **report}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"mlp_{name}.json").write_text(json.dumps(result, indent=2))
    pretty = {"optdigits": "OptDigits", "pendigits": "PenDigits"}[name]
    plot_confusion(np.array(report["test_confusion_matrix"]),
                   f"{pretty} MLP + augmentation: test confusion matrix",
                   OUT_DIR / f"mlp_{name}_confusion.png")
    return result


if __name__ == "__main__":
    for name in ["optdigits", "pendigits"]:
        run(name)
