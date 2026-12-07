"""Softmax regression with data augmentation (Modification #1).

Offline augmentation: each training digit plus K augmented copies, made once.
λ and η stay at the baseline's chosen values (results/softmax/*.json).

Run from the repo root:  python3 -m src.run_softmax_aug
Writes results/augment/softmax_{optdigits,pendigits}.json and a confusion matrix.
"""
import json
import time
from pathlib import Path

import numpy as np

from src import augment
from src import aug_experiment as E
from src.run_softmax import EPOCHS, plot_confusion
from src.softmax import SoftmaxRegression

ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = ROOT / "results" / "softmax"
OUT_DIR = ROOT / "results" / "augment"
K = 4   # augmented copies per training digit


def fit(S, idx, cfg, hp, seed):
    X, y = augment.augment_set(S["name"], S["raw"], S["y_full"], idx, cfg,
                               k=K if cfg.uses(S["name"]) else 0, seed=seed)
    return SoftmaxRegression(lr=hp["lr"], l2=hp["l2"], epochs=EPOCHS).fit(X / S["scale"], y)


def run(name):
    baseline = json.loads((BASELINE_DIR / f"{name}.json").read_text())
    hp = baseline["chosen"]
    S = E.load_splits(name)
    X_val = S["X_full"][S["val_idx"]] / S["scale"]
    y_val = S["y_full"][S["val_idx"]]

    grid = []
    for cfg in E.candidate_configs(name):
        start = time.perf_counter()
        model = fit(S, S["train_idx"], cfg, hp, E.SEED)
        grid.append({**E.config_dict(cfg, name), "cfg": cfg,
                     "val_acc": float((model.predict(X_val) == y_val).mean()),
                     "val_loss": float(model.loss(X_val, y_val)),
                     "seconds": time.perf_counter() - start})
    best = E.pick_best(grid)

    model = fit(S, np.arange(len(S["y_full"])), best["cfg"], hp, E.SEED)
    y_pred = model.predict(S["X_te"] / S["scale"])
    report = E.test_report(S, y_pred, baseline)
    E.print_summary("softmax", name, grid, best, report)

    for r in grid:
        r.pop("cfg")
    result = {"dataset": name, "model": "softmax", "copies_per_digit": K,
              "hyperparameters": {"l2": hp["l2"], "lr": hp["lr"], "max_epochs": EPOCHS},
              "augmentation_grid": grid,
              "chosen": {k: best[k] for k in ("label", "transforms", "strength")},
              "val_acc": best["val_acc"], **report}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"softmax_{name}.json").write_text(json.dumps(result, indent=2))
    pretty = {"optdigits": "OptDigits", "pendigits": "PenDigits"}[name]
    plot_confusion(np.array(report["test_confusion_matrix"]),
                   f"{pretty} softmax + augmentation: test confusion matrix",
                   OUT_DIR / f"softmax_{name}_confusion.png")
    return result


if __name__ == "__main__":
    for name in ["optdigits", "pendigits"]:
        run(name)
