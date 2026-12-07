"""Repeat the PenDigits MLP augmentation experiment over several seeds.

The seed changes weight initialization, the augmented copies, and which copy
each digit uses each epoch. The writer-based train/validation split is fixed.
For every seed: all augmentation candidates are scored on validation, and
"none" and "wobble@1" are retrained on all of .tra and tested.

Needs torch. Run from the repo root:  python3 -m src.run_mlp_seeds [dataset] [n_seeds]
Writes results/augment/mlp_{dataset}_seeds.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

from src import augment, mlp
from src import aug_experiment as E
from src.run_mlp_aug import EPOCHS, HYPER, K

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "augment"
TESTED = ["none", "wobble@1"]


def views(S, idx, cfg, seed):
    k = K if cfg.uses(S["name"]) else 0
    return augment.augment_pool(S["name"], S["raw"], S["y_full"], idx, cfg, k, seed) / S["scale"]


def run(name="pendigits", seeds=range(5)):
    hp = HYPER[name]
    S = E.load_splits(name)
    y_tr = S["y_full"][S["train_idx"]]
    X_val = S["X_full"][S["val_idx"]] / S["scale"]
    y_val = S["y_full"][S["val_idx"]]
    full = np.arange(len(S["y_full"]))
    cands = {c.label(name): c for c in E.candidate_configs(name)}

    runs = []
    for seed in seeds:
        for label, cfg in cands.items():
            model = mlp.train(views(S, S["train_idx"], cfg, seed), y_tr, hp["lr"], hp["l2"],
                              EPOCHS, X_val, y_val, seed=seed)
            val_acc, val_loss = mlp.val_scores(model, X_val, y_val)
            row = {"seed": seed, "label": label, "val_acc": val_acc, "val_loss": val_loss,
                   "best_epoch": model.best_epoch}
            if label in TESTED:
                final = mlp.train(views(S, full, cfg, seed), S["y_full"], hp["lr"], hp["l2"],
                                  model.best_epoch, seed=seed)
                y_pred = mlp.predict(final, S["X_te"] / S["scale"])
                row.update(E.test_report(S, y_pred))
            runs.append(row)
            print(f"seed {seed}  {label:<36} val {val_acc:.4f}"
                  + (f"  test {row['test_acc']:.4f}" if "test_acc" in row else ""), flush=True)
        chosen = max((r for r in runs if r["seed"] == seed),
                     key=lambda r: (r["val_acc"], -r["val_loss"]))
        print(f"seed {seed}  chosen on validation: {chosen['label']}", flush=True)

    summary = {}
    for label in cands:
        rs = [r for r in runs if r["label"] == label]
        s = {"val_acc_mean": float(np.mean([r["val_acc"] for r in rs])),
             "val_acc_std": float(np.std([r["val_acc"] for r in rs], ddof=1))}
        if label in TESTED:
            t = [r["test_acc"] for r in rs]
            s.update(test_acc_mean=float(np.mean(t)), test_acc_std=float(np.std(t, ddof=1)),
                     test_acc_per_seed=t)
        summary[label] = s
    diff = (np.array(summary[TESTED[1]]["test_acc_per_seed"])
            - np.array(summary[TESTED[0]]["test_acc_per_seed"]))
    summary["paired_test_diff"] = {"comparison": f"{TESTED[1]} - {TESTED[0]}",
                                   "per_seed": diff.tolist(), "mean": float(diff.mean()),
                                   "std": float(diff.std(ddof=1)),
                                   "n_positive": int((diff > 0).sum())}
    for r in runs:   # keep the JSON small: drop the full confusion matrices per run
        r.pop("test_confusion_matrix", None)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"mlp_{name}_seeds.json").write_text(
        json.dumps({"dataset": name, "seeds": list(seeds), "summary": summary, "runs": runs},
                   indent=2))

    print("\nvalidation accuracy, mean ± std over seeds:")
    for label in cands:
        s = summary[label]
        print(f"  {label:<36} {s['val_acc_mean']:.4f} ± {s['val_acc_std']:.4f}")
    print("test accuracy, mean ± std over seeds:")
    for label in TESTED:
        s = summary[label]
        print(f"  {label:<36} {s['test_acc_mean']:.4f} ± {s['test_acc_std']:.4f}")
    d = summary["paired_test_diff"]
    print(f"  paired difference {d['comparison']}: {d['mean']:+.4f} ± {d['std']:.4f} "
          f"({d['n_positive']}/{len(diff)} seeds positive)")
    return summary


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "pendigits"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    run(name, range(n))
