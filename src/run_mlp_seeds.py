"""Repeat the PenDigits MLP augmentation experiment over several seeds.

The seed changes weight initialization, the augmented copies, and which copy
each digit uses each epoch. The writer-based train/validation split is fixed.
For every seed: augmentation candidates are scored on validation, and the
--test configs are retrained on all of .tra and tested ("none" always is).

Needs torch. Run from the repo root, e.g.
    python3 -m src.run_mlp_seeds pendigits --seeds 5 --test wobble@1
    python3 -m src.run_mlp_seeds pendigits --seeds 5 --test rotate@1 --only-tested --tag rotate
Writes results/augment/mlp_{dataset}_seeds[_{tag}].json.
"""
import argparse
import json
from pathlib import Path

import numpy as np


from src import augment
from src import aug_experiment as E
from src.run_mlp_aug import EPOCHS, HYPER, K, select_model

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "augment"


def views(S, idx, cfg, seed):
    k = K if cfg.uses(S["name"]) else 0
    return augment.augment_pool(S["name"], S["raw"], S["y_full"], idx, cfg, k, seed) / S["scale"]


def run(name, seeds, tested, only_tested=False, tag="",
        model_name="original", dropout=0.1):
    mlp, train_kwargs = select_model(model_name, dropout)

    out_dir = OUT_DIR
    if model_name == "dropout":
        out_dir = OUT_DIR / f"dropout_3hidden_p{dropout:g}"
    tested = ["none"] + [t for t in tested if t != "none"]
    hp = HYPER[name]
    S = E.load_splits(name)
    y_tr = S["y_full"][S["train_idx"]]
    X_val = S["X_full"][S["val_idx"]] / S["scale"]
    y_val = S["y_full"][S["val_idx"]]
    full = np.arange(len(S["y_full"]))
    cands = {c.label(name): c for c in E.candidate_configs(name)}
    if only_tested:
        cands = {k: v for k, v in cands.items() if k in tested}
    assert set(tested) <= set(cands), f"unknown config in {tested}; choose from {list(cands)}"

    runs = []
    for seed in seeds:
        for label, cfg in cands.items():
            model = mlp.train(views(S, S["train_idx"], cfg, seed), y_tr, hp["lr"], hp["l2"],
                              EPOCHS, X_val, y_val, seed=seed, **train_kwargs)
            val_acc, val_loss = mlp.val_scores(model, X_val, y_val)
            row = {"seed": seed, "label": label, "val_acc": val_acc, "val_loss": val_loss,
                   "best_epoch": model.best_epoch}
            if label in tested:
                final = mlp.train(views(S, full, cfg, seed), S["y_full"], hp["lr"], hp["l2"],
                                  model.best_epoch, seed=seed, **train_kwargs)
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
        if label in tested:
            t = [r["test_acc"] for r in rs]
            s.update(test_acc_mean=float(np.mean(t)), test_acc_std=float(np.std(t, ddof=1)),
                     test_acc_per_seed=t)
        summary[label] = s
    base = np.array(summary["none"]["test_acc_per_seed"])
    summary["paired_test_diff_vs_none"] = {}
    for label in tested[1:]:
        diff = np.array(summary[label]["test_acc_per_seed"]) - base
        summary["paired_test_diff_vs_none"][label] = {
            "per_seed": diff.tolist(), "mean": float(diff.mean()),
            "std": float(diff.std(ddof=1)), "n_positive": int((diff > 0).sum())}
    for r in runs:   # keep the JSON small: drop the full confusion matrices per run
        r.pop("test_confusion_matrix", None)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    (out_dir / f"mlp_{model_name}_{name}_seeds{suffix}.json").write_text(
        json.dumps({"dataset": name, "seeds": list(seeds), "summary": summary, "runs": runs},
                   indent=2))

    print("\nvalidation accuracy, mean ± std over seeds:")
    for label in cands:
        s = summary[label]
        print(f"  {label:<36} {s['val_acc_mean']:.4f} ± {s['val_acc_std']:.4f}")
    print("test accuracy, mean ± std over seeds:")
    for label in tested:
        s = summary[label]
        print(f"  {label:<36} {s['test_acc_mean']:.4f} ± {s['test_acc_std']:.4f}")
    for label, d in summary["paired_test_diff_vs_none"].items():
        print(f"  paired difference {label} - none: {d['mean']:+.4f} ± {d['std']:.4f} "
              f"({d['n_positive']}/{len(d['per_seed'])} seeds positive)")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["optdigits", "pendigits"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--test", default="wobble@1", help="comma-separated configs to test")
    ap.add_argument("--only-tested", action="store_true",
                    help="skip the validation-only candidates")
    ap.add_argument("--tag", default="", help="suffix for the output file")
    ap.add_argument("--model", choices=["original", "dropout"],
                    default="original")
    ap.add_argument("--dropout", type=float, default=0.1)
    a = ap.parse_args()
    if not 0 <= a.dropout < 1:
        ap.error("--dropout must be at least 0 and less than 1")

    run(
        a.dataset,
        range(a.seeds),
        a.test.split(","),
        a.only_tested,
        a.tag,
        model_name=a.model,
        dropout=a.dropout,
    )
