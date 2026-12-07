"""Shared pieces of the data-augmentation experiments (softmax and MLP).

Protocol, same as the baselines:
1. Augment only the training rows. Validation and test are never augmented.
2. Pick the augmentation (which transforms, how strong) by validation accuracy,
   ties broken by validation loss. Model hyperparameters stay at the values
   the baselines chose, so any change is due to augmentation.
3. Retrain on the whole .tra file (augmented the same way) and test once.
"""
import numpy as np

from src import augment, data, metrics

SEED = 0
STRENGTHS = [0.5, 1.0, 1.5]


def load_splits(name, seed=SEED):
    X_full, y_full, w_full = data.load(name, "tra")
    X_te, y_te, w_te = data.load(name, "tes")
    train_idx, val_idx = data.train_val_split(name, seed=seed)
    return {"name": name, "scale": data.FEATURE_MAX[name],
            "raw": augment.load_raw(name, "tra"),
            "X_full": X_full, "y_full": y_full, "w_full": w_full,
            "X_te": X_te, "y_te": y_te, "w_te": w_te,
            "train_idx": train_idx, "val_idx": val_idx}


def candidate_configs(name):
    """No augmentation, each transform alone, then all of them at several strengths."""
    names = sorted(augment.VALID[name])
    cands = [augment.config(transforms=())]
    cands += [augment.config(transforms=[t]) for t in names]
    cands += [augment.config(transforms=names, strength=s) for s in STRENGTHS]
    return cands


def config_dict(cfg, name):
    return {"label": cfg.label(name), "transforms": sorted(cfg.uses(name)),
            "strength": cfg.strength}


def pick_best(grid):
    return max(grid, key=lambda r: (r["val_acc"], -r["val_loss"]))


def test_report(S, y_pred, baseline=None):
    """Test metrics, plus how the baseline's worst digit pairs changed."""
    y_te, w_te = S["y_te"], S["w_te"]
    cm = metrics.confusion_matrix(y_te, y_pred)
    out = {"test_acc": metrics.accuracy(y_te, y_pred),
           "test_per_class_acc": metrics.per_class_accuracy(y_te, y_pred).tolist(),
           "test_confusion_matrix": cm.tolist(),
           "top_confusions": metrics.top_confusions(cm, k=6)}
    if w_te is not None:
        out["test_per_writer_acc"] = metrics.per_writer_accuracy(y_te, y_pred, w_te)
    if baseline is not None:
        base_cm = np.array(baseline["test_confusion_matrix"])
        out["baseline_test_acc"] = baseline["test_acc"]
        out["baseline_top_confusions_now"] = [
            {"true": i, "pred": j, "baseline": c, "augmented": int(cm[i, j])}
            for i, j, c in metrics.top_confusions(base_cm, k=6)]
    return out


def print_summary(tag, name, grid, best, report):
    print(f"[{tag} {name}] validation:")
    for r in grid:
        mark = "  <- chosen" if r is best else ""
        print(f"    {r['label']:<36} val_acc={r['val_acc']:.4f}  val_loss={r['val_loss']:.4f}{mark}")
    base = report.get("baseline_test_acc")
    delta = f"  (baseline {base:.4f}, {report['test_acc'] - base:+.4f})" if base is not None else ""
    print(f"[{tag} {name}] test_acc={report['test_acc']:.4f}{delta}")
    for c in report.get("baseline_top_confusions_now", []):
        print(f"    {c['true']}->{c['pred']}: {c['baseline']} -> {c['augmented']}")
