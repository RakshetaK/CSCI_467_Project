"""Grid search dropout, learning rate, and L2 regularization.

Run:
    python -m src.run_mlp_dropout_grid --dataset pendigits
    python -m src.run_mlp_dropout_grid --dataset optdigits
    python -m src.run_mlp_dropout_grid --dataset both
"""
import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src import mlp_dropout
from src import aug_experiment as E
from src.run_mlp_aug import EPOCHS


DROPOUT_RATES = (0.0, 0.1, 0.2, 0.3, 0.5)
LEARNING_RATES = (1e-4, 5e-4, 1e-3)
L2_VALUES = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)

OUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "dropout_grid"
)


def save_results(path, name, rows):
    best = max(
        rows,
        key=lambda row: (row["val_acc"], -row["val_loss"]),
    )

    result = {
        "dataset": name,
        "hidden_layers": [128, 64, 32],
        "seed": E.SEED,
        "augmentation": False,
        "max_epochs": EPOCHS,
        "optimizer": "Adam, full batch",
        "grid": {
            "dropout": list(DROPOUT_RATES),
            "lr": list(LEARNING_RATES),
            "l2": list(L2_VALUES),
        },
        "selection_rule": (
            "Highest validation accuracy; "
            "ties broken by lowest validation loss"
        ),
        "results": rows,
        "chosen": best,
    }

    path.write_text(json.dumps(result, indent=2))
    return result


def run(name):
    S = E.load_splits(name)

    X_train = S["X_full"][S["train_idx"]] / S["scale"]
    y_train = S["y_full"][S["train_idx"]]

    X_val = S["X_full"][S["val_idx"]] / S["scale"]
    y_val = S["y_full"][S["val_idx"]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUT_DIR / f"mlp_{name}_dropout_lr_l2_grid.json"

    combinations = list(
        product(DROPOUT_RATES, LEARNING_RATES, L2_VALUES)
    )
    rows = []

    for index, (dropout, lr, l2) in enumerate(combinations, start=1):
        print(
            f"\n{name} [{index}/{len(combinations)}] "
            f"dropout={dropout:.0%}, lr={lr:g}, l2={l2:g}",
            flush=True,
        )
        start = time.perf_counter()

        model = mlp_dropout.train(
            X_train,
            y_train,
            lr=lr,
            l2=l2,
            epochs=EPOCHS,
            X_val=X_val,
            y_val=y_val,
            seed=E.SEED,
            dropout=dropout,
        )

        val_acc, val_loss = mlp_dropout.val_scores(
            model, X_val, y_val
        )

        rows.append({
            "dropout": dropout,
            "lr": lr,
            "l2": l2,
            "val_acc": val_acc,
            "val_loss": val_loss,
            "best_epoch": model.best_epoch,
            "seconds": time.perf_counter() - start,
        })

        # Save progress after every completed configuration.
        result = save_results(output, name, rows)

        print(
            f"Validation accuracy: {val_acc:.2%} | "
            f"loss: {val_loss:.4f} | "
            f"best epoch: {model.best_epoch}",
            flush=True,
        )

    ranked = sorted(
        rows,
        key=lambda row: (row["val_acc"], -row["val_loss"]),
        reverse=True,
    )

    print(f"\n{name}: top 5 configurations")
    print(
        f"{'Dropout':>8} {'LR':>10} {'L2':>10} "
        f"{'Val acc':>10} {'Val loss':>10} {'Epoch':>8}"
    )

    for row in ranked[:5]:
        print(
            f"{row['dropout']:>8.0%} "
            f"{row['lr']:>10g} "
            f"{row['l2']:>10g} "
            f"{row['val_acc']:>10.2%} "
            f"{row['val_loss']:>10.4f} "
            f"{row['best_epoch']:>8}"
        )

    best = result["chosen"]
    print(
        f"\nSelected: dropout={best['dropout']:.0%}, "
        f"lr={best['lr']:g}, l2={best['l2']:g}, "
        f"epochs={best['best_epoch']}"
    )
    print(f"Saved results to {output}")
    plot_grid(name, rows)
    return result

def plot_grid(name, rows, model_name="mlp"):
    learning_rates = sorted({row["lr"] for row in rows})
    l2_values = sorted({row["l2"] for row in rows})
    has_dropout = "dropout" in rows[0]

    if has_dropout:
        dropout_rates = sorted({row["dropout"] for row in rows})

        combinations = [
            (dropout, l2)
            for dropout in dropout_rates
            for l2 in l2_values
        ]

        row_labels = [
            f"{dropout:.0%} | {l2:g}"
            for dropout, l2 in combinations
        ]
        ylabel = "Dropout | Regularization (λ)"
        title = "Dropout MLP Hyperparameter Search"
        filename = f"mlp_{name}_dropout_lr_l2_heatmap.png"

    else:
        combinations = l2_values
        row_labels = [f"{l2:g}" for l2 in l2_values]
        ylabel = "Regularization (λ)"

        title = (
            "MLP Hyperparameter Search"
            if model_name == "mlp"
            else "Softmax Hyperparameter Search"
        )
        filename = f"{model_name}_{name}_heatmap.png"

    matrix = np.full(
        (len(combinations), len(learning_rates)),
        np.nan,
    )

    for row in rows:
        row_key = (
            (row["dropout"], row["l2"])
            if has_dropout
            else row["l2"]
        )

        i = combinations.index(row_key)
        j = learning_rates.index(row["lr"])
        matrix[i, j] = row["val_acc"] * 100

    height = max(5, len(combinations) * 0.38 + 1.5)
    fig, ax = plt.subplots(figsize=(8, height))

    sns.heatmap(
        matrix,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        linewidths=0,
        xticklabels=[f"{lr:g}" for lr in learning_rates],
        yticklabels=row_labels,
        cbar_kws={
            "label": "Development Accuracy (%)",
            "ticks": [0, 20, 40, 60, 80, 100],
        },
    )

    # Use dark text on light cells and white text on dark cells.
    for text in ax.texts:
        value = float(text.get_text())
        text.set_color("white" if value >= 60 else "#333333")

    ax.set_title(
        f"{title} – Development Accuracy\n"
        f"{name}",
        fontsize=12,
        pad=8,
    )
    ax.set_xlabel("Learning Rate")
    ax.set_ylabel(ylabel)

    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUT_DIR / filename
    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    print(f"Saved heatmap to {output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["optdigits", "pendigits", "both"],
        default="both",
    )
    args = parser.parse_args()

    datasets = (
        ["optdigits", "pendigits"]
        if args.dataset == "both"
        else [args.dataset]
    )

    for dataset in datasets:
        run(dataset)