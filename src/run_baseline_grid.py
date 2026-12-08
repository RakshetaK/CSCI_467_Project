"""Grid search the two-hidden-layer MLP and softmax regression.

Examples:
    python -m src.run_baseline_grid --model mlp --dataset pendigits
    python -m src.run_baseline_grid --model softmax --dataset optdigits
    python -m src.run_baseline_grid --model both --dataset both
"""
import argparse
import json
import time
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src import mlp
from src import aug_experiment as E
from src.softmax import SoftmaxRegression


LEARNING_RATES = {
    "mlp": (1e-4, 5e-4, 1e-3),
    "softmax": (0.1, 0.5, 1.0),
}
L2_VALUES = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)

MLP_EPOCHS = 1000
SOFTMAX_EPOCHS = 3000

OUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "baseline_grid"
)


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


def train_and_score(model_name, X_train, y_train,
                    X_val, y_val, lr, l2):
    if model_name == "mlp":
        model = mlp.train(
            X_train,
            y_train,
            lr=lr,
            l2=l2,
            epochs=MLP_EPOCHS,
            X_val=X_val,
            y_val=y_val,
            seed=E.SEED,
        )
        val_acc, val_loss = mlp.val_scores(
            model, X_val, y_val
        )
        epoch = model.best_epoch

    else:
        model = SoftmaxRegression(
            lr=lr,
            l2=l2,
            epochs=SOFTMAX_EPOCHS,
        )
        model.fit(
            X_train,
            y_train,
            X_val=X_val,
            y_val=y_val,
        )

        prediction = model.predict(X_val)
        val_acc = float(np.mean(prediction == y_val))

        # Unregularized validation cross-entropy, matching the MLP.
        # model.loss() includes L2, so do not use it here.
        probabilities = model.predict_proba(X_val)
        val_loss = float(
            -np.log(
                probabilities[np.arange(len(y_val)), y_val]
                + 1e-12
            ).mean()
        )
        epoch = model.n_epochs_run

    return val_acc, val_loss, epoch


def run(name, model_name):
    S = E.load_splits(name)

    X_train = S["X_full"][S["train_idx"]] / S["scale"]
    y_train = S["y_full"][S["train_idx"]]

    X_val = S["X_full"][S["val_idx"]] / S["scale"]
    y_val = S["y_full"][S["val_idx"]]

    combinations = list(
        product(LEARNING_RATES[model_name], L2_VALUES)
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUT_DIR / f"{model_name}_{name}_grid.json"
    rows = []

    for index, (lr, l2) in enumerate(combinations, start=1):
        print(
            f"\n{name} / {model_name} "
            f"[{index}/{len(combinations)}] "
            f"lr={lr:g}, l2={l2:g}",
            flush=True,
        )
        start = time.perf_counter()

        val_acc, val_loss, epoch = train_and_score(
            model_name,
            X_train,
            y_train,
            X_val,
            y_val,
            lr,
            l2,
        )

        rows.append({
            "lr": lr,
            "l2": l2,
            "val_acc": val_acc,
            "val_loss": val_loss,
            "evaluation_epoch": epoch,
            "seconds": time.perf_counter() - start,
        })

        best = max(
            rows,
            key=lambda row: (row["val_acc"], -row["val_loss"]),
        )

        result = {
            "dataset": name,
            "model": model_name,
            "seed": E.SEED if model_name == "mlp" else None,
            "augmentation": False,
            "max_epochs": (
                MLP_EPOCHS
                if model_name == "mlp"
                else SOFTMAX_EPOCHS
            ),
            "selection_rule": (
                "Highest validation accuracy; "
                "ties broken by lowest validation cross-entropy"
            ),
            "grid": {
                "lr": list(LEARNING_RATES[model_name]),
                "l2": list(L2_VALUES),
            },
            "results": rows,
            "chosen": best,
        }

        # Save progress after each completed configuration.
        output.write_text(json.dumps(result, indent=2))

        print(
            f"Validation accuracy: {val_acc:.2%} | "
            f"loss: {val_loss:.4f} | epoch: {epoch}",
            flush=True,
        )

    plot_grid(name, rows, model_name=model_name)

    best = result["chosen"]
    print(
        f"\nSelected {name} / {model_name}: "
        f"lr={best['lr']:g}, l2={best['l2']:g}, "
        f"validation accuracy={best['val_acc']:.2%}"
    )
    print(f"Saved results to {output}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=["mlp", "softmax", "both"],
        default="both",
    )
    parser.add_argument(
        "--dataset",
        choices=["optdigits", "pendigits", "both"],
        default="both",
    )
    args = parser.parse_args()

    models = (
        ["mlp", "softmax"]
        if args.model == "both"
        else [args.model]
    )
    datasets = (
        ["optdigits", "pendigits"]
        if args.dataset == "both"
        else [args.dataset]
    )

    for dataset in datasets:
        for model_name in models:
            run(dataset, model_name)