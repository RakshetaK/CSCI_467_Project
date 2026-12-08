"""Train one MLP configuration and evaluate on official and custom test data.

Run from the project root (the folder containing src).

Original MLP — two hidden layers, no augmentation:
    python -m src.run_single_mlp --dataset pendigits --model original --augmentation none --lr 0.001 --l2 0.00001 --extra-test custom_pendigits_test.csv --output results/pendigits_original

Dropout MLP — three hidden layers, rotation augmentation:
    python -m src.run_single_mlp --dataset pendigits --model dropout --dropout 0.1 --augmentation rotate@1 --lr 0.001 --l2 0.00001 --extra-test custom_pendigits_test.csv --output results/pendigits_dropout

To also save misclassified examples, append:
    --visualize-errors

Options:
    --dataset           optdigits or pendigits (required).
    --model             original or dropout (default: original).
    --augmentation      Augmentation label, e.g. none or rotate@1
                        (default: none).
    --lr                Learning rate (required).
    --l2                L2 regularization strength (required).
    --dropout           Dropout probability for the dropout model
                        (default: 0.1).
    --epochs            Maximum development training epochs (default: 1000).
    --seed              Random seed (default: E.SEED).
    --extra-test        Additional test file path (required).
    --extra-normalized  Use if custom features are already normalized.
    --delimiter         Custom file delimiter (default: comma).
                        Use --delimiter whitespace for spaces or tabs.
    --output            New output directory; must not already exist.
    --visualize-errors  Save misclassified examples (disabled by default).

Custom test file:
    No header; the final column contains the digit label (0-9).
    OptDigits requires 64 feature columns; PenDigits requires 16.
    Features are normalized using the official dataset's scale unless
    --extra-normalized is supplied.

    Error visualization expects 1,250 custom examples in writer order:
    rows 1-250: writer 1, 251-500: writer 2, ..., 1001-1250: writer 5.

Training and evaluation:
    Select the epoch with lowest loss on the normal development split.
    Retrain on all official training data for that number of epochs.
    Evaluate on the official test set and the separate custom test set.
    Neither test set is used for training or model selection.

Outputs:
    results.json
    loss_vs_epoch.png
    official_confusion.png
    additional_confusion.png

    With --visualize-errors:
        official_test_misclassified/errors.csv and paginated images.
        custom_test_misclassified/errors.csv and paginated images.
"""

"""Train one MLP configuration and evaluate on two test sets."""
import argparse
import json
import csv
import math
from importlib import import_module
from pathlib import Path

import numpy as np

from src import aug_experiment as E
from src.run_mlp_aug import views
from src.run_softmax import plot_confusion
import matplotlib.pyplot as plt


def load_extra(path, delimiter, n_features, scale, normalized):
    """Read feature columns followed by one integer digit label."""
    data = np.loadtxt(
        path,
        delimiter=delimiter,
        dtype=np.float64,
        ndmin=2,
    )

    if data.shape[0] == 0:
        raise ValueError("The additional test file is empty.")

    if data.shape[1] != n_features + 1:
        raise ValueError(
            f"Expected {n_features} features plus one label column; "
            f"found {data.shape[1]} columns."
        )

    if not np.isfinite(data).all():
        raise ValueError("The additional test file contains missing or invalid values.")

    labels = data[:, -1]
    if not np.all((labels == np.floor(labels)) & (labels >= 0) & (labels <= 9)):
        raise ValueError("Labels must be integers from 0 to 9.")

    X = data[:, :-1].astype(np.float32)
    if not normalized:
        X = X / scale

    return X, labels.astype(np.int64)

def plot_loss(model, args):
    history = model.history

    train_epochs = np.arange(1, len(history["train_loss"]) + 1)
    val_epochs = np.arange(1, len(history["val_loss"]) + 1)

    with plt.style.context("default"):
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(
            train_epochs,
            history["train_loss"],
            label="Training Loss",
            color="tab:blue",
            linewidth=1.5,
        )

        ax.plot(
            val_epochs,
            history["val_loss"],
            label="Development Loss",
            color="tab:orange",
            linewidth=1.5,
        )

        ax.set_title(
            f"Loss vs Epoch (LR={args.lr:g}, Lambda={args.l2:g})"
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_xscale("linear")

        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

        fig.tight_layout()

        output = args.output / "loss_vs_epoch.png"
        fig.savefig(output, dpi=300, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved loss graph to {output}")


def evaluate(model_api, model, X, y):
    prediction = model_api.predict(model, X)
    accuracy, loss = model_api.val_scores(model, X, y)

    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion, (y, prediction), 1)

    return {
        "samples": len(y),
        "accuracy": accuracy,
        "cross_entropy": loss,
        "confusion_matrix": confusion.tolist(),
    }

def visualize_misclassified(
    model_api,
    model,
    X,
    y,
    dataset,
    output_dir,
    split,
    writer_ids=None,
):
    """Save all errors as paginated images and a CSV."""
    prediction = np.asarray(model_api.predict(model, X))
    y = np.asarray(y)

    if writer_ids is not None and len(writer_ids) != len(y):
        raise ValueError("Writer IDs must match the number of examples.")

    errors = np.flatnonzero(prediction != y)

    folder = output_dir / f"{split}_misclassified"
    folder.mkdir(parents=True, exist_ok=True)

    # Record every error, even when there are too many for one image.
    with (folder / "errors.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "example_number",
            "writer",
            "true_digit",
            "predicted_digit",
        ])

        for index in errors:
            writer.writerow([
                int(index + 1),
                int(writer_ids[index]) if writer_ids is not None else "",
                int(y[index]),
                int(prediction[index]),
            ])

    print(
        f"{split}: {len(errors)} misclassified out of {len(y)}",
        flush=True,
    )

    if writer_ids is not None:
        for writer_id in np.unique(writer_ids):
            mask = writer_ids == writer_id
            count = int(np.sum(mask))
            incorrect = int(np.sum(prediction[mask] != y[mask]))
            print(
                f"  Writer {writer_id}: "
                f"{incorrect}/{count} misclassified "
                f"({1 - incorrect / count:.2%} accuracy)"
            )

    if len(errors) == 0:
        return

    per_page = 25
    columns = 5
    pages = math.ceil(len(errors) / per_page)

    for page in range(pages):
        indices = errors[page * per_page:(page + 1) * per_page]
        rows = math.ceil(len(indices) / columns)

        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(15, rows * 3),
            squeeze=False,
        )

        for ax in axes.flat:
            ax.axis("off")

        for ax, index in zip(axes.flat, indices):
            features = np.asarray(X[index])

            if dataset == "optdigits":
                # Official OptDigits features: 64 values in row order.
                ax.imshow(
                    features.reshape(8, 8),
                    cmap="gray_r",
                    interpolation="nearest",
                    vmin=0,
                    vmax=1,
                )

            elif dataset == "pendigits":
                # PenDigits features: x1, y1, ..., x8, y8.
                points = features.reshape(8, 2)
                ax.plot(
                    points[:, 0],
                    points[:, 1],
                    "-o",
                    color="black",
                    linewidth=2,
                    markersize=3,
                )

                # Green marks the start; red marks the end.
                ax.scatter(
                    points[0, 0], points[0, 1],
                    color="green", s=35, zorder=3,
                )
                ax.scatter(
                    points[-1, 0], points[-1, 1],
                    color="red", s=35, zorder=3,
                )
                ax.set_aspect("equal", adjustable="box")
                ax.margins(0.15)

            title = (
                f"Example {index + 1}\n"
                f"True: {y[index]} | Predicted: {prediction[index]}"
            )

            if writer_ids is not None:
                title += f"\nWriter {writer_ids[index]}"

            ax.set_title(title, fontsize=10)

        fig.suptitle(
            f"{dataset}: {split.replace('_', ' ')} misclassifications "
            f"— page {page + 1}/{pages}",
            fontsize=14,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))

        path = folder / f"errors_page_{page + 1:03d}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)

def run(args):
    # Load only the selected model implementation.
    module = (
        "src.mlp"
        if args.model == "original"
        else "src.mlp_dropout"
    )
    model_api = import_module(module)
    train_kwargs = (
        {"dropout": args.dropout}
        if args.model == "dropout"
        else {}
    )

    S = E.load_splits(args.dataset)

    configs = {
        cfg.label(args.dataset): cfg
        for cfg in E.candidate_configs(args.dataset)
    }
    if args.augmentation not in configs:
        raise ValueError(
            f"Unknown augmentation {args.augmentation!r}. "
            f"Choose from: {list(configs)}"
        )
    cfg = configs[args.augmentation]

    X_val = S["X_full"][S["val_idx"]] / S["scale"]
    y_val = S["y_full"][S["val_idx"]]
    y_train = S["y_full"][S["train_idx"]]

    # Validate the additional file without using it for training
    # or model selection.
    delimiter = None if args.delimiter == "whitespace" else args.delimiter
    X_extra, y_extra = load_extra(
        args.extra_test,
        delimiter=delimiter,
        n_features=S["X_full"].shape[1],
        scale=S["scale"],
        normalized=args.extra_normalized,
    )

    print(
        f"Training {args.dataset}: model={args.model}, "
        f"augmentation={args.augmentation}, "
        f"lr={args.lr:g}, l2={args.l2:g}",
        flush=True,
    )

    if len(y_extra) != 5 * 250:
        raise ValueError(
        "Expected 1,250 custom examples: "
        "250 consecutive examples for each writer, 1–5."
    )

    writer_ids = np.repeat(np.arange(1, 6), 250)

    # Stage 1: select the training duration on normal validation data.
    development_model = model_api.train(
        views(S, S["train_idx"], cfg, args.seed),
        y_train,
        lr=args.lr,
        l2=args.l2,
        epochs=args.epochs,
        X_val=X_val,
        y_val=y_val,
        seed=args.seed,
        **train_kwargs,
    )

    val_acc, val_loss = model_api.val_scores(
        development_model, X_val, y_val
    )
    selected_epochs = development_model.best_epoch

    print(
        f"Validation accuracy: {val_acc:.2%}; "
        f"selected epochs: {selected_epochs}",
        flush=True,
    )

    # Stage 2: retrain the frozen configuration on all official
    # training data. Neither test set is passed to train().
    full = np.arange(len(S["y_full"]))

    final_model = model_api.train(
        views(S, full, cfg, args.seed),
        S["y_full"],
        lr=args.lr,
        l2=args.l2,
        epochs=selected_epochs,
        seed=args.seed,
        **train_kwargs,
    )

    official_test = evaluate(
        model_api,
        final_model,
        S["X_te"] / S["scale"],
        S["y_te"],
    )
    additional_test = evaluate(
        model_api,
        final_model,
        X_extra,
        y_extra,
    )

    result = {
        "dataset": args.dataset,
        "model": args.model,
        "augmentation": args.augmentation,
        "seed": args.seed,
        "lr": args.lr,
        "l2": args.l2,
        "dropout": args.dropout if args.model == "dropout" else 0.0,
        "max_epochs": args.epochs,
        "selected_epochs": selected_epochs,
        "n_params": final_model.n_params,
        "validation": {
            "accuracy": val_acc,
            "cross_entropy": val_loss,
        },
        "official_test": official_test,
        "additional_test": {
            "source": str(args.extra_test.resolve()),
            **additional_test,
        },
    }

    # Require a fresh directory to avoid overwriting another run.
    args.output.mkdir(parents=True, exist_ok=False)

    if args.visualize_errors:
        if len(y_extra) != 1250:
            raise ValueError(
                "Expected 1,250 custom examples: "
                "250 consecutive examples per writer, 1–5."
            )

        writer_ids = np.repeat(np.arange(1, 6), 250)

        visualize_misclassified(
            model_api,
            final_model,
            S["X_te"] / S["scale"],
            S["y_te"],
            dataset=args.dataset,
            output_dir=args.output,
            split="official_test",
        )

        visualize_misclassified(
            model_api,
            final_model,
            X_extra,
            y_extra,
            dataset=args.dataset,
            output_dir=args.output,
            split="custom_test",
            writer_ids=writer_ids,
        )

    plot_loss(development_model, args)
    
    (args.output / "results.json").write_text(
        json.dumps(result, indent=2)
    )

    for label, report in (
        ("official", official_test),
        ("additional", additional_test),
    ):
        print(
            f"{label.capitalize()} test: "
            f"{report['accuracy']:.2%} "
            f"({report['samples']} examples)",
            flush=True,
        )

        plot_confusion(
            np.array(report["confusion_matrix"]),
            f"{args.dataset} {args.model}: {label} test",
            args.output / f"{label}_confusion.png",
        )

    print(f"Saved results to {args.output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--dataset",
        choices=["optdigits", "pendigits"],
        required=True,
    )
    parser.add_argument(
        "--model",
        choices=["original", "dropout"],
        default="original",
    )
    parser.add_argument("--augmentation", default="none")
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--l2", type=float, required=True)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=E.SEED)

    parser.add_argument("--extra-test", type=Path, required=True)
    parser.add_argument(
        "--delimiter",
        default=",",
        help="Additional file delimiter; use 'whitespace' for spaces/tabs.",
    )
    parser.add_argument(
        "--extra-normalized",
        action="store_true",
        help="Additional test features are already normalized.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New output directory for this run.",
    )
    parser.add_argument(
    "--visualize-errors",
    action="store_true",
    help="Save misclassified examples for both test sets.",
    )
    args = parser.parse_args()

    if args.lr <= 0:
        parser.error("--lr must be positive")
    if args.l2 < 0:
        parser.error("--l2 must be nonnegative")
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be at least 0 and less than 1")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.output.exists():
        parser.error("--output must be a new directory")

    run(args)