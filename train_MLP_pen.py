"""Train the development-selected PenDigits MLP with 10% hidden-layer dropout."""

from csci467_mlp_experiments.run_mlp import selected_cli


if __name__ == "__main__":
    selected_cli("pendigits", "dropout", seed=44, epochs=735)
