"""Train the development-selected OptDigits MLP on original 32 x 32 bitmaps."""

from csci467_mlp_experiments.run_mlp import selected_cli


if __name__ == "__main__":
    selected_cli("optdigits", "raw_pixels_augmentation", seed=42, epochs=980)
