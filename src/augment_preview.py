"""Draw original digits next to augmented copies, to check they still look right.

Run from the repo root:  python3 -m src.augment_preview
Writes results/augment/preview_{optdigits,pendigits}.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import augment, data

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "augment"
N_COPIES = 6
SURFACE = "#fcfcfb"
START, END = "#eb6834", "#1baf7a"   # first / last pen point, as in our error analysis


def draw(ax, name, x):
    if name == "optdigits":
        ax.imshow(x.reshape(8, 8), cmap="Greys", vmin=0, vmax=16)
    else:
        p = x.reshape(8, 2)
        ax.plot(p[:, 0], p[:, 1], color="#9a9893", linewidth=1.2, zorder=1)
        ax.scatter(p[:, 0], p[:, 1], c=np.linspace(0, 1, 8), s=14, zorder=2,
                   cmap=matplotlib.colors.LinearSegmentedColormap.from_list("se", [START, END]))
        ax.set_xlim(-8, 108)
        ax.set_ylim(-8, 108)
        ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#e4e3df")


def preview(name, cfg=None, seed=0):
    cfg = cfg or augment.config()
    raw = augment.load_raw(name, "tra")
    _, y, _ = data.load(name, "tra")
    rng = np.random.default_rng(seed)
    idx = np.array([rng.choice(np.flatnonzero(y == d)) for d in range(10)])
    X, _ = augment.augment_set(name, raw, y, idx, cfg, k=N_COPIES, seed=seed)
    X = X.reshape(N_COPIES + 1, 10, -1)

    fig, axes = plt.subplots(10, N_COPIES + 1, figsize=(1.0 * (N_COPIES + 1), 10.4),
                             facecolor=SURFACE)
    for d in range(10):
        for j in range(N_COPIES + 1):
            draw(axes[d, j], name, X[j, d])
        axes[d, 0].set_ylabel(str(d), rotation=0, labelpad=10, fontsize=11)
    axes[0, 0].set_title("original", fontsize=9)
    for j in range(1, N_COPIES + 1):
        axes[0, j].set_title(f"aug {j}", fontsize=9)
    pretty = {"optdigits": "OptDigits", "pendigits": "PenDigits"}[name]
    fig.suptitle(f"{pretty}: augmentation {cfg.label(name)}", fontsize=10, x=0.02, ha="left")
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"preview_{name}.png"
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return path


if __name__ == "__main__":
    for name in ["optdigits", "pendigits"]:
        print(preview(name))
