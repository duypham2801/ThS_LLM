"""Visualise random MS-CXR samples: image + bounding box + phrase."""

import random
import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parents[1] / "data" / "MS_CXR"
sys.path.insert(0, str(ROOT))

from src.data.dataset import _load_annotations

N = 12
SEED = 42
SPLIT = "train"
OUT = ROOT / "outputs" / "dataset_viz.png"


def draw_sample(ax, sample, data_root: Path):
    _, _, _, rel_path, (x, y, w, h), img_w, img_h, phrase = sample
    if isinstance(phrase, bytes):
        phrase = phrase.decode("utf-8")

    img = Image.open(data_root / "MS_CXR" / rel_path).convert("RGB")
    ax.imshow(img, cmap="gray" if img.mode == "L" else None)

    rect = patches.Rectangle(
        (x, y), w, h,
        linewidth=2, edgecolor="lime", facecolor="none",
    )
    ax.add_patch(rect)
    ax.set_title(phrase, fontsize=7, wrap=True)
    ax.axis("off")


def main():
    random.seed(SEED)
    samples = _load_annotations(DATA_ROOT, SPLIT)
    chosen = random.sample(samples, N)

    cols = 4
    rows = (N + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flatten()

    for ax, sample in zip(axes, chosen):
        draw_sample(ax, sample, DATA_ROOT)
    for ax in axes[N:]:
        ax.axis("off")

    fig.suptitle(f"MS-CXR {SPLIT} — {N} random samples", fontsize=12, y=1.01)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"Saved → {OUT}")


if __name__ == "__main__":
    main()
