#!/usr/bin/env python3
"""Download ChestX-Det from HuggingFace, extract bounding boxes, save locally.

Run once:
    python scripts/download_chestxdet.py --out data/chestxdet

Output:
    data/chestxdet/
    ├── images/train/*.jpg
    ├── images/val/*.jpg
    ├── images/test/*.jpg
    ├── train.jsonl
    ├── val.jsonl
    └── test.jsonl

Each JSONL line:
    {"img": "images/train/00001.jpg", "box": [x1,y1,x2,y2], "phrase": "Nodule"}
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

CLASSES: dict[int, str] = {
    0:  "Atelectasis",
    1:  "Calcification",
    2:  "Consolidation",
    3:  "Effusion",
    4:  "Emphysema",
    5:  "Fibrosis",
    6:  "Fracture",
    7:  "Mass",
    8:  "Nodule",
    9:  "Pleural Thickening",
    10: "Pneumothorax",
    11: "Cardiomegaly",
    12: "Infection",
}

_BACKGROUND_LABEL = 255
_MIN_INSTANCE_PX  = 16
_VAL_FRACTION     = 0.10
_HF_REPO          = "natealberti/ChestX-Det"


def extract_instances(
    mask_arr:  np.ndarray,
    label_arr: np.ndarray,
    img_h: int,
    img_w: int,
) -> list[tuple[list[float], str]]:
    results = []
    unique_colors = np.unique(mask_arr.reshape(-1, 3), axis=0)
    for color in unique_colors:
        if color.sum() == 0:
            continue
        instance_mask = np.all(mask_arr == color, axis=2)
        if instance_mask.sum() < _MIN_INSTANCE_PX:
            continue
        ys, xs = np.where(instance_mask)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        if x2 <= x1 or y2 <= y1:
            continue
        cls_vals = label_arr[instance_mask].astype(np.int32)
        valid    = cls_vals[cls_vals != _BACKGROUND_LABEL]
        if len(valid) == 0:
            continue
        phrase = CLASSES.get(int(np.bincount(valid).argmax()))
        if phrase is None:
            continue
        box = [x1 / img_w, y1 / img_h, x2 / img_w, y2 / img_h]
        results.append((box, phrase))
    return results


def process_split(
    hf_split,
    split_name: str,
    out_root: Path,
) -> None:
    img_dir  = out_root / "images" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_root / f"{split_name}.jsonl"

    scan_ds = hf_split.select_columns(["mask", "label"])
    n_images = len(hf_split)
    n_instances = 0
    records: list[dict] = []

    log.info(f"Processing {split_name}: {n_images} images → {img_dir}")

    for idx in range(n_images):
        # save image as JPEG (RGB)
        img_filename = f"{idx:05d}.jpg"
        img_path_rel = f"images/{split_name}/{img_filename}"
        img_path_abs = out_root / img_path_rel

        if not img_path_abs.exists():
            image = hf_split[idx]["image"].convert("RGB")
            image.save(img_path_abs, "JPEG", quality=95)

        # extract bounding boxes from mask + label
        sample    = scan_ds[idx]
        mask_arr  = np.array(sample["mask"])
        label_arr = np.array(sample["label"])
        img_h, img_w = mask_arr.shape[:2]

        for box, phrase in extract_instances(mask_arr, label_arr, img_h, img_w):
            records.append({"img": img_path_rel, "box": box, "phrase": phrase})
            n_instances += 1

        del sample, mask_arr, label_arr

        if (idx + 1) % 100 == 0:
            log.info(f"  {idx+1}/{n_images} images  {n_instances} instances so far")

    with open(jsonl_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    log.info(f"  Saved {n_instances} instances → {jsonl_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/chestxdet", help="Output directory")
    p.add_argument("--repo", default=_HF_REPO)
    args = p.parse_args()
    out_root = Path(args.out)

    log.info(f"Loading dataset from HuggingFace: {args.repo}")
    hf_train_full = load_dataset(args.repo, split="train")
    hf_test       = load_dataset(args.repo, split="test")

    n_val   = max(1, int(len(hf_train_full) * _VAL_FRACTION))
    n_train = len(hf_train_full) - n_val
    hf_train = hf_train_full.select(range(n_train))
    hf_val   = hf_train_full.select(range(n_train, len(hf_train_full)))

    log.info(f"Splits: train={len(hf_train)}  val={len(hf_val)}  test={len(hf_test)}")

    process_split(hf_train, "train", out_root)
    process_split(hf_val,   "val",   out_root)
    process_split(hf_test,  "test",  out_root)

    log.info(f"\nDone. Dataset saved to {out_root.resolve()}")
    log.info("Update configs to use this local path.")


if __name__ == "__main__":
    main()
