#!/usr/bin/env python3
"""Evaluate a Stage 1 checkpoint on any MS-CXR split.

Usage:
    python scripts/eval.py --checkpoint outputs/checkpoints/stage1/best.pth --split test
    python scripts/eval.py --checkpoint outputs/checkpoints/stage1/best.pth --split val --save-preds
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPO_ROOT = ROOT.parents[1]

from src.data.dataset import build_dataloader
from src.losses import box_iou
from src.model import build_model, build_processor

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Path to .pth checkpoint")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save-preds", action="store_true",
                   help="Save per-sample predictions to outputs/preds/")
    return p.parse_args()


def tokenize(phrases: list[str], processor, device: torch.device) -> dict:
    tok = processor(
        text=phrases, return_tensors="pt",
        padding=True, truncation=True, max_length=77,
    )
    return {k: v.to(device) for k, v in tok.items() if k in ("input_ids", "attention_mask")}


@torch.no_grad()
def run_eval(
    model: torch.nn.Module,
    loader,
    processor,
    device: torch.device,
    save_preds: bool = False,
) -> dict:
    model.eval()

    all_iou    = []
    all_preds  = []   # only populated if save_preds=True
    all_gt     = []

    for batch in loader:
        images = batch["image"].to(device)
        boxes  = batch["box"].to(device)
        tok    = tokenize(batch["phrase"], processor, device)

        pred = model(images, tok["input_ids"], tok["attention_mask"])
        iou  = box_iou(pred, boxes)
        all_iou.append(iou.cpu())

        if save_preds:
            all_preds.append(pred.cpu())
            all_gt.append(boxes.cpu())

    iou_tensor = torch.cat(all_iou)

    metrics = {
        "acc@0.5":  (iou_tensor > 0.50).float().mean().item(),
        "acc@0.25": (iou_tensor > 0.25).float().mean().item(),
        "miou":     iou_tensor.mean().item(),
        "n_samples": len(iou_tensor),
    }

    if save_preds:
        preds_tensor = torch.cat(all_preds)
        gt_tensor    = torch.cat(all_gt)
        metrics["_preds"] = preds_tensor
        metrics["_gt"]    = gt_tensor

    return metrics


def main() -> None:
    args   = parse_args()
    ckpt   = torch.load(args.checkpoint, map_location="cpu")
    cfg    = ckpt.get("cfg", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}  checkpoint: {args.checkpoint}")

    # ── model ──
    model_cfg = cfg.get("model", {})
    processor = build_processor(model_cfg.get("clip_model", "openai/clip-vit-base-patch16"))
    model     = build_model(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    log.info(f"Loaded from epoch {ckpt.get('epoch', '?')}  best_acc={ckpt.get('best_acc', '?'):.4f}")

    # ── data ──
    data_cfg  = cfg.get("data", {})
    data_root = REPO_ROOT / data_cfg.get("data_root", "data/MS_CXR")
    loader    = build_dataloader(
        data_root, args.split,
        img_size=data_cfg.get("img_size", 224),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )

    # ── evaluate ──
    metrics = run_eval(model, loader, processor, device, save_preds=args.save_preds)

    log.info(
        f"Split={args.split}  n={metrics['n_samples']}\n"
        f"  acc@0.5  = {metrics['acc@0.5']:.4f}\n"
        f"  acc@0.25 = {metrics['acc@0.25']:.4f}\n"
        f"  mIoU     = {metrics['miou']:.4f}"
    )

    # ── save predictions ──
    if args.save_preds:
        out_dir = ROOT / "outputs" / "preds"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(args.checkpoint).stem

        torch.save(metrics["_preds"], out_dir / f"{stem}_{args.split}_preds.pt")
        torch.save(metrics["_gt"],    out_dir / f"{stem}_{args.split}_gt.pt")

        summary = {k: v for k, v in metrics.items() if not k.startswith("_")}
        (out_dir / f"{stem}_{args.split}_metrics.json").write_text(
            json.dumps(summary, indent=2)
        )
        log.info(f"Predictions saved to {out_dir}/")


if __name__ == "__main__":
    main()
