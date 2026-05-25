#!/usr/bin/env python3
"""Stage 1 supervised training: MS-CXR phrase grounding.

Usage:
    python scripts/train_stage1.py --config configs/stage1.yaml
    python scripts/train_stage1.py --config configs/stage1.yaml --no-wandb
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn as nn
import yaml
from transformers import get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPO_ROOT = ROOT.parents[1]

from src.data.dataset import build_dataloader
from src.losses import box_iou, detection_loss
from src.model import build_model, build_processor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── helpers ──────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to stage1.yaml")
    p.add_argument("--no-wandb", action="store_true", help="Disable W&B logging")
    p.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    return p.parse_args()


def load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def tokenize(phrases: list[str], processor, device: torch.device) -> dict:
    tok = processor(
        text=phrases,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    )
    return {k: v.to(device) for k, v in tok.items() if k in ("input_ids", "attention_mask")}


def save_checkpoint(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)



# ── train / eval loops ───────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    processor,
    device: torch.device,
    cfg: dict,
    epoch: int,
    use_wandb: bool,
) -> dict:
    model.train()
    tcfg = cfg["train"]
    total_loss = total_l1 = total_giou = 0.0
    log_every = cfg["logging"]["log_every"]

    for step, batch in enumerate(loader):
        images = batch["image"].to(device)
        boxes  = batch["box"].to(device)
        tok    = tokenize(batch["phrase"], processor, device)

        pred = model(images, tok["input_ids"], tok["attention_mask"])
        loss, comps = detection_loss(
            pred, boxes,
            lambda_l1=tcfg["lambda_l1"],
            lambda_giou=tcfg["lambda_giou"],
        )

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        optimizer.step()
        scheduler.step()

        total_loss += comps["loss/total"]
        total_l1   += comps["loss/l1"]
        total_giou += comps["loss/giou"]

        if (step + 1) % log_every == 0:
            lr = scheduler.get_last_lr()[0]
            log.info(
                f"E{epoch:02d} step {step+1}/{len(loader)} "
                f"loss={comps['loss/total']:.4f} "
                f"l1={comps['loss/l1']:.4f} "
                f"giou={comps['loss/giou']:.4f} "
                f"lr={lr:.2e}"
            )
            if use_wandb:
                import wandb
                wandb.log({
                    "train/loss":  comps["loss/total"],
                    "train/l1":    comps["loss/l1"],
                    "train/giou":  comps["loss/giou"],
                    "train/lr":    lr,
                    "step": epoch * len(loader) + step,
                })

    n = len(loader)
    return {
        "loss/total": total_loss / n,
        "loss/l1":    total_l1   / n,
        "loss/giou":  total_giou / n,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    processor,
    device: torch.device,
) -> dict:
    model.eval()
    all_iou = []

    for batch in loader:
        images = batch["image"].to(device)
        boxes  = batch["box"].to(device)
        tok    = tokenize(batch["phrase"], processor, device)

        pred = model(images, tok["input_ids"], tok["attention_mask"])
        iou  = box_iou(pred, boxes)
        all_iou.append(iou.cpu())

    iou_tensor = torch.cat(all_iou)
    return {
        "acc@0.5": (iou_tensor > 0.5).float().mean().item(),
        "acc@0.25": (iou_tensor > 0.25).float().mean().item(),
        "miou":    iou_tensor.mean().item(),
    }


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    cfg  = load_cfg(args.config)
    use_wandb = not args.no_wandb

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # file logging
    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    run_name = cfg["logging"].get("run_name", "stage1")
    fh = logging.FileHandler(log_dir / f"{run_name}.log")
    fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S"))
    logging.getLogger().addHandler(fh)

    log.info(f"Device: {device}")

    # ── data ──
    dcfg = cfg["data"]
    data_root = REPO_ROOT / dcfg["data_root"]
    train_loader = build_dataloader(
        data_root, "train",
        img_size=dcfg["img_size"],
        batch_size=dcfg["batch_size"],
        num_workers=dcfg["num_workers"],
    )
    val_loader = build_dataloader(
        data_root, "val",
        img_size=dcfg["img_size"],
        batch_size=dcfg["batch_size"],
        num_workers=dcfg["num_workers"],
    )

    # ── model ──
    processor = build_processor(cfg["model"]["clip_model"])
    model     = build_model(cfg["model"]).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Trainable params: {trainable/1e3:.1f}K")

    # ── optimizer + scheduler ──
    tcfg = cfg["train"]
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=tcfg["lr"],
        weight_decay=tcfg["weight_decay"],
    )
    total_steps   = tcfg["epochs"] * len(train_loader)
    warmup_steps  = tcfg["warmup_epochs"] * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # ── resume ──
    start_epoch = 0
    best_acc    = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
        best_acc    = ckpt["best_acc"]
        log.info(f"Resumed from epoch {ckpt['epoch']}  best_acc={best_acc:.4f}")

    # ── wandb ──
    lcfg = cfg["logging"]
    if use_wandb:
        import wandb
        wandb.init(
            project=lcfg["wandb_project"],
            name=lcfg["run_name"],
            config=cfg,
        )

    # ── training loop ──
    save_dir = Path(lcfg["save_dir"])
    for epoch in range(start_epoch, tcfg["epochs"]):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler,
            processor, device, cfg, epoch, use_wandb,
        )
        val_metrics = evaluate(model, val_loader, processor, device)

        log.info(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_metrics['loss/total']:.4f} | "
            f"val acc@0.5={val_metrics['acc@0.5']:.4f} "
            f"miou={val_metrics['miou']:.4f}"
        )

        if use_wandb:
            import wandb
            wandb.log({"epoch": epoch, **{f"val/{k}": v for k, v in val_metrics.items()}})

        # save best checkpoint
        if val_metrics["acc@0.5"] > best_acc:
            best_acc = val_metrics["acc@0.5"]
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "best_acc": best_acc,
                    "cfg": cfg,
                },
                save_dir / "best.pth",
            )
            log.info(f"  → saved best  acc@0.5={best_acc:.4f}")

        # save latest checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "best_acc": best_acc,
                    "cfg": cfg,
                },
                save_dir / f"epoch_{epoch:03d}.pth",
            )

    log.info(f"Training done. Best val acc@0.5 = {best_acc:.4f}")
    if use_wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
