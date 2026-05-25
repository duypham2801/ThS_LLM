"""Detection losses for Stage 1 supervised training.

L_supervised = λ_l1 * L_L1 + λ_giou * L_GIoU

All boxes are (x1, y1, x2, y2) normalised to [0, 1].
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def box_iou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU for two sets of boxes, same batch size.

    Args:
        pred   : [B, 4]  (x1,y1,x2,y2) in [0,1]
        target : [B, 4]

    Returns:
        iou    : [B]
    """
    ix1 = torch.max(pred[:, 0], target[:, 0])
    iy1 = torch.max(pred[:, 1], target[:, 1])
    ix2 = torch.min(pred[:, 2], target[:, 2])
    iy2 = torch.min(pred[:, 3], target[:, 3])

    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)

    area_p = (pred[:, 2]   - pred[:, 0])   * (pred[:, 3]   - pred[:, 1])
    area_t = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
    union  = (area_p + area_t - inter).clamp(min=1e-6)

    return inter / union


def box_giou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Generalised IoU per sample.  Range [-1, 1], higher = better.

    Args:
        pred   : [B, 4]
        target : [B, 4]

    Returns:
        giou   : [B]
    """
    iou = box_iou(pred, target)

    # smallest enclosing box
    ex1 = torch.min(pred[:, 0], target[:, 0])
    ey1 = torch.min(pred[:, 1], target[:, 1])
    ex2 = torch.max(pred[:, 2], target[:, 2])
    ey2 = torch.max(pred[:, 3], target[:, 3])
    enc_area = ((ex2 - ex1) * (ey2 - ey1)).clamp(min=1e-6)

    area_p = (pred[:, 2]   - pred[:, 0])   * (pred[:, 3]   - pred[:, 1])
    area_t = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
    ix1 = torch.max(pred[:, 0], target[:, 0])
    iy1 = torch.max(pred[:, 1], target[:, 1])
    ix2 = torch.min(pred[:, 2], target[:, 2])
    iy2 = torch.min(pred[:, 3], target[:, 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    union = (area_p + area_t - inter).clamp(min=1e-6)

    return iou - (enc_area - union) / enc_area


def detection_loss(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    lambda_l1: float = 5.0,
    lambda_giou: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined L1 + GIoU detection loss.

    Args:
        pred_boxes   : [B, 4]  model output, already in (x1,y1,x2,y2) via Sigmoid
        target_boxes : [B, 4]  ground truth
        lambda_l1    : weight for L1 term  (DETR default = 5)
        lambda_giou  : weight for GIoU term (DETR default = 2)

    Returns:
        loss   : scalar tensor (differentiable)
        components : {"l1": float, "giou": float, "total": float}
    """
    l1   = F.l1_loss(pred_boxes, target_boxes, reduction="mean")
    giou = (1.0 - box_giou(pred_boxes, target_boxes)).mean()

    total = lambda_l1 * l1 + lambda_giou * giou

    return total, {
        "loss/total": total.item(),
        "loss/l1":    l1.item(),
        "loss/giou":  giou.item(),
    }
