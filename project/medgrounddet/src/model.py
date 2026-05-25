"""MedGroundDet Stage 1 — CLIP-based phrase grounding model.

Architecture:
    CLIP ViT-B/16 (frozen) → patch features [B, 196, 768]
    CLIP text encoder (frozen) → EOS embed [B, 512]  (serves as DET query)
    DetectionHead: cross-attn(DET query × patch features) + MLP → box [B, 4]

Stage 2 will replace the CLIP text encoder with LLaVA-Med-7B + LoRA
and introduce the proper <DET> token.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor


# ── sub-modules ──────────────────────────────────────────────────────────────

class DetectionHead(nn.Module):
    """
    DETR-style detection head.

    Args:
        d_img   : dim of image patch features after projection
        d_query : dim of DET query after projection
        d_model : hidden dim for cross-attention and FFN
        n_heads : number of attention heads
    """

    def __init__(self, d_img: int, d_query: int, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.img_proj   = nn.Linear(d_img,   d_model)
        self.query_proj = nn.Linear(d_query, d_model)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)

        self.box_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(inplace=True),
            nn.Linear(d_model // 2, 4),
            nn.Sigmoid(),
        )

    def forward(
        self,
        img_feats: torch.Tensor,   # [B, N_patches, d_img]
        det_query: torch.Tensor,   # [B, d_query]
    ) -> torch.Tensor:             # [B, 4]  xyxy in [0,1]
        img  = self.img_proj(img_feats)                  # [B, N, d_model]
        q    = self.query_proj(det_query).unsqueeze(1)   # [B, 1, d_model]

        attn_out, _ = self.cross_attn(query=q, key=img, value=img)
        q = self.norm(q + attn_out)                      # residual + norm

        return self.box_head(q.squeeze(1))               # [B, 4]


# ── main model ───────────────────────────────────────────────────────────────

class MedGroundDetStage1(nn.Module):
    """
    Stage 1 phrase grounding model.

    Inputs (per forward call):
        pixel_values  : FloatTensor [B, 3, img_size, img_size]
        input_ids     : LongTensor  [B, seq_len]    — CLIP-tokenised phrase
        attention_mask: LongTensor  [B, seq_len]

    Output:
        pred_boxes : FloatTensor [B, 4]  — (x1, y1, x2, y2) normalised to [0,1]
    """

    # CLIP ViT-B/16 hidden dims
    _D_VISION = 768   # patch transformer hidden size
    _D_TEXT   = 512   # text transformer hidden size (= CLIP projection dim)

    def __init__(
        self,
        clip_model_name: str = "openai/clip-vit-base-patch16",
        d_model: int = 256,
        n_heads: int = 8,
    ) -> None:
        super().__init__()

        clip = CLIPModel.from_pretrained(clip_model_name)

        self.vision_model = clip.vision_model
        self.text_model   = clip.text_model

        # Freeze both encoders
        for p in self.vision_model.parameters():
            p.requires_grad_(False)
        for p in self.text_model.parameters():
            p.requires_grad_(False)

        self.det_head = DetectionHead(
            d_img=self._D_VISION,
            d_query=self._D_TEXT,
            d_model=d_model,
            n_heads=n_heads,
        )

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """→ patch features [B, 196, 768], CLS token excluded."""
        out = self.vision_model(pixel_values=pixel_values)
        return out.last_hidden_state[:, 1:]  # drop CLS

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """→ EOS embedding [B, 512] used as DET query."""
        out = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        # pooler_output = hidden state at EOS position, projected
        return out.pooler_output

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        img_feats = self.encode_image(pixel_values)
        det_query = self.encode_text(input_ids, attention_mask)
        return self.det_head(img_feats, det_query)


# ── factory ──────────────────────────────────────────────────────────────────

def build_model(cfg: dict) -> MedGroundDetStage1:
    return MedGroundDetStage1(
        clip_model_name=cfg.get("clip_model", "openai/clip-vit-base-patch16"),
        d_model=cfg.get("d_model", 256),
        n_heads=cfg.get("n_heads", 8),
    )


def build_processor(clip_model_name: str = "openai/clip-vit-base-patch16") -> CLIPProcessor:
    """Returns the CLIP processor (image preprocessor + tokenizer)."""
    return CLIPProcessor.from_pretrained(clip_model_name)
