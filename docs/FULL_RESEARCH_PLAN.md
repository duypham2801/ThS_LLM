# MedGroundDet — Kế hoạch nghiên cứu đầy đủ

**Cập nhật**: 2026-05-25  
**Tham chiếu**: `STAGE2_PLAN.md` (chi tiết kỹ thuật Stage 2), `refine-logs/EXPERIMENT_PLAN.md` (experiment matrix)

---

## 1. Tổng quan hướng nghiên cứu

### Vấn đề

Các medical MLLM hiện tại (LLaVA-Med, RadFM, MedRegA) xử lý VQA và report generation tốt, nhưng chưa có phương pháp khai thác report-image pairs như semi-supervised signal để sinh **bounding box** chính xác. Các grounding model (GroundingDINO, BiomedParse) không hiểu ngôn ngữ radiology report.

### Hướng giải quyết: ba contribution xếp chồng

```
Track A — Base supervised
    LLaVA-Med-7B + LoRA + <DET> token + DetectionHead
    Train: MS-CXR + ChestX-Det10 (có box annotation)

        +

Track B — Semi-supervised với TBC loss  [contribution 1]
    Dùng MIMIC-CXR report-image pairs (không có box)
    RadGraph parse → anatomy constraint
    L_tbc = 1 − IoU(pred_box, anatomy_mask)

        +

Track C — Region-Aware Refinement (reasoning)  [contribution 2]
    Coarse box → <ZOOM> crop → fine detection trên high-res patch
    Mô phỏng workflow radiologist: overview → zoom → confirm
```

### Comparison table mục tiêu

| Model | val acc@0.5 | val mIoU | Ghi chú |
|---|---|---|---|
| Stage 1 baseline (CLIP frozen) | 0.1765 | 0.267 | Đã có |
| **A** Track A — supervised only | ? | ? | LLaVA-Med, không MIMIC |
| **A+B** Track A + TBC semi-supervised | ? | ? | Contribution 1 |
| **A+B+C** Track A + TBC + Reasoning | ? | ? | Contribution 2 |
| Kill-test: GroundingDINO+pseudo (no LLM) | ? | ? | Baseline cạnh tranh |

**Mục tiêu tối thiểu để publish**: A+B > A ≥ 3 points acc@0.5.  
**Mục tiêu đầy đủ**: A+B+C > A+B ≥ 2 points acc@0.5.

---

## 2. Kiến trúc theo từng track

### Track A — Architecture cơ bản

```
Input: CXR image (224×224) + phrase/finding text
          │                        │
          ▼                        ▼
  BiomedCLIP ViT-B/16         LLaVA-Med-7B
  (frozen)                    + LoRA rank 16
  → [B, 196, 768]             + <DET> token
  patch features              → hidden[<DET>] [B, 4096]
          │                        │
          └──────────┬─────────────┘
                     ▼
              DetectionHead
         cross-attn(DET × patches)
                     │
                     ▼
              pred_box [B, 4]   ← (x1,y1,x2,y2) ∈ [0,1]
```

Thay đổi so với Stage 1:
- CLIP text encoder → LLaVA-Med-7B hidden state tại `<DET>` position
- `d_query`: 512 → 4096 (thay trong DetectionHead)
- Visual encoder: `openai/clip-vit-base-patch16` → `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`

### Track B — Thêm TBC loss

Không thay đổi architecture. Thêm training signal:

```
MIMIC-CXR report
      │
      ▼
RadGraph parser → (finding, anatomy, present) triples
      │
      ▼
torchxrayvision anatomy segmenter
      │
      ▼
soft mask M_a ∈ [0,1]^{H×W}

Loss bổ sung:  L_tbc = 1 − IoU(pred_box, M_a)
```

### Track C — Region-Aware Refinement

```
Pass 1 (full image 224×224):
    → coarse_box [B, 4]          ← DetectionHead như cũ

Pass 2 (zoomed region):
    crop = ROIAlign(image, coarse_box, size=224)
    → crop_features [B, 196, 768] ← BiomedCLIP trên crop
    → fine_box_delta [B, 4]       ← RefineHead nhỏ (MLP)
    → final_box = coarse_box + delta  (clamp [0,1])
```

**Tại sao không học "when to zoom"**: Zoom luôn xảy ra. Loại bỏ vấn đề chicken-and-egg, không cần training signal cho zoom decision, inference cost chỉ tăng ~1.3× (BiomedCLIP encoder crop nhỏ).

**RefineHead**: Linear(768 + 4096, 256) → ReLU → Linear(256, 4) → Tanh × 0.2 (delta trong [-0.2, 0.2]).

---

## 3. Chuẩn bị dataset — chi tiết

### 3.1 MS-CXR ✅ Đã có

```
data/MS_CXR/
├── MS_CXR_train.pth   (638 samples)
├── MS_CXR_val.pth     (85 samples)
├── MS_CXR_test.pth    (167 samples)
└── MS_CXR/files/      (1,047 images JPEG)
```

Format: `(idx1, idx2, idx3, img_path, (x,y,w,h), img_w, img_h, phrase)`  
DataLoader: `src/data/dataset.py` — hoàn chỉnh.

---

### 3.2 ChestX-Det10 ⬇️ Cần download

**Tại sao cần**: MS-CXR chỉ có 638 samples — không đủ để fine-tune LLaVA-Med-7B (7B params, LoRA nhưng vẫn cần ≥ 2-3K samples). ChestX-Det10 cung cấp 3,001 train samples với box annotation cho 10 loại finding.

**10 classes**: Atelectasis, Calcification, Consolidation, Effusion, Emphysema, Fibrosis, Fracture, Mass, Nodule, Pleural Thickening.

**Format annotation**:
```json
{
  "file_name": "00000001_000.png",
  "boxes": [
    {"category": "Effusion", "bbox": [x, y, w, h]},
    {"category": "Consolidation", "bbox": [x, y, w, h]}
  ]
}
```

**Download**:
```bash
# Option 1: từ paper GitHub
# https://github.com/Deepwise-AILab/ChestX-Det-Dataset
# Yêu cầu đăng ký, form đơn giản

# Option 2: Kaggle (mirror)
pip install kaggle
kaggle datasets download -d hphung/chest-xdet10
unzip chest-xdet10.zip -d data/chestxdet10/

# Cấu trúc sau download:
# data/chestxdet10/
# ├── train/              ← ~3,001 PNG images
# ├── test/               ← ~1,000 PNG images
# ├── train.json          ← annotations
# └── test.json
```

**DataLoader cần viết**: `src/data/dataset_chestxdet.py`  
Output item: `{"image": [3,224,224], "box": [4], "label": str}` — cùng format với MS-CXR.

---

### 3.3 MIMIC-CXR ⚠️ Cần PhysioNet credential

**Tại sao cần**: 200K+ report-image pairs không có box annotation. Đây là nguồn data chính cho TBC loss — contribution 1 không chạy được nếu không có MIMIC-CXR.

**Cách lấy access** (thường 1-3 ngày):
```
1. Đăng ký tài khoản: https://physionet.org/register/
2. Hoàn thành CITI training "Data or Specimens Only Research":
   https://physionet.org/settings/credentialing/
3. Request access MIMIC-CXR-JPG:
   https://physionet.org/content/mimic-cxr-jpg/2.0.0/
4. Sau khi approved:
   wget -r -N -c -np --user <username> --ask-password \
     https://physionet.org/files/mimic-cxr-jpg/2.0.0/
```

**Subset thực tế dùng** (không cần toàn bộ 200K):
- Chỉ cần report text + ảnh frontal PA view
- ~50K pairs là đủ cho Stage 2 training
- Files cần: `mimic-cxr-2.0.0-reports.zip` (reports) + `files/p*/s*/*.jpg` (ảnh)

**Cấu trúc sau download**:
```
data/mimic_cxr/
├── reports/                ← free-text radiology reports
│   └── files/p*/s*/       ← mỗi file .txt = 1 report
├── files/                  ← ảnh JPEG
│   └── p*/s*/*.jpg
└── mimic-cxr-2.0.0-metadata.csv  ← mapping study → split
```

**DataLoader cần viết**: `src/data/dataset_mimic.py`  
Output item: `{"image": [3,224,224], "report": str, "study_id": str}`

---

### 3.4 Pseudo-labels từ GroundingDINO

**Tại sao cần**: MIMIC-CXR không có box. Dùng GroundingDINO (pretrained, frozen) làm teacher để sinh pseudo-boxes cho semi-supervised training.

**Pipeline**:
```
MIMIC-CXR image + finding phrase (từ RadGraph parse)
    │
    ▼
GroundingDINO (IDEA-Research/grounding-dino-base)
    │
    ▼
boxes + confidence scores
    │
    ▼ filter confidence > 0.3
    ▼
pseudo_labels.jsonl:
{"study_id": "s50000123", "phrase": "consolidation", 
 "box": [0.3, 0.4, 0.6, 0.8], "conf": 0.72}
```

**Script cần viết**: `scripts/generate_pseudo.py`

```bash
python scripts/generate_pseudo.py \
  --data-root data/mimic_cxr \
  --radgraph-triples shared/parsers/radgraph_triples.jsonl \
  --output shared/pseudo_labels/mimic_pseudo.jsonl \
  --conf-thresh 0.3
```

---

### 3.5 Anatomy masks cho TBC loss

**Tại sao cần**: L_tbc = 1 − IoU(pred_box, M_a) cần soft anatomy mask M_a per-image.

**Tool dùng**: `torchxrayvision` — có sẵn trong `.venv`, segmentation model pretrained trên CXR anatomy.

```python
import torchxrayvision as xrv
seg_model = xrv.baseline_models.chestx_det.PSPNet()
# → 14 anatomy classes: left lung, right lung, 
#   left hilar, right hilar, spine, cardiac silhouette,
#   aortic knuckle, ...
```

**Mapping RadGraph anatomy → xrv class**:
| RadGraph anatomy | torchxrayvision class |
|---|---|
| right lower lobe | right lung (subregion) |
| left pleural space | left lung |
| cardiac silhouette | cardiac silhouette |
| right hilar | right hilar |
| mediastinum | mediastinum |

**Script cần viết**: Không cần script riêng — tính on-the-fly trong training loop vì masks thay đổi theo ảnh. Cache nếu memory cho phép.

---

### 3.6 RadGraph parse pipeline

**Tại sao cần**: Để trích xuất `(finding, anatomy, present)` triples từ free-text MIMIC-CXR reports cho TBC loss.

**Tool**: `radgraph` package — đã có trong `.venv`.

```python
from radgraph import RadGraph
model = RadGraph()
output = model(["There is consolidation in the right lower lobe."])
# → {"entities": {"1": {"tokens": "consolidation", "label": "OBS-DP", ...},
#                 "2": {"tokens": "right lower lobe", "label": "ANAT-DP", ...}},
#    "relations": [["1", "2", "located_at"]]}
```

**Output format** `shared/parsers/radgraph_triples.jsonl`:
```json
{"study_id": "s50000123", "triples": [
  {"finding": "consolidation", "anatomy": "right lower lobe", "present": true},
  {"finding": "effusion", "anatomy": "left pleural space", "present": true}
]}
```

**Script cần viết**: `scripts/parse_reports.py`

```bash
python scripts/parse_reports.py \
  --reports-dir data/mimic_cxr/reports \
  --output shared/parsers/radgraph_triples.jsonl \
  --batch-size 32
```

---

## 4. Thứ tự chuẩn bị dataset

```
Bước 1: ChestX-Det10 download + dataset_chestxdet.py
    Không cần credential. 1 buổi. Validate với visualize.
        │
        ▼
Bước 2: model_stage2.py (Track A)
    LLaVA-Med + LoRA + <DET>. 1-2 ngày.
        │
        ▼
Bước 3: Train Track A (MS-CXR + ChestX-Det10)
    Đo acc@0.5 cải thiện so với Stage 1 baseline (0.1765).
    Nếu < 0.35 → debug model trước khi sang semi-supervised.
        │
        ▼
Bước 4: Xin PhysioNet access (submit request ngay hôm nay)
    Song song với bước 2-3. Thường approve 1-3 ngày.
        │
        ▼
Bước 5: dataset_mimic.py + parse_reports.py
    Khi có MIMIC-CXR data.
        │
        ▼
Bước 6: generate_pseudo.py (GroundingDINO)
    Sinh pseudo-labels cho MIMIC-CXR.
        │
        ▼
Bước 7: losses_tbc.py + train_stage2.py (Track A+B)
        │
        ▼
Bước 8: RefineHead + train_stage3.py (Track A+B+C)
```

---

## 5. Kill-tests và go/no-go

| Checkpoint | Điều kiện pass | Điều kiện fail → hành động |
|---|---|---|
| Sau Track A | acc@0.5 > 0.35 | < 0.35 → debug LoRA config, thử rank 64 |
| Sau Track A+B | A+B > A ≥ 3 points | < 3 → giảm λ_tbc, kiểm tra RadGraph parse quality |
| Sau Track A+B | A+B > GroundingDINO+pseudo ≥ 2 points | < 2 → reframe contribution, TBC không đủ mạnh |
| Sau Track A+B+C | A+B+C > A+B ≥ 2 points | < 2 → bỏ reasoning, giữ A+B làm main |
| Ablation: TBC-only ≈ Full | xác nhận TBC là key | MT-teacher là key → rewrite narrative |

---

## 6. File structure mục tiêu

```
project/medgrounddet/
├── src/
│   ├── data/
│   │   ├── dataset.py              ✅ MS-CXR
│   │   ├── dataset_chestxdet.py    ⬜ cần viết
│   │   └── dataset_mimic.py        ⬜ sau PhysioNet
│   ├── model.py                    ✅ Stage 1 (CLIP)
│   ├── model_stage2.py             ⬜ LLaVA-Med + LoRA + <DET>
│   ├── losses.py                   ✅ L1 + GIoU
│   └── losses_tbc.py               ⬜ TBC loss
├── scripts/
│   ├── train_stage1.py             ✅ hoàn chỉnh
│   ├── train_stage2.py             ⬜ A+B
│   ├── train_stage3.py             ⬜ A+B+C (reasoning)
│   ├── parse_reports.py            ⬜ RadGraph pipeline
│   ├── generate_pseudo.py          ⬜ GroundingDINO
│   ├── eval.py                     ✅ hoàn chỉnh
│   └── visualize_dataset.py        ✅ hoàn chỉnh
└── configs/
    ├── stage1.yaml                 ✅ hoàn chỉnh
    ├── stage2.yaml                 ⬜ cần viết
    └── stage3.yaml                 ⬜ cần viết
```

---

## 7. Tham khảo liên quan

| Paper | Relevance |
|---|---|
| MS-CXR (Bannur et al., 2023) | Dataset gốc, phrase grounding baseline |
| MedRPG (MICCAI 2023) | Prior work trên MS-CXR, target để beat |
| LLaVA-Med (Li et al., 2023) | LLM backbone |
| GroundingDINO (Liu et al., 2023) | Teacher cho pseudo-labels |
| DETR (Carion et al., 2020) | DetectionHead architecture |
| BioViL-T (Bannur et al., 2023) | Medical grounding baseline |
| Cascade RCNN (Cai & Vasconcelos, 2018) | Inspiration cho Region-Aware Refinement |
| RadGraph (Jain et al., 2021) | Report parsing |
