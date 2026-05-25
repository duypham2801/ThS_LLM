# Stage 2 — Kế hoạch chi tiết

**Ngày tạo**: 2026-05-25  
**Baseline Stage 1**: val acc@0.5 = 0.1765, mIoU = 0.267

---

## 1. Tại sao cần Stage 2

Stage 1 (CLIP frozen + DetectionHead 625K params) đạt acc@0.5 = **0.1765**. Bottleneck rõ ràng:

| Vấn đề | Nguyên nhân | Stage 2 fix |
|---|---|---|
| CLIP encoder frozen | Features không adapt với CXR domain | BiomedCLIP + LoRA fine-tune |
| Chỉ dùng phrase ngắn | Không khai thác full report | LLaVA-Med-7B xử lý free-text |
| Chỉ 638 samples | Thiếu data | MIMIC-CXR 200K pairs (không cần box) |
| Không có report supervision | TBC loss chưa dùng | L_tbc = 1 − IoU(B_f, M_a) |

Mục tiêu Stage 2: **val acc@0.5 > 0.50**, gain ≥ 3 points so với supervised-only baseline.

---

## 2. Kiến trúc Stage 2

```
Chest X-ray
    │
    ▼
BiomedCLIP ViT-B/16 (frozen)        ← giữ nguyên từ Stage 1
    │
    ├────────────────────┐
    ▼                    ▼
LLaVA-Med-7B          Image patch features
+ LoRA (rank 16)       [B, 196, 768]
+ token <DET>
    │
    ▼
<DET> hidden state
[B, 4096]
    │
    ▼
DetectionHead (giữ nguyên từ Stage 1)
cross-attn(<DET> query × image patches)
    │
    ▼
pred_box [B, 4]
```

### 2.1 Tại sao BiomedCLIP thay vì CLIP thường

`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` được pretrain trên 15 triệu biomedical image-text pairs (PMC). Với CXR domain, BiomedCLIP cho image features phù hợp hơn CLIP thường ~5-8% trên grounding tasks. Encoder vẫn frozen — chỉ cần swap `clip_model` trong config.

### 2.2 Tại sao LLaVA-Med-7B

- LLaVA-Med fine-tune trên medical VQA → hiểu ngôn ngữ radiology report.
- 7B params đủ để model text "right lower lobe consolidation" và "consolidation" là cùng finding.
- LoRA rank 16 chỉ train ~4M params (~2.7% của 7B) → feasible trên 1 H100.
- `<DET>` token: thêm vào tokenizer, embedding layer resize — hidden state tại vị trí `<DET>` là detection query thay cho CLIP EOS.

### 2.3 Tại sao giữ DetectionHead từ Stage 1

- Architecture đúng, đã validate.
- Load trọng số từ `best.pth` Stage 1 để warm-start — không train từ đầu.
- Chỉ thay input dim: `d_query = 4096` (LLaVA) thay vì `512` (CLIP text).

---

## 3. Dữ liệu

### 3.1 Supervised (có box annotation)

| Dataset | Samples | Box type | Trạng thái |
|---|---|---|---|
| MS-CXR | 638 train | phrase-box | ✅ Đã có |
| ChestX-Det10 | ~3,001 train | finding-box (10 classes) | ⬇️ Cần download |

**Tại sao thêm ChestX-Det10**: MS-CXR chỉ có 638 samples — quá ít để fine-tune LLaVA-Med-7B. ChestX-Det10 thêm 3K samples có bounding box cho 10 loại finding (effusion, pneumonia, nodule...), giúp detection head học được distribution rộng hơn.

**Download ChestX-Det10**:
```bash
# Kaggle dataset: chest-xray-dataset-with-bbox
# hoặc từ paper: https://github.com/Deepwise-AILab/ChestX-Det-Dataset
pip install kaggle
kaggle datasets download -d jwjohnson314/chestxdet10-dataset
```

### 3.2 Semi-supervised (chỉ có report, không có box)

| Dataset | Samples | Trạng thái |
|---|---|---|
| MIMIC-CXR | ~200K report-image pairs | ⚠️ Cần PhysioNet credential |

**Tại sao MIMIC-CXR**: Đây là core contribution — dùng free-text radiology report như supervision tín hiệu thay cho box annotation. Model học rằng "nếu report nói consolidation ở right lower lobe thì box phải nằm trong vùng đó".

**Cách lấy access**: Đăng ký PhysioNet tại https://physionet.org/register/ → hoàn thành CITI training → request access tại https://physionet.org/content/mimic-cxr-jpg/2.0.0/. Thường 1-3 ngày.

### 3.3 Pseudo-boxes cho MIMIC-CXR (E2.1)

Vì MIMIC-CXR không có box annotation, dùng **GroundingDINO** làm teacher model để sinh pseudo-boxes:

```
MIMIC-CXR image + RadGraph finding phrase
    │
    ▼
GroundingDINO (frozen, pretrained)
    │
    ▼
pseudo-box với confidence score
    │
    ▼
Filter: confidence > 0.3
    │
    ▼
pseudo_labels.json
```

**Tại sao GroundingDINO thay vì BiomedParse**: GroundingDINO (Swin-B) cho box prediction trực tiếp từ text prompt, không cần mask post-processing. Faster inference cho 200K images. BiomedParse dùng làm anatomy segmentation (TBC loss) thay thế.

---

## 4. Loss Function

```
L_total = L_supervised + λ1 × L_pseudo + λ2 × L_tbc
```

### 4.1 L_supervised (giống Stage 1)

```
L_supervised = 5 × L_L1 + 2 × L_GIoU
```

Trên MS-CXR + ChestX-Det10 (có ground truth box).

### 4.2 L_pseudo (pseudo-box supervision)

```
L_pseudo = 5 × L_L1 + 2 × L_GIoU
```

Trên MIMIC-CXR với pseudo-boxes từ GroundingDINO. Chỉ áp dụng cho samples có confidence > threshold.

**λ1 = 0.5** (khởi đầu thấp vì pseudo-box noisy, tăng dần theo epoch).

### 4.3 L_tbc — Text-Box Consistency Loss (contribution chính)

```
L_tbc = 1 − IoU(B_f, M_a)
```

- `B_f`: box mà model predict cho finding `f`
- `M_a`: soft anatomy mask của anatomy `a` từ anatomy segmentation model
- Supervision: RadGraph parse report → triple `(finding f, anatomy a, present)` → enforce box phải nằm trong anatomy region

**Pipeline TBC**:
```
Radiology report (MIMIC-CXR)
    │
    ▼
RadGraph parser
    │
    ▼
Triples: (consolidation, right lower lobe, present)
         (effusion, left pleural space, present)
    │
    ▼ (chỉ giữ assertion=present, anatomy≠null)
    │
    ▼
torchxrayvision anatomy segmenter
    │
    ▼
Soft anatomy mask M_a ∈ [0,1]^{H×W}
    │
    ▼
L_tbc = 1 − IoU(pred_box, M_a)
```

**Tại sao soft mask thay vì fixed coordinates**: Anatomy region (right lower lobe, cardiac silhouette...) thay đổi theo từng bệnh nhân — kích thước, tư thế chụp, mức độ bệnh. Soft mask từ segmentation model capture patient-specific anatomy, không bị hardcode tọa độ cố định.

**λ2 = 1.0**.

---

## 5. Các file cần code

```
src/
├── model_stage2.py          # LLaVA-Med-7B + LoRA + <DET> token + DetectionHead
├── losses_tbc.py            # L_tbc + anatomy mask IoU
├── data/
│   ├── dataset_chestxdet.py # ChestX-Det10 DataLoader
│   └── dataset_mimic.py     # MIMIC-CXR DataLoader (report + image)
scripts/
├── parse_reports.py         # RadGraph → triples JSONL
├── generate_pseudo.py       # GroundingDINO → pseudo_labels.json
└── train_stage2.py          # training loop Stage 2
configs/
└── stage2.yaml
```

---

## 6. Thứ tự implement

```
Bước 1: ChestX-Det10 DataLoader          ← không cần access đặc biệt
    │
    ▼
Bước 2: model_stage2.py                  ← LLaVA-Med + LoRA + <DET>
    │
    ▼
Bước 3: train supervised-only với        ← E1.1 trong EXPERIMENT_PLAN
         MS-CXR + ChestX-Det10           ← đo acc@0.5 cải thiện vs Stage 1
    │
    ▼ (song song với PhysioNet request)
    ▼
Bước 4: parse_reports.py                 ← RadGraph pipeline
    │
    ▼
Bước 5: generate_pseudo.py              ← GroundingDINO pseudo-boxes
    │
    ▼
Bước 6: losses_tbc.py                   ← TBC loss
    │
    ▼
Bước 7: train_stage2.py                 ← full semi-supervised
    │
    ▼
Bước 8: Ablations                       ← Block 3 trong EXPERIMENT_PLAN
```

---

## 7. Kill-tests (từ EXPERIMENT_PLAN)

Dừng và điều chỉnh nếu:

| Điều kiện | Hành động |
|---|---|
| Stage 2 full < Stage 1 baseline | Debug pseudo-label quality, giảm λ1 |
| Stage 2 full < GroundingDINO+pseudo 2 points | TBC không contribute, bỏ claim TBC, reframe |
| TBC-only ≈ Full (ablation) | Mean-teacher là key, không phải TBC |
| Train loss không giảm sau 5 epoch | Kiểm tra LR, LoRA rank, gradient flow |

---

## 8. Checkpoint và timeline ước tính

| Bước | Thời gian | Output |
|---|---|---|
| ChestX-Det10 download + DataLoader | 0.5 ngày | `dataset_chestxdet.py` |
| model_stage2.py + smoke test | 1 ngày | `model_stage2.py` |
| Supervised E1.1 (MS-CXR + ChestXDet) | 1 ngày | checkpoint + acc@0.5 |
| parse_reports.py (RadGraph) | 1 ngày | `radgraph_triples.jsonl` |
| generate_pseudo.py | 1-2 ngày | `pseudo_labels.json` |
| losses_tbc.py | 0.5 ngày | `losses_tbc.py` |
| train_stage2.py full | 3-5 ngày | best checkpoint |
| Ablations | 2 ngày | ablation table |
| **Tổng** | **~10-12 ngày** | |
