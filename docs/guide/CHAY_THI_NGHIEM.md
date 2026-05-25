# Hướng dẫn Chạy Thí nghiệm — MedGroundDet

**Dự án**: MedGroundDet — Semi-supervised Medical Grounded Detection  
**Hardware**: 1× H100 94GB  
**Venue mục tiêu**: MIDL 2027 / MICCAI 2027

> **Quy tắc vàng**: Phải đi đúng thứ tự. Không skip sang bước sau khi kill-test chưa pass. Baseline quá mạnh là thông tin quý—pivot sớm hơn là tốt hơn.

---

## Tổng quan thứ tự

```
1. Chuẩn bị môi trường
2. Tải datasets
3. Chạy parser report (RadGraph / CheXbert)
4. Chuẩn bị supervised detection datasets
5. Train baseline GroundingDINO
6. Tạo pseudo-labels
7. So sánh baseline  ← KILL-TEST
8. Nếu pass → Train MedGroundDet
```

---

## Bước 1 — Chuẩn bị môi trường

### 1.1 Cài uv (nếu chưa có)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env   # hoặc restart shell
```

### 1.2 Tạo project và môi trường Python

```bash
uv init medgrounddet
cd medgrounddet

# Tạo venv với Python 3.10
uv venv --python 3.10
source .venv/bin/activate
```

### 1.3 Cài dependencies

```bash
# PyTorch + CUDA (chỉ định index URL cho CUDA 12.1)
uv pip install torch==2.1.0 torchvision==0.16.0 \
  --index-url https://download.pytorch.org/whl/cu121

# Core deps — một lệnh
uv pip install \
  transformers==4.40.0 \
  peft \
  accelerate \
  bitsandbytes \
  pycocoevalcap \
  pycocotools \
  radgraph \
  huggingface_hub \
  datasets \
  wandb \
  scipy \
  einops \
  timm
```

Hoặc dùng `pyproject.toml` để lock dependencies:

```toml
# pyproject.toml
[project]
name = "medgrounddet"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "torch==2.1.0",
    "torchvision==0.16.0",
    "transformers==4.40.0",
    "peft",
    "accelerate",
    "bitsandbytes",
    "pycocoevalcap",
    "pycocotools",
    "radgraph",
    "huggingface_hub",
    "datasets",
    "wandb",
    "scipy",
    "einops",
    "timm",
]

[[tool.uv.index]]
name = "pytorch-cu121"
url = "https://download.pytorch.org/whl/cu121"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu121" }]
torchvision = [{ index = "pytorch-cu121" }]
```

```bash
uv sync   # install từ pyproject.toml + tạo uv.lock
```

### 1.4 Cài thêm package theo từng bước (khi cần)

```bash
# Cài thêm không cần activate venv
uv pip install torchxrayvision   # anatomy segmentation (Bước 4)
uv pip install chexbert-mimic    # CheXbert parser (Bước 3)

# Hoặc thêm vào pyproject.toml rồi sync lại
uv add torchxrayvision
uv sync
```

### 1.5 Cấu trúc thư mục

```
ThS/
├── data/                         # datasets dùng chung
│   ├── mimic_cxr/
│   ├── ms_cxr/
│   ├── chestxdet/
│   ├── rsna_pneumonia/
│   ├── vindr_cxr/
│   ├── object_cxr/
│   └── jsrt/
├── shared/                       # outputs dùng chung giữa các project
│   ├── parsers/                  # RadGraph/CheXbert outputs
│   ├── anatomy_masks/            # predicted anatomy masks
│   └── pseudo_labels/            # generated pseudo-boxes
├── scripts/                      # data prep & eval dùng chung
│   └── setup.sh
└── project/
    ├── grounding_dino_ft/        # Baseline GroundingDINO fine-tuned
    │   ├── scripts/
    │   ├── configs/
    │   ├── outputs/              # checkpoints, results
    │   └── logs/
    ├── grounding_dino_pseudo/    # GroundingDINO + pseudo-labels
    │   ├── scripts/
    │   ├── configs/
    │   ├── outputs/
    │   └── logs/
    ├── biomedparse_ft/           # BiomedParse fine-tuned
    │   ├── scripts/
    │   ├── configs/
    │   ├── outputs/
    │   └── logs/
    └── medgrounddet/             # Full MedGroundDet model
        ├── scripts/
        ├── configs/
        ├── outputs/
        └── logs/
```

```bash
mkdir -p data/{mimic_cxr,ms_cxr,chestxdet,rsna_pneumonia,vindr_cxr,object_cxr,jsrt}
mkdir -p shared/{parsers,anatomy_masks,pseudo_labels}
```

### 1.6 Weights & Biases

```bash
wandb login
# Project name: medgrounddet-thesis
```

---

## Bước 2 — Tải datasets

### 2.1 MIMIC-CXR-JPG (chính)

Yêu cầu PhysioNet credentials (CITI training bắt buộc).

```bash
# Sau khi được cấp quyền trên physionet.org:
wget -r -N -c -np \
  --user YOUR_PHYSIONET_USERNAME \
  --ask-password \
  https://physionet.org/files/mimic-cxr-jpg/2.0.0/ \
  -P data/mimic_cxr/

# Chỉ lấy reports và metadata trước (ảnh ~200GB)
# Reports nằm ở: mimic-cxr/2.0.0/files/p*/s*.txt
```

**Pilot nhanh (3-5 ngày)**: Chỉ lấy 50k report-image pairs để test pipeline trước khi chạy full.

```python
# scripts/sample_mimic.py
import pandas as pd, random
meta = pd.read_csv('data/mimic_cxr/mimic-cxr-2.0.0-metadata.csv')
sample = meta.sample(50000, random_state=42)
sample.to_csv('data/mimic_cxr/mimic_50k_sample.csv', index=False)
```

### 2.2 MS-CXR (phrase grounding — metric chính)

```bash
# Hugging Face
from datasets import load_dataset
ds = load_dataset("microsoft/ms-cxr", "ms_cxr_t")
ds.save_to_disk("data/ms_cxr/")
```

Format: `{ "image": ..., "phrase": "right lower lobe consolidation", "bbox": [x,y,w,h] }`

### 2.3 ChestX-Det10 (detection train/eval)

```bash
# Từ trang chủ hoặc Hugging Face
wget https://zenodo.org/record/7053861/files/ChestX-Det.zip
unzip ChestX-Det.zip -d data/chestxdet/
# 10 classes: effusion, atelectasis, pneumonia, pneumothorax...
```

### 2.4 RSNA Pneumonia

```bash
# Kaggle CLI
kaggle competitions download -c rsna-pneumonia-detection-challenge
mv rsna-pneumonia-detection-challenge.zip data/rsna_pneumonia/
cd data/rsna_pneumonia && unzip *.zip
```

### 2.5 VinDr-CXR

```bash
# PhysioNet (cần approval riêng)
# 18,000 ảnh, 14 findings, bounding boxes
# https://physionet.org/content/vindr-cxr/1.0.0/
```

### 2.6 Object-CXR (out-of-domain eval)

```bash
wget https://academictorrents.com/...  # hoặc từ GitHub repo chính thức
# Foreign object detection: bóng, pacemaker, catheter
```

### 2.7 JSRT (anatomy validation)

```bash
# http://db.jsrt.or.jp/eng.php — free registration
# Lung/heart/clavicle masks để validate anatomy prior
```

### 2.8 Kiểm tra sanity

```python
# scripts/check_datasets.py
import os
datasets = {
    'mimic_cxr':     ('data/mimic_cxr', 50000),
    'ms_cxr':        ('data/ms_cxr', 1000),
    'chestxdet':     ('data/chestxdet', 3000),
    'rsna_pneumonia':('data/rsna_pneumonia', 25000),
}
for name, (path, expected) in datasets.items():
    n = len(os.listdir(path))
    status = "OK" if n >= expected else f"WARN: only {n}"
    print(f"{name}: {status}")
```

---

## Bước 3 — Chạy parser report (RadGraph / CheXbert)

Đây là bước quyết định strategy cho toàn bộ semi-supervised pipeline.

### 3.1 RadGraph — fine-grained triples

```bash
uv add radgraph

# Inference trên MIMIC-CXR reports
python scripts/run_radgraph.py \
  --report_dir data/mimic_cxr/reports/ \
  --output shared/parsers/radgraph_triples.jsonl \
  --batch_size 32
```

```python
# scripts/run_radgraph.py
from radgraph import RadGraph
import json, glob, tqdm

model = RadGraph(reward_level="partial")
report_files = glob.glob("data/mimic_cxr/reports/**/*.txt", recursive=True)

with open("shared/parsers/radgraph_triples.jsonl", "w") as f:
    for path in tqdm.tqdm(report_files):
        text = open(path).read().strip()
        if not text:
            continue
        result = model(text)
        # Trích triple: (finding, location, assertion)
        triples = extract_triples(result)
        f.write(json.dumps({"file": path, "triples": triples}) + "\n")
```

Cấu trúc triple output:
```json
{
  "file": "p10/s12345.txt",
  "triples": [
    {"finding": "consolidation", "location": "right lower lobe", "assertion": "present"},
    {"finding": "pleural effusion", "location": "left pleural space", "assertion": "absent"},
    {"finding": "cardiomegaly", "location": "cardiac silhouette", "assertion": "present"}
  ]
}
```

### 3.2 CheXbert — 14-class labels (fallback / bổ sung)

```bash
uv add chexbert-mimic

python scripts/run_chexbert.py \
  --report_dir data/mimic_cxr/reports/ \
  --output shared/parsers/chexbert_labels.jsonl
```

CheXbert cho 14 binary labels: Atelectasis, Cardiomegaly, Consolidation, Edema, Enlarged Cardiomediastinum, Fracture, Lung Lesion, Lung Opacity, Pleural Effusion, Pleural Other, Pneumonia, Pneumothorax, Support Devices, No Finding.

### 3.3 Manual audit (QUAN TRỌNG — E0.3)

Annotate thủ công **200 reports** để đo precision của RadGraph.

```python
# Tạo audit sample
import random, json
triples = [json.loads(l) for l in open("shared/parsers/radgraph_triples.jsonl")]
sample = random.sample(triples, 200)
# Xuất ra CSV để review thủ công
import pandas as pd
rows = []
for item in sample:
    for t in item['triples']:
        rows.append({"file": item['file'], **t, "correct": ""})
pd.DataFrame(rows).to_csv("shared/parsers/audit_200.csv", index=False)
```

Mở `audit_200.csv`, điền cột `correct` (True/False) bằng tay. Mất ~1 ngày.

### 3.4 Kill-test #1 — Parser precision

```python
import pandas as pd
df = pd.read_csv("shared/parsers/audit_200.csv")
precision = df['correct'].mean()
print(f"RadGraph precision: {precision:.1%}")

if precision < 0.80:
    print("⚠️  KILL-TEST FAIL: RadGraph precision < 80%")
    print("   → Chuyển strategy: dùng CheXbert 14-class labels thay vì RadGraph triples")
    print("   → Text-box consistency loss sẽ dùng 14 anatomy priors (lung zones) thay vì fine-grained locations")
else:
    print("✅ RadGraph precision đạt — tiếp tục dùng fine-grained triples")
```

**Nếu fail**: Chuyển sang CheXbert labels + coarse lung-zone anatomy masks. Ghi lại quyết định này vào `refine-logs/EXPERIMENT_TRACKER.md`.

---

## Bước 4 — Chuẩn bị supervised detection datasets

### 4.1 Convert về COCO format thống nhất

Tất cả datasets phải về chung một format để dễ train và eval.

```python
# scripts/convert_to_coco.py

# MS-CXR → COCO
def convert_ms_cxr(split="train"):
    # phrase-box pairs → COCO annotations
    # category: dùng phrase cluster (từ CheXbert labels)
    ...

# ChestX-Det10 → COCO
def convert_chestxdet(split="train"):
    # 10 classes, bounding boxes
    # Output: data/chestxdet/coco_{split}.json
    ...

# RSNA → COCO
def convert_rsna(split="train"):
    # single class: Pneumonia
    # Output: data/rsna_pneumonia/coco_{split}.json
    ...
```

### 4.2 Anatomy segmentation — JSRT validation

```bash
# Dùng pretrained anatomy segmentation (CheXNet / TorchXRayVision)
uv add torchxrayvision

python scripts/gen_anatomy_masks.py \
  --image_dir data/mimic_cxr/images/ \
  --output_dir shared/anatomy_masks/ \
  --model densenet  # pretrained trên JSRT/ChestX-ray14
```

```python
# scripts/gen_anatomy_masks.py
import torchxrayvision as xrv
import torch, cv2, numpy as np
from pathlib import Path

seg_model = xrv.models.ResNet(weights="resnet50-res512-all").eval()

def get_anatomy_masks(image_path):
    img = xrv.utils.img_to_arr(str(image_path))
    img = xrv.datasets.normalize(img, 255)
    img = torch.from_numpy(img).float().unsqueeze(0)
    with torch.no_grad():
        pred = seg_model(img)
    # Returns masks cho: left_lung, right_lung, cardiac_silhouette, ...
    return pred
```

**Validate trên JSRT**: So sánh predicted masks với JSRT ground truth masks.

```bash
python scripts/eval_anatomy_jsrt.py
# Kỳ vọng: Dice > 0.85 cho lung, Dice > 0.75 cho heart
```

Nếu Dice thấp: dùng coarse heuristic lung-zone boxes thay vì predicted masks.

### 4.3 Filter triples có thể localize

```python
# Chỉ giữ triples thỏa mãn:
LOCALIZABLE_FINDINGS = {
    "consolidation", "effusion", "pneumothorax", "cardiomegaly",
    "edema", "atelectasis", "nodule", "mass", "pneumonia", "opacity"
}
ANATOMICAL_LOCATIONS = {
    "right lower lobe", "left lower lobe", "right upper lobe",
    "left upper lobe", "right middle lobe", "cardiac silhouette",
    "left pleural space", "right pleural space", "bilateral"
}

def filter_triples(triples):
    return [t for t in triples
            if t['assertion'] == 'present'
            and t['finding'] in LOCALIZABLE_FINDINGS
            and t['location'] in ANATOMICAL_LOCATIONS]
```

---

## Bước 5 — Train baseline GroundingDINO (E0.5)

Đây là baseline chính cần beat.

### 5.1 Cài GroundingDINO

```bash
git clone https://github.com/IDEA-Research/GroundingDINO.git
cd GroundingDINO
uv pip install -e .

# Download pretrained weights
wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth \
  -P project/grounding_dino_ft/outputs/checkpoints/
```

### 5.2 Fine-tune trên MS-CXR + ChestX-Det

```bash
# project/grounding_dino_ft/configs/grounding_dino_cxr.yaml
python project/grounding_dino_ft/scripts/train_gdino.py \
  --config project/grounding_dino_ft/configs/grounding_dino_cxr.yaml \
  --pretrained project/grounding_dino_ft/outputs/checkpoints/groundingdino_swint_ogc.pth \
  --train_data data/ms_cxr/coco_train.json data/chestxdet/coco_train.json \
  --output_dir project/grounding_dino_ft/outputs/checkpoints/gdino_cxr_ft/ \
  --epochs 20 \
  --batch_size 8 \
  --lr 1e-5 \
  --wandb_project medgrounddet-thesis \
  --wandb_run gdino_baseline
```

Thời gian ước tính: ~4-6 giờ trên H100.

### 5.3 Eval baseline B1

```bash
python project/grounding_dino_ft/scripts/eval_detection.py \
  --model gdino \
  --checkpoint project/grounding_dino_ft/outputs/checkpoints/gdino_cxr_ft/best.pth \
  --datasets ms_cxr chestxdet rsna_pneumonia \
  --output project/grounding_dino_ft/outputs/results/baseline_B1_gdino_ft.json
```

Ghi kết quả vào `refine-logs/EXPERIMENT_TRACKER.md`:

| Model | MS-CXR mIoU | ChestX-Det mAP@50 | RSNA mAP@50 |
|---|---:|---:|---:|
| GroundingDINO-FT (B1) | ? | ? | ? |

---

## Bước 6 — Tạo pseudo-labels (E0.6 / E2.1)

### 6.1 Dùng BiomedParse làm teacher

```bash
# Clone BiomedParse
git clone https://github.com/microsoft/BiomedParse.git
cd BiomedParse && uv pip install -e .
# Download checkpoint từ HuggingFace

python project/grounding_dino_pseudo/scripts/gen_pseudo_labels.py \
  --teacher biomedparse \
  --image_dir data/mimic_cxr/images/ \
  --triple_file shared/parsers/radgraph_triples_filtered.jsonl \
  --output shared/pseudo_labels/biomedparse_boxes.jsonl \
  --confidence_threshold 0.5
```

### 6.2 Dùng GroundingDINO-FT làm teacher (alternative)

```bash
python project/grounding_dino_pseudo/scripts/gen_pseudo_labels.py \
  --teacher gdino \
  --checkpoint project/grounding_dino_ft/outputs/checkpoints/gdino_cxr_ft/best.pth \
  --image_dir data/mimic_cxr/images/ \
  --triple_file shared/parsers/radgraph_triples_filtered.jsonl \
  --output shared/pseudo_labels/gdino_boxes.jsonl \
  --confidence_threshold 0.4
```

### 6.3 Lọc pseudo-labels chất lượng cao

```python
# scripts/filter_pseudo_labels.py
# Chỉ giữ pseudo-boxes:
# 1. confidence > threshold
# 2. box overlap với anatomy mask > 0.3 (basic sanity check)
# 3. box area không quá nhỏ (< 1% image area) hoặc quá lớn (> 70%)

def filter_pseudo_boxes(boxes, anatomy_masks, img_size):
    valid = []
    for box in boxes:
        if box['confidence'] < 0.4:
            continue
        area_ratio = box_area(box) / (img_size[0] * img_size[1])
        if not (0.01 < area_ratio < 0.70):
            continue
        anatomy = anatomy_masks.get(box['location'])
        if anatomy is not None and iou(box, anatomy) < 0.1:
            continue  # box không overlap anatomy gì cả
        valid.append(box)
    return valid
```

### 6.4 Statistics pseudo-labels

```bash
python scripts/analyze_pseudo_labels.py \
  --input shared/pseudo_labels/biomedparse_boxes.jsonl
# In ra: số lượng boxes, phân phối classes, avg confidence, coverage
```

---

## Bước 7 — So sánh baseline và KILL-TEST

### 7.1 Train baseline B2 — GroundingDINO + pseudo-labels

```bash
python project/grounding_dino_pseudo/scripts/train_gdino.py \
  --config project/grounding_dino_pseudo/configs/grounding_dino_cxr.yaml \
  --pretrained project/grounding_dino_ft/outputs/checkpoints/groundingdino_swint_ogc.pth \
  --train_data data/ms_cxr/coco_train.json data/chestxdet/coco_train.json \
  --pseudo_labels shared/pseudo_labels/biomedparse_boxes.jsonl \
  --output_dir project/grounding_dino_pseudo/outputs/checkpoints/gdino_pseudo/ \
  --epochs 20 \
  --wandb_run gdino_pseudo
```

### 7.2 Train baseline B3 — BiomedParse fine-tuned

```bash
python project/biomedparse_ft/scripts/train_biomedparse.py \
  --train_data data/ms_cxr/ data/chestxdet/ \
  --output_dir project/biomedparse_ft/outputs/checkpoints/biomedparse_ft/ \
  --epochs 10 \
  --wandb_run biomedparse_ft
```

### 7.3 Compile bảng kết quả

```bash
python scripts/eval_all_baselines.py \
  --checkpoints \
    gdino_ft:project/grounding_dino_ft/outputs/checkpoints/gdino_cxr_ft/best.pth \
    gdino_pseudo:project/grounding_dino_pseudo/outputs/checkpoints/gdino_pseudo/best.pth \
    biomedparse_ft:project/biomedparse_ft/outputs/checkpoints/biomedparse_ft/best.pth \
  --datasets ms_cxr chestxdet rsna_pneumonia object_cxr \
  --output project/grounding_dino_ft/outputs/results/baseline_comparison.json
```

Bảng kết quả mong đợi:

| Model | MS-CXR mIoU | ChestX-Det mAP@50 | RSNA mAP@50 | Ghi chú |
|---|---:|---:|---:|---|
| B1: GroundingDINO-FT | ? | ? | ? | supervised-only |
| B2: GroundingDINO + pseudo | ? | ? | ? | simple SSL |
| B3: BiomedParse-FT | ? | ? | ? | strong baseline |

### 7.4 KILL-TEST — Ra quyết định

```python
# scripts/kill_test.py
import json

results = json.load(open("project/grounding_dino_ft/outputs/results/baseline_comparison.json"))

B1_mIoU = results["gdino_ft"]["ms_cxr"]["mIoU"]
B2_mIoU = results["gdino_pseudo"]["ms_cxr"]["mIoU"]
B3_mAP  = results["biomedparse_ft"]["chestxdet"]["mAP50"]

expected_full_gain = 3.0  # điểm mIoU / mAP

print("=== KILL-TEST EVALUATION ===")
print(f"B1 (GroundingDINO-FT):       mIoU = {B1_mIoU:.1f}")
print(f"B2 (GroundingDINO + pseudo): mIoU = {B2_mIoU:.1f}")
print(f"B3 (BiomedParse-FT):         mAP  = {B3_mAP:.1f}")

gap_B1_B2 = B2_mIoU - B1_mIoU
print(f"\nGain B2 vs B1: {gap_B1_B2:+.1f} mIoU")

if gap_B1_B2 > expected_full_gain:
    print("\n⚠️  KILL-TEST WARN: Pseudo-labels alone already give big gain.")
    print("   → Full model với TBC phải beat B2 ít nhất 2 điểm thêm nữa.")
    print("   → Cân nhắc: pivot framing về 'efficient semi-supervised' thay vì TBC contribution.")
else:
    print(f"\n✅ Room for MedGroundDet: cần beat B2 ít nhất +{expected_full_gain:.0f} mIoU")
    print("   → Proceed to Bước 8: Train MedGroundDet")
```

**Nguyên tắc ra quyết định**:

| Tình huống | Hành động |
|---|---|
| B2 >> B1 + 5 điểm | Pivot: TBC contribution yếu, tập trung vào framing "semi-supervised recipe" |
| B3 >> B1 + 5 điểm | Phải chứng minh open clinical query / reasoning, không chỉ mAP |
| RadGraph precision < 80% | Chuyển CheXbert labels (đã kiểm tra ở Bước 3) |
| Tất cả baselines gần nhau | Tốt — full model có cơ hội chứng minh giá trị |

---

## Bước 8 — Train MedGroundDet (sau khi pass kill-test)

### 8.1 Chuẩn bị LLaVA-Med

```bash
# Download LLaVA-Med-7B từ HuggingFace
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="microsoft/llava-med-v1.5-mistral-7b",
    local_dir="project/medgrounddet/outputs/checkpoints/llava_med_7b/"
)
```

### 8.2 Stage 1 — Supervised warm-up (E1.1)

Thêm `<DET>` token và detection head, train trên MS-CXR + ChestX-Det.

```bash
python project/medgrounddet/scripts/train_medgrounddet.py \
  --stage supervised \
  --backbone project/medgrounddet/outputs/checkpoints/llava_med_7b/ \
  --lora_rank 16 \
  --train_data data/ms_cxr/coco_train.json data/chestxdet/coco_train.json \
  --output_dir project/medgrounddet/outputs/checkpoints/medgrounddet_supervised/ \
  --epochs 5 \
  --batch_size 4 \
  --lr 2e-5 \
  --wandb_run medgrounddet_supervised
```

**Eval supervised-only** (E1.2):

```bash
python project/medgrounddet/scripts/eval_detection.py \
  --model medgrounddet \
  --checkpoint project/medgrounddet/outputs/checkpoints/medgrounddet_supervised/best.pth \
  --datasets ms_cxr chestxdet rsna_pneumonia object_cxr \
  --output project/medgrounddet/outputs/results/medgrounddet_supervised_eval.json
```

### 8.3 Stage 2 — Semi-supervised training (E2.2)

```bash
python project/medgrounddet/scripts/train_medgrounddet.py \
  --stage semi_supervised \
  --init_checkpoint project/medgrounddet/outputs/checkpoints/medgrounddet_supervised/best.pth \
  --supervised_data data/ms_cxr/coco_train.json data/chestxdet/coco_train.json \
  --unlabeled_data data/mimic_cxr/mimic_50k_sample.csv \
  --pseudo_labels shared/pseudo_labels/biomedparse_boxes.jsonl \
  --triple_file shared/parsers/radgraph_triples_filtered.jsonl \
  --anatomy_masks shared/anatomy_masks/ \
  --lambda1 0.5 \        # weight cho pseudo-label loss
  --lambda2 0.3 \        # weight cho text-box consistency loss
  --output_dir project/medgrounddet/outputs/checkpoints/medgrounddet_full/ \
  --epochs 10 \
  --batch_size 4 \
  --wandb_run medgrounddet_full
```

Training loss bao gồm:
```
L_total = L_supervised + λ1 * L_pseudo + λ2 * L_text_box_consistency
```

`L_text_box_consistency = 1 - IoU(predicted_box, anatomy_mask)`

### 8.4 Eval full model (E2.3)

```bash
python scripts/eval_all_models.py \
  --models \
    gdino_ft:project/grounding_dino_ft/outputs/checkpoints/gdino_cxr_ft/best.pth \
    gdino_pseudo:project/grounding_dino_pseudo/outputs/checkpoints/gdino_pseudo/best.pth \
    biomedparse_ft:project/biomedparse_ft/outputs/checkpoints/biomedparse_ft/best.pth \
    medgrounddet_supervised:project/medgrounddet/outputs/checkpoints/medgrounddet_supervised/best.pth \
    medgrounddet_full:project/medgrounddet/outputs/checkpoints/medgrounddet_full/best.pth \
  --datasets ms_cxr chestxdet rsna_pneumonia object_cxr vindr_cxr \
  --output project/medgrounddet/outputs/results/full_comparison.json
```

### 8.5 Điều kiện thành công

```python
# scripts/check_success.py
results = json.load(open("project/medgrounddet/outputs/results/full_comparison.json"))

full_mIoU = results["medgrounddet_full"]["ms_cxr"]["mIoU"]
sup_mIoU  = results["medgrounddet_supervised"]["ms_cxr"]["mIoU"]
B2_mIoU   = results["gdino_pseudo"]["ms_cxr"]["mIoU"]

print("=== SUCCESS CHECK ===")
gain_vs_supervised = full_mIoU - sup_mIoU
gain_vs_B2         = full_mIoU - B2_mIoU

print(f"Full vs supervised-only: {gain_vs_supervised:+.1f} mIoU")
print(f"Full vs GroundingDINO+pseudo: {gain_vs_B2:+.1f} mIoU")

if gain_vs_supervised >= 3.0 and gain_vs_B2 >= 2.0:
    print("\n✅ SUCCESS: Contribution sống — tiếp tục ablations")
elif gain_vs_supervised >= 3.0:
    print("\n⚠️  PARTIAL: Beat supervised, không beat simple SSL")
    print("   → TBC contribution cần clarification")
else:
    print("\n❌ Chưa đủ mạnh — kiểm tra pseudo-label quality / loss weight")
```

---

## Sau khi pass — Ablations bắt buộc

Trước khi viết paper, phải có đủ 6 model này trong bảng:

| # | Model | Mục đích |
|---|---|---|
| 1 | supervised-only | denominator |
| 2 | mean-teacher only | tách SSL signal |
| 3 | TBC only | tách text-box consistency |
| 4 | mean-teacher + TBC (full) | full contribution |
| 5 | GroundingDINO + pseudo-labels | simple SSL baseline |
| 6 | BiomedParse-FT | strong pretrained baseline |

Chi tiết xem `refine-logs/EXPERIMENT_PLAN.md` → Block 3.

---

## Checklist tổng

- [ ] Bước 1: Môi trường Python, thư mục, WandB
- [ ] Bước 2: MIMIC-CXR (50k pilot), MS-CXR, ChestX-Det, RSNA
- [ ] Bước 3: RadGraph triples + manual audit 200 reports → precision ≥ 80%?
- [ ] Bước 4: Convert COCO format + anatomy masks + filter triples
- [ ] Bước 5: Train GroundingDINO-FT (B1) + eval
- [ ] Bước 6: Tạo pseudo-labels (BiomedParse teacher)
- [ ] Bước 7: Train B2/B3 + so sánh + ra quyết định kill-test
- [ ] Bước 8 (nếu pass): Stage 1 supervised → Stage 2 semi-supervised → eval

---

## Ghi chú kết quả

Ghi mọi quyết định quan trọng vào:
- `refine-logs/EXPERIMENT_TRACKER.md` — kết quả số liệu từng experiment
- `refine-logs/EXPERIMENT_PLAN.md` — decision tree + pivot notes

Không train bước tiếp khi chưa ghi kết quả bước trước.
