# MedGroundDet

Semi-supervised medical grounded detection via radiology report supervision.  
Master's thesis project — chest X-ray phrase grounding with bounding box prediction.

## Setup

**Requirements**: Python 3.10+, CUDA 12.1, 1× H100 (94GB).

```bash
# 1. Clone
git clone <repo-url>
cd ThS

# 2. Install uv
curl -Lsf https://astral.sh/uv/install.sh | sh

# 3. Create venv + install dependencies
uv venv --python 3.10
source .venv/bin/activate
uv pip install -r pyproject.toml \
  --extra-index-url https://download.pytorch.org/whl/cu121
```

## Data

### MS-CXR (phrase grounding, required for Stage 1)

Download from [MedRPG Google Drive](https://github.com/eraserNut/MedRPG):

```bash
mkdir -p data/MS_CXR
# Download MS_CXR_train.pth, MS_CXR_val.pth, MS_CXR_test.pth → data/MS_CXR/
# Download images zip → extract to data/MS_CXR/MS_CXR/files/
```

See `data/MS_CXR/README.md` for full details.

### ChestX-Det (multi-class detection, required for Stage 2)

Download and preprocess once:

```bash
python scripts/download_chestxdet.py --out data/chestxdet
# Downloads from HuggingFace natealberti/ChestX-Det
# Saves JPEG images + JSONL annotations locally (~1.5GB)
```

### MIMIC-CXR (semi-supervised, required for Stage 2 TBC loss)

Requires [PhysioNet credentialed access](https://physionet.org/content/mimic-cxr-jpg/2.0.0/).

```bash
wget -r -N -c -np --user <username> --ask-password \
  https://physionet.org/files/mimic-cxr-jpg/2.0.0/
```

## Training

### Stage 1 — Supervised warm-up (MS-CXR, CLIP backbone)

```bash
python project/medgrounddet/scripts/train_stage1.py \
  --config project/medgrounddet/configs/stage1.yaml \
  --no-wandb
```

With W&B logging:

```bash
wandb login
python project/medgrounddet/scripts/train_stage1.py \
  --config project/medgrounddet/configs/stage1.yaml
```

Resume from checkpoint:

```bash
python project/medgrounddet/scripts/train_stage1.py \
  --config project/medgrounddet/configs/stage1.yaml \
  --resume project/medgrounddet/outputs/checkpoints/stage1/best.pth
```

### Stage 2 — Semi-supervised with TBC loss

*In progress.*

## Evaluation

```bash
python project/medgrounddet/scripts/eval.py \
  --checkpoint project/medgrounddet/outputs/checkpoints/stage1/best.pth \
  --split test
```

Save per-sample predictions:

```bash
python project/medgrounddet/scripts/eval.py \
  --checkpoint project/medgrounddet/outputs/checkpoints/stage1/best.pth \
  --split test \
  --save-preds
```

## Visualize dataset

```bash
python project/medgrounddet/scripts/visualize_dataset.py
# → project/medgrounddet/outputs/dataset_viz.png
```

## Project structure

```
ThS/
├── data/                        # datasets (gitignored)
│   ├── MS_CXR/
│   ├── chestxdet/
│   └── mimic_cxr/
├── project/medgrounddet/
│   ├── src/
│   │   ├── data/
│   │   │   ├── dataset.py       # MS-CXR DataLoader
│   │   │   └── dataset_chestxdet.py
│   │   ├── model.py             # CLIP + DetectionHead (Stage 1)
│   │   └── losses.py            # L1 + GIoU
│   ├── scripts/
│   │   ├── train_stage1.py
│   │   ├── eval.py
│   │   └── visualize_dataset.py
│   ├── configs/
│   │   └── stage1.yaml
│   └── outputs/                 # checkpoints, preds (gitignored)
├── scripts/
│   └── download_chestxdet.py    # one-time data prep
├── docs/
│   ├── FULL_RESEARCH_PLAN.md
│   └── STAGE2_PLAN.md
├── pyproject.toml
└── uv.lock
```

## Results

| Model | Val acc@0.5 | Val mIoU |
|---|---|---|
| Stage 1 — CLIP frozen baseline | 0.1765 | 0.267 |
| Stage 2 — LLaVA-Med + TBC loss | WIP | WIP |
| Stage 3 — + Region-Aware Refinement | WIP | WIP |

## Notes

- Single GPU only (`cuda:0`). DataParallel/DDP causes NCCL errors with frozen CLIP params.
- `numpy<2.0` required for compatibility with `torch==2.1.0`.
