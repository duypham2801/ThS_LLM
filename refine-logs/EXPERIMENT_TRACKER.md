# Tracker Thí nghiệm — MedGroundDet

Dùng file này để cập nhật kết quả từng experiment.

| Exp ID | Tên | Trạng thái | MS-CXR mIoU | ChestX-Det mAP@50 | RSNA FROC/mAP | Ghi chú |
|---|---|---|---:|---:|---:|---|
| E0.1 | Download + preprocess data | pending | — | — | — | |
| E0.2 | RadGraph parsing | pending | — | — | — | |
| E0.3 | Manual parser audit | pending | — | — | — | Kill-test: cần precision > 85% |
| E0.4 | Anatomy segmentation | pending | — | — | — | Validate trên JSRT |
| E0.5 | B1: GroundingDINO-FT | pending | — | — | — | Baseline supervised |
| E0.6 | B2: GroundingDINO + pseudo-labels | pending | — | — | — | Baseline nguy hiểm nhất |
| E0.7 | B3: BiomedParse-FT | pending | — | — | — | Teacher/baseline ceiling |
| E1.1 | B4: MedGroundDet supervised-only | pending | — | — | — | Denominator chính |
| E2.1 | Pseudo-box generation | pending | — | — | — | BiomedParse/GroundingDINO teacher |
| E2.2 | Full MedGroundDet semi-supervised | pending | — | — | — | Main experiment |
| E2.3 | Full evaluation | pending | — | — | — | |
| E3.1 | Ablation: mean-teacher only | pending | — | — | — | Kiểm tra SSL thường |
| E3.2 | Ablation: TBC only | pending | — | — | — | Kiểm tra text-box consistency |
| E3.3 | λ2 sweep | pending | — | — | — | λ2 ∈ {0.1, 0.3, 0.5, 1.0} |
| E3.4 | GT anatomy vs predicted anatomy | pending | — | — | — | Anatomy prior quality |
| E3.5 | Parser noise robustness | pending | — | — | — | Corrupt 10/20/30% triples |
| E3.6 | Supervised data scaling | pending | — | — | — | 10/25/50/100% labels |
| E3.7 | LoRA rank sweep | pending | — | — | — | frozen / LoRA-16 / LoRA-64 |
| E4.1 | VinDr-CXR zero-shot | pending | — | — | — | Cross-dataset Việt Nam |
| E4.2 | DeepLesion CT optional | pending | — | — | — | Cross-modality |
| E5.1 | 3-seed final runs | pending | — | — | — | Mean ± std |
| E5.2 | MS-CXR 5-fold CV | pending | — | — | — | Vì MS-CXR nhỏ |
| E5.3 | Compile tables + figures | pending | — | — | — | Paper/thesis figures |

---

# Quy tắc cập nhật

- Chỉ chuyển `pending` → `running` khi experiment thật sự bắt đầu.
- Chỉ chuyển `running` → `done` khi có metric đầy đủ.
- Nếu experiment fail, ghi `failed` và mô tả lý do ở cột ghi chú.
- Với các run chính, luôn ghi seed, checkpoint path, dataset split và commit/hash nếu có code repo.

---

# Kill-test summary

Cập nhật sau Block 0:

| Kill-test | Điều kiện pass | Kết quả | Quyết định |
|---|---|---|---|
| RadGraph precision | > 85% tốt, 80-85% chấp nhận, <80% fail | TBD | TBD |
| GroundingDINO+pseudo vs full expectation | Nếu baseline quá gần full, phải pivot | TBD | TBD |
| BiomedParse-FT ceiling | Full model cần có điểm khác biệt rõ | TBD | TBD |
| Anatomy mask quality | JSRT IoU đủ tốt | TBD | TBD |

---

# Ghi chú kết quả quan trọng

Ghi ở đây sau mỗi block:

## Block 0

TBD

## Block 1

TBD

## Block 2

TBD

## Block 3

TBD

## Block 4

TBD

## Block 5

TBD
