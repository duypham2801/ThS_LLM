# Kế hoạch Thí nghiệm — MedGroundDet

**Hardware**: 1× H100 94GB  
**Tổng compute ước tính**: 5-6 tuần nếu chạy đầy đủ baseline + ablation + variance  
**Dữ liệu**: chỉ dùng public datasets

---

# 1. Datasets

| Dataset | Vai trò | Nhãn | Ghi chú |
|---|---|---|---|
| **MIMIC-CXR-JPG** | Unlabeled report-image pool | Reports, không có box | Nguồn semi-supervised chính |
| **MS-CXR** | Phrase grounding eval | Phrase-box pairs | Metric chính: mIoU / phrase grounding |
| **ChestX-Det8 / ChestX-Det10** | Detection train/eval | Bounding boxes | Metric chính: mAP |
| **RSNA Pneumonia** | Detection eval | Pneumonia boxes | Single-class detection |
| **Object-CXR** | Out-of-domain eval | Foreign object boxes | Test robustness |
| **VinDr-CXR** | Cross-dataset eval | 14 findings + boxes | Dữ liệu public từ Việt Nam |
| **JSRT** | Anatomy mask validation | Lung/heart/clavicle masks | Validate anatomy prior |
| **DeepLesion** | Optional CT eval | Lesion boxes | Test cross-modality nếu còn thời gian |

---

# 2. Block 0 — Baselines + Kill-tests

Mục tiêu: kiểm tra sớm xem ý tưởng có đáng theo không. Nếu baseline đơn giản đã quá mạnh, phải pivot sớm.

| Exp | Tên | Mục tiêu | Thời gian ước tính |
|---|---|---|---|
| E0.1 | Download + preprocess datasets | Chuẩn bị MIMIC-CXR, MS-CXR, ChestX-Det, RSNA, VinDr | 1 ngày |
| E0.2 | RadGraph parsing | Parse MIMIC-CXR reports thành triples | 0.5 ngày |
| E0.3 | Manual parser audit | Annotate 200 reports để đo precision RadGraph | 1 ngày manual |
| E0.4 | Anatomy segmentation | Train/use anatomy model trên JSRT rồi apply cho MIMIC | 0.5 ngày |
| E0.5 | Baseline B1: GroundingDINO-FT | Fine-tune GroundingDINO trên MS-CXR + ChestX-Det | 0.5 ngày |
| E0.6 | Baseline B2: GroundingDINO + pseudo-labels | Dùng pseudo-labels từ BiomedParse, không dùng MLLM | 1 ngày |
| E0.7 | Baseline B3: BiomedParse-FT | Fine-tune BiomedParse trên supervised detection data | 0.5 ngày |

## Kill-test sau Block 0

- Nếu RadGraph precision < 80% → không dùng fine-grained triples, chuyển sang CheXbert 14-class labels.
- Nếu GroundingDINO + pseudo-labels gần bằng full kỳ vọng → contribution của MLLM/TBC sẽ yếu, cần pivot framing.
- Nếu BiomedParse-FT quá mạnh → full model phải chứng minh lợi ích ở open clinical query / reasoning, không chỉ mAP.

---

# 3. Block 1 — Supervised Warm-up

| Exp | Tên | Mục tiêu | Thời gian |
|---|---|---|---|
| E1.1 | MedGroundDet supervised-only | Train LLaVA-Med + `<DET>` head trên MS-CXR + ChestX-Det | 1 ngày |
| E1.2 | Eval supervised-only | Đo MS-CXR, ChestX-Det10, RSNA, Object-CXR | 0.5 ngày |

Kết quả E1.1/E1.2 là denominator chính. Full model phải hơn supervised-only rõ ràng.

---

# 4. Block 2 — Main Semi-supervised Training

| Exp | Tên | Mục tiêu | Thời gian |
|---|---|---|---|
| E2.1 | Pseudo-box generation | Dùng BiomedParse/GroundingDINO tạo pseudo-boxes cho MIMIC-CXR | 1-2 ngày |
| E2.2 | Full MedGroundDet | Train với mean-teacher + text-box consistency loss | 3-5 ngày |
| E2.3 | Full evaluation | Eval toàn bộ benchmarks | 0.5 ngày |

## Điều kiện thành công

- Full model > supervised-only ít nhất 3 mAP hoặc 3 mIoU points.
- Full model > GroundingDINO + pseudo-labels ít nhất 2 points.
- Gain phải ổn định qua seeds / folds.

---

# 5. Block 3 — Ablations

| Exp | Ablation | Câu hỏi cần trả lời | Thời gian |
|---|---|---|---|
| E3.1 | Mean-teacher only | Gain đến từ SSL bình thường hay từ TBC? | 2 ngày |
| E3.2 | TBC only | TBC có đủ mạnh nếu không có mean-teacher không? | 2 ngày |
| E3.3 | λ2 sweep | Loss weighting có ổn định không? λ2 ∈ {0.1, 0.3, 0.5, 1.0} | 1 ngày |
| E3.4 | GT anatomy vs predicted anatomy | Anatomy prior quality ảnh hưởng bao nhiêu? | 0.5 ngày |
| E3.5 | Parser noise robustness | Corrupt 10/20/30% triples để test sensitivity | 0.5 ngày |
| E3.6 | Supervised data scaling | 10/25/50/100% labels, xem low-label gain | 1 ngày |
| E3.7 | LoRA rank sweep | frozen vs LoRA-16 vs LoRA-64 | 1 ngày |

## Ablation bắt buộc cho paper

Bắt buộc có:

1. supervised-only;
2. mean-teacher only;
3. text-box consistency only;
4. mean-teacher + TBC;
5. GroundingDINO + pseudo-labels;
6. BiomedParse-FT.

Nếu thiếu các ablation này, reviewer sẽ dễ reject.

---

# 6. Block 4 — Generalization

| Exp | Tên | Mục tiêu | Thời gian |
|---|---|---|---|
| E4.1 | VinDr-CXR zero-shot | Test cross-dataset, đặc biệt dữ liệu từ Việt Nam | 0.5 ngày |
| E4.2 | DeepLesion CT optional | Test cross-modality | 2 ngày |

Nếu VinDr-CXR kết quả tốt, đây là điểm mạnh cho thesis vì liên quan bối cảnh Việt Nam/public dataset.

---

# 7. Block 5 — Variance + Final Tables

| Exp | Tên | Mục tiêu | Thời gian |
|---|---|---|---|
| E5.1 | 3-seed final runs | Đo mean ± std | 9 ngày nếu chạy tuần tự |
| E5.2 | MS-CXR 5-fold CV | Vì MS-CXR nhỏ nên cần CV | 1 ngày |
| E5.3 | Compile results | Tạo bảng, figure, appendix | 1 ngày |

---

# 8. Metrics

| Benchmark | Metric | Ghi chú |
|---|---|---|
| MS-CXR | mIoU, pointing game accuracy, phrase grounding accuracy | 5-fold CV + mean ± std |
| ChestX-Det10 | mAP@50, mAP@[50:95] | Primary detection benchmark |
| RSNA Pneumonia | mAP@50, FROC | Single-class pneumonia |
| Object-CXR | mAP@50 | Out-of-domain foreign object |
| VinDr-CXR | mAP@50 theo 14 classes | Cross-dataset public Vietnam |
| DeepLesion | FROC | Optional CT |

---

# 9. Decision Tree

```text
Bắt đầu
  │
  ▼
Block 0: Baselines + infra
  │
  ├── RadGraph precision < 80%?
  │       ├── Có → dùng CheXbert 14-class labels
  │       └── Không → dùng RadGraph triples
  │
  ├── GroundingDINO + pseudo-labels quá mạnh?
  │       ├── Có → pivot framing, giảm claim về TBC
  │       └── Không → tiếp tục full model
  │
  ▼
Block 1: Supervised warm-up
  │
  ▼
Block 2: Full semi-supervised training
  │
  ├── Full > supervised-only ≥ 3 points?
  │       ├── Không → kiểm tra pseudo-label quality / loss weight
  │       └── Có → semi-supervised signal có ích
  │
  ├── Full > GroundingDINO+pseudo ≥ 2 points?
  │       ├── Không → MLLM/TBC không đủ mạnh, pivot framing
  │       └── Có → contribution chính sống
  │
  ▼
Block 3: Ablations
  │
  ├── MT-only ≈ Full?
  │       ├── Có → TBC không đóng góp, bỏ claim TBC
  │       └── Không → TBC là key contribution
  │
  ▼
Block 4: Generalization
  │
  ▼
Block 5: Variance + final tables
  │
  ▼
Viết paper / thesis
```

---

# 10. Thứ tự chạy khuyến nghị

## Tuần 1

- E0.1-E0.7: datasets, parser, anatomy, baselines.
- Đây là tuần quan trọng nhất vì có kill-tests.

## Tuần 2

- E1.1-E1.2: supervised-only MedGroundDet.
- E2.1: pseudo-label generation.

## Tuần 3

- E2.2-E2.3: full semi-supervised training + eval.

## Tuần 4

- E3.1-E3.3: ablations chính.

## Tuần 5

- E3.4-E3.7 + E4.1/E4.2.

## Tuần 6

- 3 seeds, 5-fold CV, final tables, paper figures.

---

# 11. Kết quả kỳ vọng

Một kết quả đủ mạnh cho thesis/paper sẽ giống như:

| Model | MS-CXR mIoU | ChestX-Det mAP@50 | Nhận xét |
|---|---:|---:|---|
| GroundingDINO-FT | baseline | baseline | supervised detector |
| GroundingDINO + pseudo | +x | +x | simple SSL baseline |
| MedGroundDet supervised-only | +x | +x | MLLM + DET head |
| MedGroundDet MT-only | +x | +x | SSL contribution |
| MedGroundDet TBC-only | +x | +x | text-box consistency contribution |
| **MedGroundDet full** | **best** | **best** | nếu hơn ≥2-3 điểm thì claim sống |

---

# 12. Minimal Pilot nếu muốn chạy nhanh

Nếu chỉ có 3-5 ngày để pilot:

1. Chỉ dùng MS-CXR + ChestX-Det8.
2. Chỉ lấy 50k MIMIC-CXR report-image pairs.
3. Chạy 4 models:
   - GroundingDINO-FT;
   - GroundingDINO+pseudo;
   - MedGroundDet supervised-only;
   - MedGroundDet full với TBC.
4. Nếu full model không hơn baseline đơn giản ≥2 points → chưa nên đầu tư full 6 tuần.
