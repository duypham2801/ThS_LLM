# Đề xuất Cuối cùng — MedGroundDet v2

**Problem Anchor đã chốt**: Trong ảnh y tế, dữ liệu ảnh-report rất nhiều nhưng dữ liệu có box/mask annotation rất ít. Câu hỏi nghiên cứu: *Có thể dùng tín hiệu supervision miễn phí nằm trong radiology reports để huấn luyện một medical multimodal LLM sinh bounding boxes chính xác không, trong setting semi-supervised với ít box labels?*

**Venue mục tiêu**: MIDL 2027 hoặc MICCAI 2027.

---

# 1. Vấn đề

Medical object detection cần annotation bounding box tốn kém. Trong khi đó, gần như mỗi ảnh X-ray đều có report đi kèm, trong đó radiologist đã mô tả finding và vị trí giải phẫu.

Ví dụ:

```text
There is right lower lobe consolidation.
No pleural effusion.
Mild cardiomegaly is present.
```

Report này chứa nhiều tín hiệu:

- finding: consolidation, cardiomegaly;
- location: right lower lobe;
- assertion: present / absent;
- relation giữa finding và anatomy.

**Gap**: Các phương pháp report-supervised hiện tại như BioViL, MedKLIP, MGCA chủ yếu học image-text alignment hoặc heatmap coarse localization. Các medical MLLM như LLaVA-Med, RadFM, MedRegA xử lý VQA/report generation tốt nhưng chưa khai thác report-image pairs như semi-supervised signal để sinh bounding box.

---

# 2. Ý tưởng chính

MedGroundDet biến một medical MLLM thành grounded detector bằng cách thêm token đặc biệt `<DET>`.

Khi model trả lời một finding cần localize, nó sinh `<DET>`. Embedding của `<DET>` được đưa vào detection head để dự đoán bounding box.

```text
Input:  Chest X-ray + "Find all visible abnormalities."
Output: "Right lower lobe consolidation <DET>. Mild cardiomegaly <DET>."

<DET> #1 → box cho consolidation
<DET> #2 → box cho cardiomegaly
```

Contribution chính không phải chỉ là thêm detection head. Contribution chính là **text-box consistency loss** dùng report như supervision.

---

# 3. Kiến trúc

```text
Ảnh X-ray
   │
   ▼
Visual Encoder: BiomedCLIP / CLIP
   │
   ├───────────────┐
   ▼               ▼
Medical MLLM       Image features
LLaVA-Med-7B
+ LoRA
+ token <DET>
   │
   ▼
<DET> embedding
   │
   ▼
Detection Head
cross-attention giữa <DET> query và image features
   │
   ▼
Bounding boxes + class labels
```

## Thành phần

- **Visual encoder**: BiomedCLIP hoặc CLIP ViT-B/16, frozen.
- **LLM backbone**: LLaVA-Med-7B.
- **Fine-tuning**: LoRA rank 16 hoặc 64 trên Q/V projection.
- **Special token**: `<DET>`.
- **Detection head**: query-based decoder kiểu DETR / GroundingDINO, nhận `<DET>` embedding làm query.

---

# 4. Training

## Stage 1 — Supervised warm-up

Dữ liệu:

- MS-CXR: phrase-box pairs.
- ChestX-Det8 / ChestX-Det10: box labels cho CXR findings.
- Có thể thêm RSNA Pneumonia.

Loss:

```text
L_supervised = L_cls + L_box_L1 + L_GIoU
```

Mục tiêu: làm detection head học sinh box hợp lý trước khi đưa vào unlabeled data.

## Stage 2 — Semi-supervised training bằng reports

Dữ liệu chính: MIMIC-CXR report-image pairs.

Pipeline:

1. **Parse report** bằng RadGraph hoặc CheXbert.
2. Trích xuất triples:

```text
(finding, anatomical_location, assertion_type)
```

Ví dụ:

```text
(consolidation, right lower lobe, present)
(pleural effusion, left pleural space, absent)
(cardiomegaly, cardiac silhouette, present)
```

3. Chỉ giữ triple thỏa mãn:

```text
assertion_type = present
anatomical_location != null
finding localizable
```

4. Dùng anatomy segmentation model để tạo soft anatomical mask:

```text
M_right_lower_lobe
M_left_lung
M_cardiac_silhouette
...
```

5. Dùng BiomedParse / GroundingDINO làm teacher để sinh pseudo-boxes.

6. Train student bằng tổng loss:

```text
L_total = L_supervised + λ1 L_pseudo + λ2 L_text_box_consistency
```

---

# 5. Text-box Consistency Loss

Đây là contribution chính.

Với mỗi triple dương:

```text
(finding f, anatomy a, present)
```

Model dự đoán box:

```text
B_f = predicted box cho finding f
```

Anatomy model cho soft mask:

```text
M_a = mask của anatomy a
```

Loss:

```text
L_tbc = 1 - IoU(B_f, M_a)
```

Ý nghĩa: nếu report nói finding nằm ở right lower lobe thì box dự đoán cho finding đó phải overlap với region mask của right lower lobe.

## Vì sao dùng mask thay vì fixed box?

Reviewer chỉ ra rằng “right lower lobe” không phải một box cố định. Nó phụ thuộc patient pose, body habitus, inspiration, pathology. Vì vậy refined method dùng **soft anatomy mask** từ anatomy segmentation model thay vì heuristic fixed coordinate.

---

# 6. Khác biệt với prior work

| Prior work | Họ làm gì | MedGroundDet khác gì |
|---|---|---|
| **MedRegA** | Region-aware medical MLLM, supervised bằng MedRegInstruct | MedGroundDet dùng report-image pairs làm semi-supervised signal |
| **BiomedParse** | Text-prompted detection/segmentation/recognition | MedGroundDet là MLLM có reasoning + dùng report consistency; BiomedParse là teacher/baseline |
| **MedKLIP** | Report-supervised VLP, heatmap/grounding | MedGroundDet sinh bounding box qua `<DET>` token |
| **BioViL** | Contrastive image-text pretraining | Không có detection head / box output |
| **MedROV** | Open-vocab medical detection với 600k curated samples | MedGroundDet tập trung vào report-supervised semi-supervised regime |
| **LISA / GLaMM** | Natural-image MLLM sinh masks | MedGroundDet tập trung vào medical detection và report supervision |

---

# 7. Đóng góp chính

## Contribution 1 — Text-box consistency loss

Dùng structured report triples + anatomical masks để ràng buộc predicted boxes.

## Contribution 2 — DET-token medical MLLM

Một recipe đơn giản để biến medical MLLM thành grounded detector bằng `<DET>` token và lightweight detection head.

## Contribution 3 — Semi-supervised pipeline từ reports

Tận dụng MIMIC-CXR reports như unlabeled-but-informative pool.

## Contribution 4 — Benchmarking nghiêm ngặt

So sánh với:

- GroundingDINO fine-tuned;
- GroundingDINO + pseudo-labels;
- BiomedParse fine-tuned;
- supervised-only MedGroundDet;
- full semi-supervised MedGroundDet;
- ablations: mean-teacher only, TBC only, λ sweep.

---

# 8. Risk Mitigation

| Rủi ro | Cách xử lý | Kill-test |
|---|---|---|
| GroundingDINO + pseudo-labels quá mạnh | Chạy baseline này đầu tiên | Nếu full model hơn < 2 mAP, pivot framing |
| Report parser nhiễu | Dùng RadGraph/CheXbert, manual audit 200 reports | Nếu precision < 80%, chuyển sang CheXbert 14-class labels |
| Anatomy prior sai | Validate anatomy masks trên JSRT | Nếu predicted mask quá tệ, dùng coarse lung-zone masks |
| TBC loss không giúp | Ablation mean-teacher only vs TBC only vs full | Nếu TBC không tăng, bỏ claim TBC |
| MS-CXR nhỏ | 3 seeds + 5-fold CV | Không claim nếu std lớn hơn gain |
| CXR-only | Thêm VinDr-CXR zero-shot, optional DeepLesion | Nếu không generalize, framing là CXR-specialized |

---

# 9. Fallback Framing

Nếu text-box consistency không tạo gain đủ mạnh:

**Fallback**: “A lightweight recipe for adding grounded detection to medical MLLMs with minimal supervised data.”

Khi đó contribution chuyển từ semi-supervised loss sang:

- DET-token integration;
- LoRA-efficient adaptation;
- open clinical query → grounded boxes;
- strong empirical benchmark.

Vẫn có thể phù hợp MIDL nếu experiment sạch.

---

# 10. Kết luận

MedGroundDet là ý tưởng đáng theo đuổi nhưng phải kiểm tra bằng baseline kill-tests rất sớm. Nếu full model vượt GroundingDINO + pseudo-labels và supervised-only baseline ít nhất 2-3 điểm mAP/mIoU, đây là hướng đủ mạnh cho thesis và có cơ hội paper MIDL/MICCAI.
