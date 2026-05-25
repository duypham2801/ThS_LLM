# Báo cáo Khám phá Ý tưởng — BẢN CUỐI

**Hướng nghiên cứu**: Tích hợp computer vision — ưu tiên **detection** trước, segmentation là phụ — vào các mô hình ngôn ngữ lớn / multimodal LLM cho ảnh y tế, với hướng huấn luyện semi-supervised / report-supervised để tận dụng số lượng lớn bệnh án và report so với số lượng ảnh có nhãn box/mask.

**Ngày**: 2026-05-25  
**Pipeline**: research-lit → idea-creator → novelty-check → research-review → research-refine-pipeline

## Ràng buộc đã chốt

- **Task chính**: detection, tức bounding box. Metric chính phải là mAP / FROC / phrase-grounding box-IoU.
- **Compute**: 1× H100 94GB.
- **Dữ liệu**: chỉ dùng public datasets: MIMIC-CXR, MS-CXR, ChestX-Det, RSNA Pneumonia, Object-CXR, NIH ChestX-ray14, VinDr-CXR, PadChest, DeepLesion, PMC-OA. Có thể thêm pathology như Quilt-1M nếu cần.

## Executive Summary

Ý tưởng được chọn là **MedGroundDet**: một medical multimodal LLM có thể sinh token đặc biệt `<DET>`, sau đó token này được decoder thành bounding box. Mô hình được huấn luyện semi-supervised trên khoảng 220k cặp ảnh-report từ MIMIC-CXR bằng **text-box consistency loss** kết hợp mean-teacher pseudo-labels.

Điểm mới nằm ở việc dùng report y tế như tín hiệu supervision: nếu report có câu kiểu “right lower lobe consolidation”, mô hình không chỉ học class “consolidation” mà còn bị ràng buộc rằng box dự đoán phải nằm trong vùng giải phẫu “right lower lobe”. Ràng buộc này được tạo từ RadGraph / CheXbert để parse report thành triple và từ anatomy segmentation model để tạo soft region mask.

Novelty check cho thấy ý tưởng vẫn khác biệt với các paper gần nhất như MedRegA, BiomedParse và MedROV. Reviewer mô phỏng chấm **5/10**: borderline cho MICCAI, phù hợp hơn với MIDL nếu experiment rõ ràng. Điểm yếu lớn nhất là phải chứng minh text-box consistency thật sự hơn baseline đơn giản như GroundingDINO + pseudo-labels.

---

# 1. Landscape ngắn gọn

Không gian nghiên cứu có 5 lớp:

1. **General LLM + pixel/box output**: LISA, GLaMM, PixelLM, Osprey, Ferret.
2. **Medical multimodal LLMs**: LLaVA-Med, Med-PaLM M, RadFM, M3D, CheXagent — đa số chỉ làm VQA/report generation, chưa output box/mask tốt.
3. **Report-supervised localization**: BioViL, MedKLIP, MGCA, RGRG — dùng report để học grounding nhưng thường chỉ ra heatmap/coarse localization.
4. **Semi-supervised medical segmentation/detection**: UA-MT, BCP, CPS, Soft Teacher, Unbiased Teacher — tốt về semi-supervised learning nhưng hầu như không dùng report text.
5. **Medical segmentation/detection foundation models**: MedSAM, MedSAM-2, SAM-Med2D, SegVol, BiomedParse — decoder hoặc detector mạnh, có thể dùng làm teacher/baseline.

**Gap chính**: report-supervised methods có text nhưng không tạo box/mask đủ sạch; semi-supervised detection/segmentation có kỹ thuật học từ unlabeled data nhưng bỏ qua report; medical MLLM có reasoning nhưng chưa được train để ground finding bằng bounding box trong low-label setting.

---

# 2. Danh sách 12 ý tưởng ban đầu

| # | Tên tạm | Thesis một câu | Novelty | Feasibility | Risk |
|---|---|---|---:|---:|---:|
| 1 | **MedGroundDet** | Medical MLLM sinh `<DET>` token → box, huấn luyện bằng text-box consistency trên MIMIC-CXR reports. | Cao | Cao | Trung bình |
| 2 | **OV-MedDet from Reports** | LLM mine taxonomy finding từ report rồi train open-vocabulary detector. | Cao | Khá | Trung bình |
| 3 | **Report-Detector Co-Training** | Report→Box và Box→Report tự sửa pseudo-label cho nhau. | Khá | Trung bình | Trung bình |
| 4 | **Faithful-MedDet** | Khi LLM nói một finding, nó phải có visual evidence region tương ứng, nếu không thì abstain. | Khá | Cao | Thấp |
| 5 | **Chain-of-Box Reasoning** | Mô hình sinh chuỗi box theo thứ tự đọc ảnh của radiologist. | Khá | Trung bình | Cao |
| 6 | **Report-Prompted Visual Search** | Query tự do bằng text + ảnh → trả về box. | Trung bình | Khá | Thấp |
| 7 | **Cross-Lingual Report-Sup Det** | Train trên MIMIC tiếng Anh, đánh giá trên VinDr-CXR / dữ liệu Việt public. | Trung bình | Khá | Thấp |
| 8 | **Report→Pseudo-Box→Classical SSL** | Frozen VLM tạo pseudo-box, detector semi-supervised học lại. | Thấp | Cao | Thấp |
| 9 | **Region-Level RLAIF** | Medical LLM critique box sai rồi dùng critique làm reward/signal. | Cao | Thấp | Cao |
| 10 | **3D Report-Sup Box Detection** | Dùng DeepLesion / CT report để học 3D lesion detection. | Cao | Thấp | Cao |
| 11 | **Anatomy-Anchored Grounded Detection** | Parse report thành anatomy + finding, dùng anatomy làm prior cho box. | Khá | Cao | Thấp |
| 12 | **LoRA Adapter Med-MLLM with Det Head** | Gắn detection head vào LLaVA-Med bằng LoRA. | Thấp | Cao | Thấp |

## Filter

Loại bỏ:

- #12: quá engineering, không đủ novelty.
- #8: rất tốt để làm baseline nhưng chưa đủ làm contribution chính.
- #10: 3D CT public data khó hơn, dễ lệch khỏi hướng thesis detection CXR.

Top ideas còn lại: #1, #2, #4, #5, #11.

---

# 3. Ý tưởng được chọn: MedGroundDet

## Thesis

Một medical multimodal LLM sinh token `<DET>` cho từng finding cần localize. Token này được detection head decode thành bounding box. Mô hình học từ:

1. supervised box labels nhỏ: MS-CXR + ChestX-Det;
2. pseudo-boxes từ BiomedParse / GroundingDINO;
3. text-box consistency loss từ MIMIC-CXR reports.

## Tại sao khả thi

- MIMIC-CXR có lượng lớn report-image pairs.
- MS-CXR / ChestX-Det cung cấp supervised anchor nhỏ.
- H100 94GB đủ để fine-tune 7B model với LoRA + detection head.
- Các thành phần đều có public implementation hoặc public weights: LLaVA-Med, BiomedCLIP, GroundingDINO, BiomedParse, RadGraph.

## Điểm mới

Thay vì chỉ contrastive alignment giữa ảnh và report như BioViL / MedKLIP, MedGroundDet học ràng buộc trực tiếp giữa **finding text → anatomical location → predicted box**.

Ví dụ:

```text
Report: "Right lower lobe consolidation is present."
RadGraph triple: (consolidation, right lower lobe, present)
Anatomy model: soft mask cho right lower lobe
Detector: box cho consolidation
Loss: box phải overlap với soft mask của right lower lobe
```

---

# 4. Novelty Check

## Competitor gần nhất

| Paper | Link | Vai trò | Kết luận |
|---|---|---|---|
| **MedRegA** | https://arxiv.org/abs/2410.18387 | Region-aware medical MLLM, ICLR 2025 | Gần nhất với Idea #1, nhưng dùng dataset curated MedRegInstruct, không phải report-supervised semi-supervised. Differentiation vẫn giữ. |
| **BiomedParse** | https://arxiv.org/abs/2405.12971 | Text-prompted detection/segmentation/recognition | Có thể dùng làm teacher/baseline. Không phải conversational MLLM, không train từ report pool. |
| **MedROV** | https://arxiv.org/abs/2511.20650 | Real-time open-vocab medical detection | Cạnh tranh mạnh với Idea #2, vì vậy Idea #2 bị hạ xuống backup. |
| **MMed-RAG** | https://arxiv.org/abs/2410.13085 | Giảm hallucination bằng RAG | Khác cơ chế với Faithful-MedDet; có thể so sánh hoặc kết hợp. |

## Verdict

| Idea | Kết luận |
|---|---|
| MedGroundDet | **Novel** nếu claim tập trung vào text-box consistency từ report-image pairs. |
| OV-MedDet | Có overlap với MedROV, chỉ nên làm backup. |
| Faithful-MedDet | Novel như bolt-on inference/training regularizer. |
| Chain-of-Box | Novel nhưng rủi ro cao. |
| Anatomy-Anchored | Novel và nên trở thành submodule của MedGroundDet. |

---

# 5. Critical Review

Reviewer mô phỏng chấm **5/10**.

## Điểm mạnh

- Vấn đề thật: labeled boxes rất ít, reports rất nhiều.
- Story dễ hiểu cho thesis.
- Có public data và public baselines.
- Có khả năng publish ở MIDL nếu kết quả sạch.

## Điểm yếu lớn

| Vấn đề | Mức độ | Cách sửa |
|---|---|---|
| Anatomical prior chưa rõ | Near-fatal | Dùng pretrained anatomy segmentation model, tạo soft mask thay vì fixed box. |
| Report parsing nhiễu | Cao | Dùng RadGraph/CheXbert, chỉ giữ positive-localized findings. |
| Pseudo-label ceiling từ BiomedParse | Cao | Chứng minh consistency loss giúp vượt teacher hoặc ít nhất cải thiện robustness. |
| Baseline đơn giản có thể thắng | Near-fatal | Bắt buộc so với GroundingDINO + pseudo-labels và BiomedParse-FT. |
| MS-CXR nhỏ | Trung bình | 3 seeds + 5-fold CV + confidence intervals. |
| CXR-only | Trung bình | Thêm VinDr-CXR hoặc DeepLesion nhỏ để test generalization. |

## Reviewer recommendation

Không nên bỏ ý tưởng, nhưng không được submit dạng hiện tại. Phải chạy baseline kill-test trước. Nếu GroundingDINO + pseudo-labels gần bằng full model thì phải pivot framing từ “semi-supervised loss” sang “MLLM grounding integration”.

---

# 6. Ranking cuối cùng

| Rank | Ý tưởng | Trạng thái |
|---|---|---|
| 🏆 #1 | **MedGroundDet** | Lead idea |
| #2 | **Anatomy-Anchored Grounded Detection** | Submodule quan trọng của #1 |
| #3 | **Faithful-MedDet** | Bolt-on để tăng faithfulness |
| Backup | **OV-MedDet** | Bị MedROV cạnh tranh, chỉ giữ backup |
| Extension | **Chain-of-Box Reasoning** | Nếu còn thời gian |

---

# 7. Refined Proposal

File chi tiết: `refine-logs/FINAL_PROPOSAL.md`

Nội dung chính:

- Problem anchor đã chốt.
- Kiến trúc: BiomedCLIP visual encoder + LLaVA-Med-7B + LoRA + `<DET>` token + detection head.
- Training 2 stage:
  1. supervised warm-up trên MS-CXR + ChestX-Det;
  2. semi-supervised training trên MIMIC-CXR bằng mean-teacher + text-box consistency.
- Risk mitigation đầy đủ theo reviewer feedback.

---

# 8. Experiment Plan

File chi tiết: `refine-logs/EXPERIMENT_PLAN.md`

Các block chính:

1. **Block 0 — Baselines + kill-tests**  
   Chạy RadGraph parsing, anatomy segmentation, GroundingDINO baseline, BiomedParse-FT baseline.

2. **Block 1 — Supervised warm-up**  
   Train MedGroundDet chỉ với supervised labels.

3. **Block 2 — Semi-supervised main run**  
   Train full model với pseudo-labels + text-box consistency.

4. **Block 3 — Ablations**  
   Mean-teacher only, text-box consistency only, lambda sweep, parser noise, anatomy prior quality, supervised data scaling.

5. **Block 4 — Generalization**  
   VinDr-CXR zero-shot, optional DeepLesion CT.

6. **Block 5 — Variance + final tables**  
   3 seeds, 5-fold CV cho MS-CXR.

---

# 9. Next Steps

Nên làm ngay:

- [ ] Chạy **Block 0** trong `refine-logs/EXPERIMENT_PLAN.md`.
- [ ] Nếu baseline đơn giản quá mạnh, pivot framing sớm.
- [ ] Nếu text-box consistency cho gain ≥ 2-3 mAP / mIoU points, tiếp tục full paper.
- [ ] Sau khi có kết quả Block 2, dùng `/auto-review-loop` hoặc `/paper-writing` để bắt đầu viết paper.
