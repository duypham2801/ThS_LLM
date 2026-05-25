# Landscape Tài liệu — Vision-LLM × Medical × Semi-supervised Detection

**Hướng nghiên cứu**: Tích hợp computer vision, đặc biệt **detection** và phụ trợ segmentation, vào LLM / multimodal LLM trong y tế. Trọng tâm là setting dữ liệu y tế: report/bệnh án rất nhiều, nhưng ảnh có nhãn box/mask rất ít. Vì vậy semi-supervised / weakly-supervised / report-supervised learning là hướng chính.

**Ngày**: 2026-05-25

---

# 1. Bức tranh tổng thể

Không gian nghiên cứu có thể chia thành 5 lớp:

```text
General vision-LLMs sinh box/mask
        │
        ▼
Medical multimodal LLMs
        │
        ▼
Report-supervised localization
        │
        ▼
Semi-supervised medical detection/segmentation
        │
        ▼
Medical foundation detectors/segmenters
```

Trong đó:

- Nhánh **general LLM + vision grounding** đã có LISA, GLaMM, PixelLM, Osprey, Ferret.
- Nhánh **medical MLLM** có LLaVA-Med, Med-PaLM M, RadFM, M3D, CheXagent, MedRegA, nhưng phần lớn làm VQA / report generation, chưa mạnh ở box/mask output.
- Nhánh **report-supervised localization** như BioViL, MedKLIP, MGCA chứng minh report có thể cung cấp grounding signal, nhưng output thường là heatmap/coarse localization.
- Nhánh **semi-supervised detection/segmentation** có kỹ thuật mạnh như mean-teacher, pseudo-labeling, consistency regularization, nhưng thường bỏ qua report text.
- Nhánh **medical foundation segmentation/detection** như MedSAM, SegVol, BiomedParse cung cấp decoder/teacher mạnh để tạo pseudo labels.

**Gap quan trọng**: chưa có hướng đủ rõ kết hợp cả ba yếu tố:

```text
medical MLLM reasoning
+ bounding box detection
+ semi-supervised supervision từ report-image pairs
```

---

# 2. Layer 1 — General LLM + pixel/box output

| Paper | Link | Nội dung | Liên quan |
|---|---|---|---|
| **LISA: Reasoning Segmentation via LLM** | https://arxiv.org/abs/2308.00692 | Thêm `<SEG>` token vào MLLM, embedding được SAM decode thành mask. | Blueprint quan trọng cho “LLM sinh region token”. |
| **GLaMM: Pixel Grounding LMM** | https://arxiv.org/abs/2311.03356 | Sinh text và mask interleaved, hỗ trợ grounded conversation. | Cho thấy LMM có thể gắn phrase với pixel region. |
| **PixelLM** | https://arxiv.org/abs/2312.02228 | Pixel-level reasoning bằng segmentation codebook. | Có thể thay SAM bằng lightweight pixel decoder. |
| **Osprey** | https://arxiv.org/abs/2312.10032 | MLLM hiểu input dạng mask-region. | Hướng ngược: mask → language, hữu ích cho explainability. |
| **Ferret** | https://arxiv.org/abs/2310.07704 | Referring/grounding bằng point/box/free-form region. | Quan trọng cho open-vocabulary grounding. |

## Takeaway

Natural-image community đã có nhiều recipe để cho MLLM output mask/box. Nhưng đa số không xử lý đặc thù y tế: report text, anatomy prior, label scarcity, negation, temporal comparison.

---

# 3. Layer 2 — Medical multimodal LLMs

| Paper | Link | Nội dung | Box/mask output? |
|---|---|---|---|
| **LLaVA-Med** | https://arxiv.org/abs/2306.00890 | Adapt LLaVA cho biomedical image QA bằng PMC figure-caption + instruction tuning. | Không, chủ yếu text/VQA. |
| **Med-PaLM M** | https://arxiv.org/abs/2307.14334 | Generalist biomedical AI cho text, image, genomics. | Không native box/mask. |
| **RadFM** | https://arxiv.org/abs/2308.02463 | Radiology foundation model với 16M 2D/3D scans + text. | Chủ yếu VQA/report. |
| **M3D / M3D-LaMed** | https://arxiv.org/abs/2404.00578 | 3D medical MLLM + benchmark. | Có grounding hạn chế. |
| **CheXagent** | https://arxiv.org/abs/2401.12208 | Chest X-ray VLM, hỗ trợ report drafting. | Không native box/mask. |
| **BioMedGPT** | https://arxiv.org/abs/2308.09442 | Multimodal biomedical GPT, không imaging-centric. | Không chính. |
| **MedRegA** | https://arxiv.org/abs/2410.18387 | Region-aware bilingual medical MLLM, ICLR 2025. | Có region-level tasks, đối thủ gần nhất. |

## Takeaway

Medical MLLM đã mạnh về QA/report generation nhưng còn yếu ở grounded detection. MedRegA là paper gần nhất, nhưng nó dùng supervised curated dataset, không phải report-supervised semi-supervised training.

---

# 4. Layer 3 — Report-supervised localization

| Paper | Link | Nội dung | Hạn chế |
|---|---|---|---|
| **BioViL** | https://arxiv.org/abs/2204.09817 | Biomedical vision-language pretraining, text semantics tốt hơn. | Không sinh box trực tiếp. |
| **MedKLIP** | https://arxiv.org/abs/2301.02228 | Medical knowledge-enhanced language-image pretraining. | Grounding dạng heatmap/coarse. |
| **MGCA** | https://arxiv.org/abs/2210.06044 | Multi-granularity cross-modal alignment. | Representation learning, không detection full. |
| **RGRG** | https://arxiv.org/abs/2304.08295 | Region-guided radiology report generation. | Hướng region→text, không phải text→box. |
| **CheXzero / GLoRIA / ConVIRT / KAD / MAVL** | — | Dùng report-image pairs để học zero-shot hoặc weak localization. | Chủ yếu classification/heatmap. |

## Takeaway

Report rõ ràng chứa localization signal, nhưng các phương pháp hiện tại chưa biến signal đó thành box/mask sạch. Đây là khoảng trống mà MedGroundDet nhắm tới.

---

# 5. Layer 4 — Semi-supervised medical detection/segmentation

| Hướng | Paper đại diện | Nội dung |
|---|---|---|
| Mean Teacher / UA-MT | https://arxiv.org/abs/1907.07034 | Student-teacher consistency cho semi-supervised segmentation. |
| Bidirectional Copy-Paste (BCP) | https://arxiv.org/abs/2305.00673 | Copy-paste giữa labeled/unlabeled để tạo training signal. |
| CPS / Soft Teacher / Unbiased Teacher | — | Hai model hoặc teacher-student tạo pseudo-labels cho unlabeled data. |
| MagicNet / SS-Net / SimCVD | — | Semi-supervised medical segmentation với consistency/contrastive. |

## Takeaway

Kỹ thuật semi-supervised đã rất mạnh, nhưng thường chỉ nhìn ảnh, không tận dụng report text. Với ảnh y tế, bỏ qua report là lãng phí supervision signal.

---

# 6. Layer 5 — Medical foundation segmentation/detection models

| Paper | Link | Nội dung | Vai trò trong project |
|---|---|---|---|
| **MedSAM** | https://arxiv.org/abs/2304.12306 | SAM adaptation cho medical image segmentation. | Có thể dùng làm mask/anatomy decoder. |
| **SAM-Med2D** | https://arxiv.org/abs/2308.16184 | SAM fine-tuned trên 2D medical segmentation. | Segmentation baseline. |
| **MedSAM-2** | https://arxiv.org/abs/2408.00874 | Dùng SAM2/video tracking cho 2D/3D medical segmentation. | Nếu mở sang segmentation/3D. |
| **SegVol** | https://arxiv.org/abs/2311.13385 | 3D volumetric promptable segmentation. | Nếu mở sang CT/3D. |
| **BiomedParse** | https://arxiv.org/abs/2405.12971 | Biomedical foundation model cho segmentation, detection, recognition. | Teacher/baseline rất quan trọng. |
| **MedROV** | https://arxiv.org/abs/2511.20650 | Real-time open-vocab medical detection across 9 modalities. | Đối thủ trực tiếp cho open-vocab detection idea. |

## Takeaway

Decoder/teacher đã tương đối mạnh. Điểm chưa giải quyết là làm sao huấn luyện từ reports và làm sao tích hợp với MLLM reasoning.

---

# 7. Open Problems

## 7.1 Reports-as-labels cho dense detection/segmentation

Report-supervised papers thường dừng ở classification/heatmap. Detection cần box đủ chính xác để tính mAP/FROC. Chưa có nhiều paper khai thác report-image pairs để train detector semi-supervised theo cách có cấu trúc.

## 7.2 Grounded medical MLLM

Medical MLLM thường trả lời text. Khi nói “there is consolidation”, model ít khi chỉ đúng vị trí bằng box/mask. Điều này tạo vấn đề faithfulness.

## 7.3 Negation và temporal comparison

Radiology report nhiều câu phủ định hoặc so sánh:

```text
No pleural effusion.
Opacity has improved compared to prior.
Cannot exclude mild edema.
```

Nếu parse sai, pseudo-label sẽ gây hại. Vì vậy report parsing quality là vấn đề trung tâm.

## 7.4 Anatomy-aware grounding

Location trong report thường là anatomy-level: right lower lobe, left base, cardiac silhouette, mediastinum. Mapping các location này sang image region cần anatomy model hoặc atlas. Đây là phần ít được làm nghiêm túc trong open-vocab detection.

## 7.5 Evaluation phân mảnh

MS-CXR nhỏ; ChestX-Det ít class; RSNA chỉ pneumonia; VinDr-CXR khác domain. Cần nhiều benchmark để claim đủ thuyết phục.

---

# 8. Vì sao detection là lựa chọn tốt hơn segmentation cho thesis này

User đã chọn tập trung detection. Đây là lựa chọn hợp lý vì:

- Bounding box dễ pseudo-label từ report hơn pixel mask.
- Nhiều public benchmark hơn cho CXR detection.
- mAP/FROC dễ defend trong thesis.
- Segmentation có thể là extension, nhưng nếu chọn segmentation ngay sẽ vướng MedSAM/BiomedParse/MedSAM-2 rất mạnh.
- Detection phù hợp hơn với report-derived location như “right lower lobe” hoặc “left base”.

---

# 9. Ba hướng khả thi sau landscape

## A. MedGroundDet — được chọn

Medical MLLM + `<DET>` token + text-box consistency loss. Đây là hướng tốt nhất vì cân bằng novelty, feasibility và thesis story.

## B. OV-MedDet from Reports — backup

LLM mine taxonomy từ reports rồi train open-vocabulary detector. Ý tưởng hay nhưng bị MedROV cạnh tranh mạnh.

## C. Faithful-MedDet — bolt-on

Khi MLLM sinh finding, bắt buộc phải có visual evidence region. Có thể dùng để giảm hallucination và tăng interpretability.

---

# 10. Kết luận landscape

Hướng nghiên cứu tốt nhất là không cố xây một detector hoàn toàn mới, mà xây cầu nối giữa:

```text
Medical reports
→ structured finding/location triples
→ anatomy-aware text-box consistency
→ semi-supervised grounded MLLM
```

Nếu experiment chứng minh text-box consistency giúp vượt supervised-only và pseudo-label-only baselines, đây là contribution đủ rõ cho thesis và có cơ hội paper MIDL/MICCAI.
