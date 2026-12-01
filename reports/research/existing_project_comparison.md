# Existing-system comparison

## Comparison rule

This table compares **research systems and method families**, not headline numbers. Their scores use different data, split, pretraining, hardware, and metrics, so no rank ordering is scientifically valid. “Fit to this project” assesses the stated 4 GB RTX 2050 and the verified repository gaps.

| System / paper | Supervision and output | Known defects | Unknown anomalies | Small-defect support | Edge fit | Key advantage over current project | Limitation relative to proposed study |
|---|---|---:|---:|---:|---:|---|---|
| Current project | PatchCore gate + 73-class YOLO | Yes, only after PatchCore fails | Category-specific score | No dedicated ROI path | Medium | Working UI/API, 15 category models, preserved V2 baseline | Test-tuned PatchCore operating point; gate suppresses YOLO; model identity is fragmented. |
| [PatchCore](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html) | Normal-only nearest-neighbour anomaly score/map | No label | Yes, within learned normality boundary | Patch feature maps | Medium-low | Strong tested anomaly/localisation baseline | Memory-bank latency and no defect class. |
| [PaDiM](https://arxiv.org/abs/2011.08785) | Normal patch Gaussian score/map | No | Yes | Patch statistics | Medium | Lower-memory classical baseline | No known defect label or open-set decision. |
| [DRAEM](https://openaccess.thecvf.com/content/ICCV2021/html/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_ICCV_2021_paper.html) | Normal images + synthetic anomalies, map | No | Potentially | Pixel map | Medium | Learns discriminative localisation | Synthetic anomaly mismatch is risky for logical defects. |
| [FastFlow](https://arxiv.org/abs/2111.07677) | Normal-feature flow score/map | No | Yes | Depends on feature scale | Medium | Competitive AD with flow modelling | Additional training/compute; no label/review policy. |
| [Reverse Distillation](https://openaccess.thecvf.com/content/CVPR2022/html/Deng_Anomaly_Detection_via_Reverse_Distillation_From_One-Class_Embedding_CVPR_2022_paper.html) | Teacher/student discrepancy | No | Yes | Multi-scale features | Medium-high | Memory-bank-free AD alternative | Does not solve semantic defect scarcity. |
| [RD++](https://openaccess.thecvf.com/content/CVPR2023/html/Tien_Revisiting_Reverse_Distillation_for_Anomaly_Detection_CVPR_2023_paper.html) | Improved reverse distillation | No | Yes | Multi-scale features | High | Strong latency comparator for PatchCore | Must validate on RTX 2050; still no known labels. |
| [EfficientAD](https://openaccess.thecvf.com/content/WACV2024/html/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.html) | Student/teacher + global AE | No | Yes, includes logical anomalies | Local/global paths | High | Explicit accuracy/latency design | Published latency is on stronger hardware; no known defect class. |
| [WinCLIP+](https://openaccess.thecvf.com/content/CVPR2023/html/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.html) | CLIP prompts + few normal references | Text-level only | Yes | Windows/patches | Low-medium | Few/zero-shot transfer without bespoke training | Prompt/domain sensitivity; sizeable model; no calibrated factory decision policy. |
| [AnomalyCLIP](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d7b50b8ac2c781a12f26155f48310d8d-Abstract-Conference.html) | Object-agnostic CLIP prompts | No | Yes | Patch features | Low-medium | General zero-shot abnormality signal | Does not identify the defect or prove local-domain reliability. |
| [FastRecon](https://openaccess.thecvf.com/content/ICCV2023/html/Fang_FastRecon_Few-shot_Industrial_Anomaly_Detection_via_Fast_Feature_Reconstruction_ICCV_2023_paper.html) | Few-shot normal-support reconstruction | No | Yes | Feature reconstruction | Medium | Useful when few normal images exist | Solves low normal-data regime, not rare known class labels. |
| [YOLOv10](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c34ddd05eb089991f06f3c5dc36836e0-Abstract.html) | Fully supervised boxes/classes | Yes | No | Native multi-scale only | High | End-to-end low-latency detection reference | Cannot identify unseen defect classes. |
| [SAHI + detector](https://arxiv.org/abs/2202.06934) | Fully supervised detector with tiling | Yes | No | Explicit tiled high-res inference | Medium | Practical small-defect recovery baseline | Increases calls/latency and may amplify false positives. |
| [OpenDet](https://openaccess.thecvf.com/content/CVPR2022/papers/Han_Expanding_Low-Density_Latent_Regions_for_Open-Set_Object_Detection_CVPR_2022_paper.html) | Supervised open-set detector | Yes | Unknown object flag | Detector-dependent | Medium | Explicit unknown rejection | Unknown object ≠ unseen defect; external implementation burden. |
| [DINOv2 prototypes](https://mlanthology.org/tmlr/2024/oquab2024tmlr-dinov2/) | Frozen self-supervised embeddings | Few-shot prototype label | OOD distance | ViT patches | Low-medium | Product-ID/few-shot representation candidate | No industrial defect guarantee; high memory/cost. |
| [SAM-assisted ROI](https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html) | Promptable segmentation aid | Indirectly | No | Object/ROI mask | Low for real-time | Can isolate part/fixture offline | It is not a defect detector. |
| [Grounding DINO](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06319.pdf) | Text-guided open-set detector | Product/part terms | Novel object terms | Detector-dependent | Low-medium | Possible product/fixture localisation | Fine defects and logical anomalies are poor text-grounding targets. |
| [SPot-the-Difference](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136900389.pdf) | AD-specific self-supervised pretraining | No | Yes | Feature-dependent | Medium | Broadens anomaly representation beyond ImageNet | Pretraining transfer must be assessed separately from direct data augmentation. |

## What existing systems already do better

1. **Leakage-free benchmark methodology:** established papers fix evaluation splits and do not optimise their headline test operating point on the same labels.
2. **Latency-aware model design:** EfficientAD and RD++ directly study accuracy versus latency; this project has scripts but no verified on-device result distribution.
3. **Few/zero-shot adaptation:** WinCLIP+, AnomalyCLIP, and FastRecon articulate the low-data setting rather than repeat scarce labelled images.
4. **Small-object handling:** SAHI establishes a direct tiling baseline; current V2/V3/V4 vary global image size but do not isolate the small-defect question.
5. **Unknown/open-set framing:** OpenDet and VLM anomaly methods explicitly allow unknown outcomes; current pipeline always lets PatchCore decide pass/fail and may return a blank defect label.

## What they still do not solve for an MSME inspection station

- Calibrated **joint** decision-making between known-defect localisation, anomaly score, and a review outcome under a fixed low-memory budget.
- Product/category misrouting and camera/lighting shift in a transparent deployable protocol.
- Rare fine-grained defect semantics when external “similar” data are visually or physically mismatched.
- Proven operator workflow: uncertainty, heatmap/localisation, provenance, data review, and retraining governance.

## Direct consequence

The recommended study should **not** claim to beat all systems. It should compare selected, reproducible baselines on a common protocol and show whether a calibrated selective policy reduces false acceptance of known/unknown anomalies at an acceptable review and latency cost.

