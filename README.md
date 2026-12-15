# Physical-Prior-Guided Pseudo-Label Purification for Partially Overlapping Cross-Factory PCB Defect Detection (PPG-ST)

Official codebase for **PPG-ST**, an offline, training-free physical-prior pseudo-label purification framework for lightweight single-stage detectors under bidirectional partial-overlap cross-factory PCB defect domain shift.

<p align="center">
  <img src="assets/fig2_pipeline.png" width="92%" alt="PPG-ST Framework"/>
</p>

## Key Highlights

- **Zero Network Modification & Zero Extra Online Overhead**: All physical screening runs strictly offline before self-training. Deployed YOLO11n retains **96.4 FPS** (on NVIDIA GTX 1650, 4 GB VRAM) with zero extra parameters or FLOPs.
- **Per-Image Relative Physics (No Hardcoded Board Colors)**: Uses per-image CIE Lab + Otsu adaptive copper/substrate masks to compute three scale-consistent relative features:
  1. **Drill-hole proximity** $S_{\mathrm{hole}}(b) < 0.55$ on `MB` (`mouse_bite`) to reject `HB` (`HoleBreakout`) contamination (AUROC **0.926** vs. confidence **0.572**);
  2. **Copper-attachment log-area ratio** $S_{\mathrm{att}}(b) < 4.50$ on `SC` (`spurious_copper`) to reject trace-attached `SP` (`Spur`) contamination (AUROC **0.878**);
  3. **Relative Lab chromatic deviation** $\Delta E_{ab}(b) < 22.0$ on `SC` to reject non-copper foreign objects `BMFO` (`BaseMatForeignObj`).
  - `SH` (`short`) and `OP` (`open`) pass through directly (`G(b, c_hat) = 1`) to preserve recall.
- **Strong Empirical Gains Under Leakage-Free Sealed Evaluation**:
  - Reduces pseudo-label targeted contamination by **44.8%** (`13.86% -> 7.65%`) and sealed detection targeted contamination by **26.1%** (`27.31% -> 20.18%`, Bootstrap 95% CI `[-8.29, -6.00]` pp);
  - Improves strict operational mAP@50 (**P1**) to **26.30%** (`+2.44` pp over `Conf ST`, consistent `3/3` seeds), outperforming equal-budget `TTA` and `CBST` and winning **12/12** board-family subgroup tests (`S, Y, NO_PREFIX, E` across 3 seeds);
  - Transfers zero-tuning to **YOLOv8n**, **YOLO11s**, **Faster R-CNN**, and enters a low-trigger safe state (**0.76%** trigger rate, **99.54%** true-defect retention, **0** empty-board false positives) in reverse transfer (`DsPCBSD+ -> PCB-IND`).

## Repository Structure

```text
.
├── assets/
│   └── fig2_pipeline.png                # Framework overview
├── configs/
│   └── ppg_st_frozen_priors.yaml        # Frozen Core-4 mapping, thresholds, and eval protocol
├── ppg_st/
│   ├── __init__.py
│   ├── physics_priors.py                # Standalone Eqs. (3)-(7) & Algorithm 1 implementation
│   └── eval_metrics.py                  # Ultralytics 8.4.202 parity AP50, P1/P2, contamination stats
├── scripts/
│   ├── 01_dedup_and_splits.py           # dHash <= 4 deduplication & batch-disjoint splits
│   ├── 02_physics_diagnostics.py        # Zero-training physical prior AUROC & failure diagnosis
│   ├── 03_ppg_st_train_and_confirm.py   # PPG-ST & Conf ST (Matched-K, 1:1 source replay)
│   ├── 04_ablation_5arm.py              # 5-arm orthogonal component ablation
│   ├── 05_baselines_tta_cbst.py         # Equal-budget TTA & CBST baselines
│   ├── 06_rand_drop_control.py          # Class/image-matched random-drop control (Arm1e)
│   ├── 07_step2_controls_fewshot_sens.py# Drop-MB/SC, pure-source cal., few-shot & sensitivity
│   ├── 08_cross_detector_yolov8n.py     # Cross-detector generalization (YOLOv8n)
│   ├── 09_cross_scale_yolo11s.py        # Cross-scale anti-degradation (YOLO11s)
│   ├── 10_fasterrcnn_cross_paradigm.py  # Two-stage Faster R-CNN cross-paradigm check
│   ├── 10b_fasterrcnn_v2_official_eval.py # Faster R-CNN official AP50 v2 evaluation
│   ├── 11a_reverse_phase1_source_diag.py# Reverse transfer phase-1 low-trigger source audit
│   ├── 11_reverse_safety_audit.py       # Reverse transfer safety audit (DsPCBSD+ -> PCB-IND)
│   └── 12_official_ap_v2_audit.py       # Unified Ultralytics 8.4.202 official AP50 re-evaluation
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/GreaterFK/Physical-Prior-Guided-Pseudo-Label-Purification-for-Cross-Factory-PCB-Defect-Detection.git
cd Physical-Prior-Guided-Pseudo-Label-Purification-for-Cross-Factory-PCB-Defect-Detection
pip install -r requirements.txt
```

## Datasets

Both public industrial PCB defect benchmarks must be downloaded from their official repositories:

1. **PCB-IND (Source Domain)**:
   - Dataset (Zenodo): [https://doi.org/10.5281/zenodo.19723114](https://doi.org/10.5281/zenodo.19723114)
   - Data Descriptor (*Scientific Data*, 2026): [https://doi.org/10.1038/s41597-026-07684-4](https://doi.org/10.1038/s41597-026-07684-4)
2. **DsPCBSD+ (Target Domain)**:
   - Dataset (Figshare): [https://doi.org/10.6084/m9.figshare.24970329](https://doi.org/10.6084/m9.figshare.24970329)
   - Data Descriptor (*Scientific Data*, 2024): [https://doi.org/10.1038/s41597-024-03656-8](https://doi.org/10.1038/s41597-024-03656-8)

Set `PPGST_ROOT` to your workspace root containing the prepared datasets before running scripts in `scripts/`:

```bash
export PPGST_ROOT=/path/to/your/workspace
```

## Quickstart: Standalone Offline Pseudo-Label Screening

```python
import cv2
from ppg_st import filter_image_candidates

im_bgr = cv2.imread("sample_pcb_roi.jpg")
# Candidates from source teacher (xyxy, class_name, confidence >= 0.50)
candidates = [
    ([42.0, 58.0, 74.0, 90.0], "mouse_bite", 0.88),
    ([110.0, 120.0, 145.0, 152.0], "spurious_copper", 0.85),
    ([12.0, 30.0, 48.0, 62.0], "short", 0.87),
]

purified = filter_image_candidates(im_bgr, candidates)
print(f"Retained {len(purified)} / {len(candidates)} candidates")
```

## Main Results (`PCB-IND -> DsPCBSD+`, Sealed 2,000 Images, 3 Seeds, YOLO11n)

All metrics are evaluated under Ultralytics `8.4.202` official 101-point AP@50 with `NMS IoU = 0.60`:

| Method | P1 (%) ↑ | P2 (%) ↑ | Rec@0.25 (%) ↑ | $r_{\mathrm{tgt}}^{\mathrm{det}}$ (%) ↓ | $r_{\mathrm{unm}}^{\mathrm{det}}$ (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Arm0: Source` | 23.69±0.67 | 28.21±0.63 | 28.53±1.28 | 15.55±0.16 | 24.56±0.90 |
| `Arm1: Conf ST` | 23.86±1.25 | 31.54±1.51 | 34.94±1.21 | 27.31±0.60 | 40.83±1.26 |
| `Arm1b: TTA` | 24.74±0.87 | 32.06±1.33 | 33.90±1.63 | 25.99±0.60 | 39.31±0.32 |
| `Arm1c: CBST` | 24.96±0.58 | 31.83±0.47 | 34.24±1.47 | 26.16±2.42 | 38.78±2.46 |
| `Arm1e: Rand-Drop` | 23.85±2.95 | 30.73±3.68 | 35.60±1.97 | 25.45±1.68 | 39.01±1.73 |
| **`Arm2: PPG-ST (Ours)`** | **26.30±1.10** | **32.51±1.45** | **35.79±1.68** | **20.18±2.86** | **34.48±3.76** |

## Citation

This work is currently under peer review. Citation details will be updated upon publication.

## License

This project is released under the [MIT License](LICENSE).
