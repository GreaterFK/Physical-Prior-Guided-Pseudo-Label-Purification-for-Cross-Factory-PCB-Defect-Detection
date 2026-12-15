"""
Evaluation Metrics for Partially Overlapping Cross-Factory PCB Detection.

Implements:
  - Ultralytics 8.4.202 parity 101-point AP50 with vertical drop-to-zero sentinel
  - P1 (Strict Operational) and P2 (Isolated Diagnostic, ignore unmapped IoU >= 0.10) protocols
  - Contamination metrics (r_unm, r_tgt, r_{HB->MB}, r_{SP/BMFO->SC}) via Eq. (2)
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between (N, 4) and (M, 4) xyxy boxes."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    b1 = boxes1[:, None, :]
    b2 = boxes2[None, :, :]
    ix1 = np.maximum(b1[..., 0], b2[..., 0])
    iy1 = np.maximum(b1[..., 1], b2[..., 1])
    ix2 = np.minimum(b1[..., 2], b2[..., 2])
    iy2 = np.minimum(b1[..., 3], b2[..., 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    a1 = np.maximum(0.0, b1[..., 2] - b1[..., 0]) * np.maximum(0.0, b1[..., 3] - b1[..., 1])
    a2 = np.maximum(0.0, b2[..., 2] - b2[..., 0]) * np.maximum(0.0, b2[..., 3] - b2[..., 1])
    return inter / (a1 + a2 - inter + 1e-9)


_TRAPZ = getattr(np, "trapezoid", np.trapz)


def compute_ap_ultralytics(recall: np.ndarray, precision: np.ndarray) -> float:
    """
    101-point interpolated AP matching Ultralytics 8.4.202 `compute_ap`.
    Includes dual end sentinels ([recall[-1], 1.0], [0.0, 0.0]) so precision drops vertically after max recall.
    """
    if len(recall) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(_TRAPZ(np.interp(x, mrec, mpre), x))


def compute_p1_p2_ap(
    preds_by_img: Dict[str, List[Tuple[np.ndarray, float]]],
    gt_shared_by_img: Dict[str, np.ndarray],
    gt_unmapped_by_img: Dict[str, np.ndarray],
    iou_thr: float = 0.50,
    ignore_unm_iou: float = 0.10,
) -> Tuple[float, float]:
    """
    Compute per-class AP50 under P1 (strict) and P2 (ignore unmapped overlap) for one shared class.
    """
    flat_preds: List[Tuple[float, str, np.ndarray]] = []
    n_gt = 0
    for img_id, gts in gt_shared_by_img.items():
        n_gt += len(gts)
    if n_gt == 0:
        return 0.0, 0.0

    for img_id, plist in preds_by_img.items():
        for box, conf in plist:
            flat_preds.append((float(conf), img_id, np.asarray(box, dtype=np.float32)))
    flat_preds.sort(key=lambda x: -x[0])

    if not flat_preds:
        return 0.0, 0.0

    matched = {img_id: np.zeros(len(gts), dtype=bool) for img_id, gts in gt_shared_by_img.items()}
    tp_p1 = np.zeros(len(flat_preds), dtype=np.float64)
    fp_p1 = np.zeros(len(flat_preds), dtype=np.float64)
    tp_p2 = np.zeros(len(flat_preds), dtype=np.float64)
    fp_p2 = np.zeros(len(flat_preds), dtype=np.float64)

    for i, (_, img_id, box) in enumerate(flat_preds):
        gts = gt_shared_by_img.get(img_id, np.zeros((0, 4), dtype=np.float32))
        unms = gt_unmapped_by_img.get(img_id, np.zeros((0, 4), dtype=np.float32))
        b_arr = box[None, :]

        best_iou = 0.0
        best_j = -1
        all_shared_max_iou = 0.0
        if len(gts) > 0:
            ious = box_iou_matrix(b_arr, gts)[0]
            all_shared_max_iou = float(ious.max())
            for j in np.argsort(-ious):
                if not matched[img_id][j]:
                    best_iou = float(ious[j])
                    best_j = int(j)
                    break

        if best_iou >= iou_thr and best_j >= 0:
            matched[img_id][best_j] = True
            tp_p1[i] = 1.0
            tp_p2[i] = 1.0
        else:
            fp_p1[i] = 1.0
            unm_max_iou = float(box_iou_matrix(b_arr, unms)[0].max()) if len(unms) > 0 else 0.0
            is_ignored = (unm_max_iou >= ignore_unm_iou) and (unm_max_iou >= all_shared_max_iou)
            if not is_ignored:
                fp_p2[i] = 1.0

    def _ap(tp: np.ndarray, fp: np.ndarray) -> float:
        tp_c = np.cumsum(tp)
        fp_c = np.cumsum(fp)
        rec = tp_c / max(n_gt, 1)
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-12)
        return compute_ap_ultralytics(rec, prec)

    return _ap(tp_p1, fp_p1), _ap(tp_p2, fp_p2)


def compute_contamination_stats(
    n_shared: int,
    n_unmapped: int,
    n_hb_to_mb: int,
    n_sp_bmfo_to_sc: int,
    n_mb: int,
    n_sc: int,
) -> Dict[str, float]:
    """Compute r_unm, r_tgt, r_{HB->MB}, and r_{SP/BMFO->SC} in percentages (Eq. 2)."""
    n_tgt = n_hb_to_mb + n_sp_bmfo_to_sc
    return {
        "r_unm_pct": 100.0 * n_unmapped / max(n_shared, 1),
        "r_tgt_pct": 100.0 * n_tgt / max(n_shared, 1),
        "r_HB_to_MB_pct": 100.0 * n_hb_to_mb / max(n_mb, 1),
        "r_SP_BMFO_to_SC_pct": 100.0 * n_sp_bmfo_to_sc / max(n_sc, 1),
    }
