"""
Per-Image Relative Physical Priors and Offline Screening Rules (PPG-ST).

Implements Eqs. (3)-(7) and Algorithm 1 from the manuscript:
  - Per-image CIE Lab + Otsu adaptive copper/substrate segmentation (zero hardcoded board color constants)
  - 8-connected copper components {C_m}, board median copper chroma c_cu^(ab), and dark circular drill holes H(I)
  - Three relative scalar features:
      1. S_hole(b): drill-hole proximity (MB vs. HB)
      2. S_att(b) : copper-attachment log-area ratio (SC vs. SP)
      3. dE_ab(b) : relative Lab chromatic deviation from board copper (SC vs. BMFO)
  - On-demand extraction: images with only SH/OP candidates pass through without physical map computation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

DEFAULT_TAU_HOLE = 0.55
DEFAULT_TAU_ATT = 4.50
DEFAULT_TAU_DE = 22.0


def extract_image_physics_maps(im_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Extract per-image relative physical structures in CIE Lab space (Eq. 3).

    Args:
        im_bgr: Input BGR uint8 image (H, W, 3) at native ROI resolution.

    Returns:
        Dictionary containing copper mask, 8-CC labels/stats, board median copper chroma,
        and detected dark circular drill holes H(I).
    """
    h, w = im_bgr.shape[:2]
    lab = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_chan = lab[:, :, 0]
    l_u8 = np.clip(l_chan, 0, 255).astype(np.uint8)

    otsu_thr, copper_mask = cv2.threshold(
        l_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    copper_bool = copper_mask > 0

    if int(copper_bool.sum()) >= 20:
        copper_lab_med = np.median(lab[copper_bool], axis=0)
    else:
        copper_lab_med = np.median(lab.reshape(-1, 3), axis=0)

    _, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(
        copper_mask, connectivity=8
    )

    # Dark circular drill holes H(I) via Eq. (3)
    dark_thr = min(float(np.percentile(l_chan, 12)), float(otsu_thr) * 0.55)
    dark_u8 = (l_chan <= dark_thr).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dark_clean = cv2.morphologyEx(dark_u8, cv2.MORPH_OPEN, kernel)
    n_h, h_lbls, h_stats, h_cent = cv2.connectedComponentsWithStats(
        dark_clean, connectivity=8
    )

    holes: List[Tuple[float, float, float, float, float]] = []
    for k in range(1, n_h):
        area = float(h_stats[k, cv2.CC_STAT_AREA])
        bw = float(h_stats[k, cv2.CC_STAT_WIDTH])
        bh = float(h_stats[k, cv2.CC_STAT_HEIGHT])
        if area < 35.0 or area > 0.35 * h * w:
            continue
        aspect = max(bw / max(bh, 1.0), bh / max(bw, 1.0))
        if aspect > 1.8:
            continue
        comp_mask = (h_lbls == k).astype(np.uint8)
        contours, _ = cv2.findContours(
            comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if not contours:
            continue
        perim = float(cv2.arcLength(contours[0], True))
        circ = (4.0 * math.pi * area) / max(perim * perim, 1e-6)
        if circ >= 0.45:
            rad = math.sqrt(area / math.pi)
            holes.append((float(h_cent[k, 0]), float(h_cent[k, 1]), rad, circ, area))

    return {
        "H": h,
        "W": w,
        "lab": lab,
        "otsu_thr": float(otsu_thr),
        "copper_bool": copper_bool,
        "copper_lab_med": copper_lab_med,
        "cc_labels": cc_labels,
        "cc_stats": cc_stats,
        "holes": holes,
    }


def extract_box_physics_features(
    pmap: Dict[str, Any], xyxy: Sequence[float]
) -> Dict[str, float]:
    """
    Compute the 3 relative physical features (Eqs. 4-6) for one candidate box [x1, y1, x2, y2].
    """
    h, w = pmap["H"], pmap["W"]
    x1 = int(np.clip(math.floor(xyxy[0]), 0, w - 1))
    y1 = int(np.clip(math.floor(xyxy[1]), 0, h - 1))
    x2 = int(np.clip(math.ceil(xyxy[2]), x1 + 1, w))
    y2 = int(np.clip(math.ceil(xyxy[3]), y1 + 1, h))
    box_area = max((x2 - x1) * (y2 - y1), 1)

    # 1) Copper-attachment log-area ratio S_att (Eq. 5)
    sub_cc = pmap["cc_labels"][y1:y2, x1:x2]
    sub_cop = pmap["copper_bool"][y1:y2, x1:x2]
    if int(sub_cop.sum()) > 0:
        uniq_cc = np.unique(sub_cc[sub_cop])
        max_cc_area = max(int(pmap["cc_stats"][cid, cv2.CC_STAT_AREA]) for cid in uniq_cc)
        s_att = math.log(1.0 + float(max_cc_area) / float(box_area))
    else:
        s_att = 0.0

    # 2) Relative Lab chromatic deviation dE_ab (Eq. 6)
    box_lab = pmap["lab"][y1:y2, x1:x2].reshape(-1, 3)
    box_l = box_lab[:, 0]
    fg_mask = box_l >= np.percentile(box_l, 50)
    fg_lab = box_lab[fg_mask] if int(fg_mask.sum()) > 0 else box_lab
    fg_med = np.median(fg_lab, axis=0)
    de_ab = float(np.linalg.norm(fg_med[1:3] - pmap["copper_lab_med"][1:3]))

    # 3) Drill-hole proximity S_hole (Eq. 4)
    bcx = 0.5 * (x1 + x2)
    bcy = 0.5 * (y1 + y2)
    s_hole = 0.0
    for hcx, hcy, hrad, hcirc, _ in pmap["holes"]:
        d_rim = max(0.0, math.hypot(bcx - hcx, bcy - hcy) - hrad)
        score = hcirc * math.exp(-d_rim / max(0.8 * hrad, 6.0))
        if score > s_hole:
            s_hole = score

    return {
        "S_hole": float(s_hole),
        "S_att": float(s_att),
        "dE_ab": float(de_ab),
    }


def screen_candidate_box(
    cls_name: str,
    feats: Optional[Dict[str, float]],
    tau_hole: float = DEFAULT_TAU_HOLE,
    tau_att: float = DEFAULT_TAU_ATT,
    tau_de: float = DEFAULT_TAU_DE,
) -> bool:
    """
    Evaluate binary class-specific screening function G(b, c_hat) in {0, 1} (Eq. 7).

    Args:
        cls_name: Canonical class name ('mouse_bite'/'MB', 'spurious_copper'/'SC',
                  'short'/'SH', or 'open'/'OP').
        feats: Output of extract_box_physics_features (may be None for SH/OP pass-through).
    """
    key = cls_name.strip().lower()
    if key in ("mouse_bite", "mb"):
        assert feats is not None
        return feats["S_hole"] < tau_hole
    if key in ("spurious_copper", "sc"):
        assert feats is not None
        return (feats["S_att"] < tau_att) and (feats["dE_ab"] < tau_de)
    if key in ("short", "sh", "open", "op"):
        return True
    raise ValueError(f"Unsupported Core-4 class name: {cls_name}")


def filter_image_candidates(
    im_bgr: np.ndarray,
    candidates: Sequence[Tuple[Sequence[float], str, float]],
    tau_hole: float = DEFAULT_TAU_HOLE,
    tau_att: float = DEFAULT_TAU_ATT,
    tau_de: float = DEFAULT_TAU_DE,
) -> List[Tuple[Sequence[float], str, float]]:
    """
    Offline physical-prior purification for one image (Algorithm 1, Steps 7-21).
    Skips CIE Lab / Otsu extraction if all candidates belong to SH or OP.

    Args:
        im_bgr: BGR uint8 image.
        candidates: List of (xyxy, cls_name, conf) tuples already filtered by conf >= tau_conf.

    Returns:
        Retained (xyxy, cls_name, conf) tuples where G(b, c_hat) == 1.
    """
    if not candidates:
        return []

    needs_physics = any(
        c_name.strip().lower() in ("mouse_bite", "mb", "spurious_copper", "sc")
        for _, c_name, _ in candidates
    )
    pmap = extract_image_physics_maps(im_bgr) if needs_physics else None

    retained: List[Tuple[Sequence[float], str, float]] = []
    for xyxy, cls_name, conf in candidates:
        key = cls_name.strip().lower()
        if key in ("short", "sh", "open", "op"):
            retained.append((xyxy, cls_name, conf))
            continue
        assert pmap is not None
        feats = extract_box_physics_features(pmap, xyxy)
        if screen_candidate_box(
            cls_name, feats, tau_hole=tau_hole, tau_att=tau_att, tau_de=tau_de
        ):
            retained.append((xyxy, cls_name, conf))
    return retained
