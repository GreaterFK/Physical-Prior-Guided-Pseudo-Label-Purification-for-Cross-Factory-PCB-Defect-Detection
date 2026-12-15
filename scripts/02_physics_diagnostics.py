import os
import math
import time
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(os.environ.get("PPGST_ROOT", "."))
OUT_DIR = ROOT / "RouteK_B_CrossFactory" / "metrics" / "narrow1_physics_gate"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEV_IMG_DIR = ROOT / "RouteK_B_CrossFactory" / "data" / "dspcb_dev_diag" / "images"
DEV_LBL_DIR = ROOT / "RouteK_B_CrossFactory" / "data" / "dspcb_dev_diag" / "labels"

FULL_MODELS = {
    42: ROOT / "RouteK_V2" / "runs" / "bd_b100_full_s42" / "weights" / "best.pt",
    1024: ROOT / "RouteK_V2" / "runs" / "bd_b100_full_s1024" / "weights" / "best.pt",
    2026: ROOT / "RouteK_V2" / "runs" / "bd_b100_full_s2026" / "weights" / "best.pt",
}

PCB_CLASSES = [
    "mouse_bite", "missing_copper", "scratch", "spurious_copper",
    "copper_burr", "stain", "short", "open"
]
DSPCB_CLASSES = [
    "SH_Short", "SP_Spur", "SC_SpuriousCopper", "OP_Open",
    "MB_MouseBite", "HB_HoleBreakout", "CS_ConductorScratch",
    "CFO_ConductorForeignObj", "BMFO_BaseMatForeignObj"
]
CORE4_DS_TO_PCB = {0: 6, 2: 3, 3: 7, 4: 0}
CORE4_PCB_IDS = sorted(CORE4_DS_TO_PCB.values())  # [0, 3, 6, 7]
BASE_CONF = 0.50


def read_yolo_labels(p: Path):
    if not p.exists():
        return []
    txt = p.read_text(encoding="utf-8", errors="ignore").strip()
    if not txt:
        return []
    out = []
    for line in txt.splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            out.append((int(float(parts[0])), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return out


def box_iou_matrix(boxes1, boxes2):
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


def compute_auroc(y_true, y_score):
    """y_true: binary (1=contamination/positive to reject, 0=clean TP)."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    n1 = int((y_true == 1).sum())
    n0 = int((y_true == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # Handle ties via average rank
    uniq, inv, cnts = np.unique(y_score, return_inverse=True, return_counts=True)
    if np.any(cnts > 1):
        for u_idx in np.where(cnts > 1)[0]:
            m = (inv == u_idx)
            ranks[m] = ranks[m].mean()
    sum_r1 = ranks[y_true == 1].sum()
    return float((sum_r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def extract_image_physics_maps(im_bgr):
    """
    Self-normalized per-image copper/substrate segmentation and dark circular hole map.
    Zero hardcoded board color constants.
    """
    H, W = im_bgr.shape[:2]
    lab = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    L_u8 = np.clip(L, 0, 255).astype(np.uint8)
    # Otsu threshold on image luminance -> brighter region = copper traces/pads
    otsu_thr, copper_mask = cv2.threshold(L_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    copper_bool = copper_mask > 0

    # Median Lab color of the board's own copper & substrate
    if copper_bool.sum() >= 20:
        copper_lab_med = np.median(lab[copper_bool], axis=0)
    else:
        copper_lab_med = np.median(lab.reshape(-1, 3), axis=0)
    if (~copper_bool).sum() >= 20:
        sub_lab_med = np.median(lab[~copper_bool], axis=0)
    else:
        sub_lab_med = np.median(lab.reshape(-1, 3), axis=0)

    # Connected components of copper mask (for trace attachment check)
    num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(copper_mask, connectivity=8)

    # Detect dark circular drill holes (for HB_HoleBreakout context check):
    # Drill holes are very dark compact circular blobs (typically darker than substrate or inside/touching copper pad)
    dark_thr = min(float(np.percentile(L, 12)), float(otsu_thr) * 0.55)
    dark_u8 = (L <= dark_thr).astype(np.uint8) * 255
    # Mild morphological open to remove 1px noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dark_clean = cv2.morphologyEx(dark_u8, cv2.MORPH_OPEN, kernel)
    n_h, h_lbls, h_stats, h_cent = cv2.connectedComponentsWithStats(dark_clean, connectivity=8)
    holes = []  # list of (cx, cy, radius, circularity, area)
    for k in range(1, n_h):
        area = float(h_stats[k, cv2.CC_STAT_AREA])
        bw = float(h_stats[k, cv2.CC_STAT_WIDTH])
        bh = float(h_stats[k, cv2.CC_STAT_HEIGHT])
        if area < 35 or area > 0.35 * H * W:
            continue
        ar = max(bw / max(bh, 1.0), bh / max(bw, 1.0))
        if ar > 1.8:
            continue
        # Perimeter & circularity
        comp_mask = (h_lbls == k).astype(np.uint8)
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        perim = float(cv2.arcLength(contours[0], True))
        circ = (4.0 * math.pi * area) / max(perim * perim, 1e-6)
        if circ >= 0.45:
            rad = math.sqrt(area / math.pi)
            holes.append((float(h_cent[k, 0]), float(h_cent[k, 1]), rad, circ, area))

    return {
        "H": H, "W": W,
        "lab": lab, "L": L, "otsu_thr": float(otsu_thr),
        "copper_bool": copper_bool,
        "copper_lab_med": copper_lab_med,
        "sub_lab_med": sub_lab_med,
        "cc_labels": cc_labels,
        "cc_stats": cc_stats,
        "holes": holes,
    }


def extract_box_physics_features(pmap, xyxy):
    """
    Compute 3 zero-training, self-normalized physics features for a candidate predicted box:
      1) trace_attach_ratio (for SC vs SP):
         Fraction of box's copper pixels belonging to a large connected trace (area > 4 * box_area),
         plus ring_copper_ratio (fraction of copper on a 2px ring just outside the box).
      2) copper_chroma_dE (for SC vs BMFO):
         Color distance in Lab (a*, b*) and full Lab between the box's foreground pixels
         and the image's own median copper color.
      3) near_hole_score (for MB vs HB):
         Proximity of box center/edges to the nearest detected dark circular drill hole
         (normalized by hole radius: 1.0 if touching/inside hole rim, decays with distance).
    """
    H, W = pmap["H"], pmap["W"]
    x1 = int(np.clip(math.floor(xyxy[0]), 0, W - 1))
    y1 = int(np.clip(math.floor(xyxy[1]), 0, H - 1))
    x2 = int(np.clip(math.ceil(xyxy[2]), x1 + 1, W))
    y2 = int(np.clip(math.ceil(xyxy[3]), y1 + 1, H))
    box_area = max((x2 - x1) * (y2 - y1), 1)

    # 1) Topology / Trace Attachment (SC vs SP)
    sub_cc = pmap["cc_labels"][y1:y2, x1:x2]
    sub_cop = pmap["copper_bool"][y1:y2, x1:x2]
    n_cop_in = int(sub_cop.sum())
    if n_cop_in > 0:
        uniq_cc, cnts_cc = np.unique(sub_cc[sub_cop], return_counts=True)
        # Largest connected copper component intersecting the box
        max_ext_area = max(int(pmap["cc_stats"][cid, cv2.CC_STAT_AREA]) for cid in uniq_cc)
        attach_area_ratio = float(max_ext_area) / float(box_area)
        # Also fraction of copper pixels in box belonging to a component larger than 3x box_area
        large_pix = sum(int(cnt) for cid, cnt in zip(uniq_cc, cnts_cc) if pmap["cc_stats"][cid, cv2.CC_STAT_AREA] > 3.0 * box_area)
        large_trace_frac = float(large_pix) / float(n_cop_in)
    else:
        attach_area_ratio = 0.0
        large_trace_frac = 0.0

    # Ring around box (2px outer halo) copper fraction
    rx1, ry1 = max(0, x1 - 2), max(0, y1 - 2)
    rx2, ry2 = min(W, x2 + 2), min(H, y2 + 2)
    ring_mask = np.ones((ry2 - ry1, rx2 - rx1), dtype=bool)
    ring_mask[(y1 - ry1):(y2 - ry1), (x1 - rx1):(x2 - rx1)] = False
    ring_cop = pmap["copper_bool"][ry1:ry2, rx1:rx2][ring_mask]
    ring_copper_frac = float(ring_cop.mean()) if len(ring_cop) > 0 else 0.0

    # 2) Copper Chromatic Consistency (SC vs BMFO)
    # Take the top-50% brightest (or most copper-like) pixels inside the box to represent the defect foreground
    box_lab = pmap["lab"][y1:y2, x1:x2].reshape(-1, 3)
    box_L = box_lab[:, 0]
    fg_mask = box_L >= np.percentile(box_L, 50)
    fg_lab = box_lab[fg_mask] if fg_mask.sum() > 0 else box_lab
    fg_med = np.median(fg_lab, axis=0)
    cop_med = pmap["copper_lab_med"]
    sub_med = pmap["sub_lab_med"]
    # Chroma distance (a*, b*) to board copper, and full Lab distance to copper vs substrate
    dE_ab_copper = float(np.linalg.norm(fg_med[1:3] - cop_med[1:3]))
    dE_full_copper = float(np.linalg.norm(fg_med - cop_med))
    dL_copper = float(cop_med[0] - fg_med[0])  # positive if defect is darker than copper
    # Also fraction of box pixels classified as copper by Otsu
    box_copper_frac = float(n_cop_in) / float(box_area)

    # 3) Drill-Hole Proximity (MB vs HB)
    bcx = (x1 + x2) / 2.0
    bcy = (y1 + y2) / 2.0
    min_rim_dist = 999.0
    near_hole_score = 0.0
    for hcx, hcy, hrad, hcirc, harea in pmap["holes"]:
        d_center = math.hypot(bcx - hcx, bcy - hcy)
        d_rim = max(0.0, d_center - hrad)
        if d_rim < min_rim_dist:
            min_rim_dist = d_rim
        # High score when box center is right on/near the rim of a circular dark hole
        sc = math.exp(-d_rim / max(hrad * 0.8, 6.0)) * hcirc
        if sc > near_hole_score:
            near_hole_score = sc

    return {
        "box_copper_frac": round(box_copper_frac, 4),
        "ring_copper_frac": round(ring_copper_frac, 4),
        "large_trace_frac": round(large_trace_frac, 4),
        "attach_log_ratio": round(math.log1p(attach_area_ratio), 4),
        "dE_ab_copper": round(dE_ab_copper, 3),
        "dE_full_copper": round(dE_full_copper, 3),
        "dL_copper": round(dL_copper, 3),
        "min_hole_rim_dist": round(min_rim_dist, 2),
        "near_hole_score": round(near_hole_score, 4),
    }


def predict_all(model, paths, imgsz=640, batch=8):
    out = []
    for start in range(0, len(paths), batch):
        chunk = paths[start:start + batch]
        results = model.predict(chunk, imgsz=imgsz, conf=0.001, iou=0.70, max_det=300, verbose=False)
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                out.append(np.zeros((0, 6), dtype=np.float32))
            else:
                cls = r.boxes.cls.cpu().numpy().reshape(-1, 1)
                cf = r.boxes.conf.cpu().numpy().reshape(-1, 1)
                xyxy = r.boxes.xyxy.cpu().numpy()
                out.append(np.hstack([cls, cf, xyxy]).astype(np.float32))
    return out


def main():
    t0 = time.time()
    imgs = sorted([p for p in DEV_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    paths = [str(p) for p in imgs]
    print(f"Loading dev_diag ({len(imgs)} imgs) and precomputing self-normalized physics maps ...")

    pmaps = []
    gts_c4, gts_unm = [], []
    for p in imgs:
        im = cv2.imread(str(p))
        H, W = im.shape[:2]
        pmaps.append(extract_image_physics_maps(im))
        gm, gu = [], []
        for c, cx, cy, w, h in read_yolo_labels(DEV_LBL_DIR / f"{p.stem}.txt"):
            x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
            if c in CORE4_DS_TO_PCB:
                gm.append([CORE4_DS_TO_PCB[c], x1, y1, x2, y2])
            else:
                gu.append([c, x1, y1, x2, y2])
        gts_c4.append(np.asarray(gm, dtype=np.float32) if gm else np.zeros((0, 5), dtype=np.float32))
        gts_unm.append(np.asarray(gu, dtype=np.float32) if gu else np.zeros((0, 5), dtype=np.float32))
    print(f"Physics maps ready in {time.time() - t0:.1f}s")

    all_box_rows = []
    for seed, wpath in FULL_MODELS.items():
        print(f"Extracting candidate pseudo-boxes (conf>={BASE_CONF}) & physics features for seed={seed} ...")
        model = YOLO(str(wpath))
        preds_all = predict_all(model, paths, imgsz=640, batch=8)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for img_idx, (gm, gu, pr, pm) in enumerate(zip(gts_c4, gts_unm, preds_all, pmaps)):
            pc = pr[(np.isin(pr[:, 0], CORE4_PCB_IDS)) & (pr[:, 1] >= BASE_CONF)] if len(pr) > 0 else np.zeros((0, 6))
            if len(pc) == 0:
                continue
            order = np.argsort(-pc[:, 1])
            pc = pc[order]
            matched_g = np.zeros(len(gm), dtype=bool)
            im_ = box_iou_matrix(pc[:, 2:6], gm[:, 1:5]) if len(gm) > 0 else np.zeros((len(pc), 0))
            iu_ = box_iou_matrix(pc[:, 2:6], gu[:, 1:5]) if len(gu) > 0 else np.zeros((len(pc), 0))

            for i in range(len(pc)):
                pcls = int(pc[i, 0])
                pconf = float(pc[i, 1])
                xyxy = pc[i, 2:6]

                best_same_iou, best_same_j = -1.0, -1
                if len(gm) > 0:
                    sidx = np.where(gm[:, 0] == pcls)[0]
                    if len(sidx) > 0:
                        bj = sidx[int(np.argmax(im_[i, sidx]))]
                        best_same_iou, best_same_j = float(im_[i, bj]), int(bj)
                if best_same_iou >= 0.50 and not matched_g[best_same_j]:
                    matched_g[best_same_j] = True
                    status = "TP"
                    unm_cls = "NONE"
                else:
                    max_m = float(im_[i].max()) if im_.shape[1] > 0 else 0.0
                    max_u = float(iu_[i].max()) if iu_.shape[1] > 0 else 0.0
                    best_u_cls = DSPCB_CLASSES[int(gu[int(np.argmax(iu_[i])), 0])] if iu_.shape[1] > 0 else "NONE"
                    if max_m >= 0.50:
                        status = "FP_core4_cls_dup"
                        unm_cls = "NONE"
                    elif max_u >= 0.50:
                        status = "FP_unm_ge05"
                        unm_cls = best_u_cls
                    elif max_m >= 0.10:
                        status = "FP_core4_loc"
                        unm_cls = "NONE"
                    elif max_u >= 0.10:
                        status = "FP_unm_01_05"
                        unm_cls = best_u_cls
                    else:
                        status = "FP_pure_bkg"
                        unm_cls = "NONE"

                feats = extract_box_physics_features(pm, xyxy)
                all_box_rows.append({
                    "seed": seed, "img_idx": img_idx, "stem": imgs[img_idx].stem,
                    "pred_class": PCB_CLASSES[pcls], "conf": round(pconf, 4),
                    "status": status, "unmapped_cls": unm_cls,
                    **feats,
                })

    df = pd.DataFrame(all_box_rows)
    df.to_csv(OUT_DIR / "narrow1_candidate_boxes_with_physics.csv", index=False)

    # ---------------- 1. Separability AUROC Audit (Zero-Training) ----------------
    print("\n================ 1. ZERO-TRAINING PHYSICS FEATURE SEPARABILITY (AUROC, 3-seed mean) ================")
    auroc_rows = []
    # (a) spurious_copper: TP vs SP_Spur (ge05), TP vs BMFO (ge05), TP vs ALL unmapped (ge05)
    sc_feats = ["ring_copper_frac", "large_trace_frac", "attach_log_ratio", "dE_ab_copper", "dE_full_copper", "dL_copper", "box_copper_frac", "conf"]
    mb_feats = ["near_hole_score", "min_hole_rim_dist", "ring_copper_frac", "dE_full_copper", "conf"]

    for seed in FULL_MODELS.keys():
        dfs = df[(df["seed"] == seed) & (df["pred_class"] == "spurious_copper")]
        for tag, mask_pos in [
            ("SC: TP vs SP_Spur(ge05)", (dfs["status"] == "FP_unm_ge05") & (dfs["unmapped_cls"] == "SP_Spur")),
            ("SC: TP vs BMFO(ge05)", (dfs["status"] == "FP_unm_ge05") & (dfs["unmapped_cls"] == "BMFO_BaseMatForeignObj")),
            ("SC: TP vs ALL_unmapped(ge05)", dfs["status"] == "FP_unm_ge05"),
        ]:
            sub = dfs[(dfs["status"] == "TP") | mask_pos]
            y = (sub["status"] != "TP").astype(int).to_numpy()
            for fn in sc_feats:
                au = compute_auroc(y, sub[fn].to_numpy())
                auroc_rows.append({"seed": seed, "task": tag, "feature": fn, "auroc": round(au, 4), "auroc_abs": round(max(au, 1.0 - au), 4)})

        dfm = df[(df["seed"] == seed) & (df["pred_class"] == "mouse_bite")]
        for tag, mask_pos in [
            ("MB: TP vs HB(01_05)", (dfm["status"] == "FP_unm_01_05") & (dfm["unmapped_cls"] == "HB_HoleBreakout")),
            ("MB: TP vs ALL_unmapped(ge01)", dfm["status"].isin(["FP_unm_ge05", "FP_unm_01_05"])),
        ]:
            sub = dfm[(dfm["status"] == "TP") | mask_pos]
            y = (sub["status"] != "TP").astype(int).to_numpy()
            for fn in mb_feats:
                au = compute_auroc(y, sub[fn].to_numpy())
                auroc_rows.append({"seed": seed, "task": tag, "feature": fn, "auroc": round(au, 4), "auroc_abs": round(max(au, 1.0 - au), 4)})

    df_au = pd.DataFrame(auroc_rows)
    df_au.to_csv(OUT_DIR / "narrow1_physics_auroc.csv", index=False)
    print(df_au.groupby(["task", "feature"])[["auroc", "auroc_abs"]].mean().round(4).to_string())

    # ---------------- 2. Matched-Retention-Count Gate Evaluation vs Pure Confidence ----------------
    # Test simple, fixed, physically-motivated rules (NO per-seed tuning!) and compare directly against
    # Pure Confidence filtering at the EXACT SAME retained pseudo-box count K!
    print("\n================ 2. PREREGISTERED GATE TEST (Physics Filter vs Matched-Count Conf Filter) ================")
    gate_rows = []
    # Define fixed physically-motivated rejection rules (applied ONLY to SC and MB; short/open untouched!):
    #   Rule_SC_attach: reject SC if ring_copper_frac >= 0.45 (surrounded by copper -> attached Spur, not isolated SC)
    #   Rule_SC_chroma: reject SC if dE_full_copper >= 35.0 or box_copper_frac <= 0.10 (non-copper BMFO on dark substrate)
    #   Rule_MB_hole:   reject MB if near_hole_score >= 0.45 (sitting right on a circular dark drill-hole rim -> HB)
    # Also test a conservative & moderate threshold set to inspect the TP-recall vs contamination-reduction frontier!
    RULE_SETS = [
        ("R1_conservative", {"sc_ring": 0.55, "sc_dE": 45.0, "sc_min_cop": 0.05, "mb_hole": 0.55}),
        ("R2_moderate",     {"sc_ring": 0.40, "sc_dE": 35.0, "sc_min_cop": 0.10, "mb_hole": 0.40}),
        ("R3_strong",       {"sc_ring": 0.30, "sc_dE": 28.0, "sc_min_cop": 0.15, "mb_hole": 0.25}),
    ]

    for rname, rp in RULE_SETS:
        for seed in FULL_MODELS.keys():
            ds = df[df["seed"] == seed].copy().reset_index(drop=True)
            n_tot = len(ds)
            n_tp_base = int((ds["status"] == "TP").sum())
            is_target_contam = (
                ((ds["pred_class"] == "spurious_copper") & (ds["status"] == "FP_unm_ge05") & (ds["unmapped_cls"].isin(["SP_Spur", "BMFO_BaseMatForeignObj"]))) |
                ((ds["pred_class"] == "mouse_bite") & (ds["status"] == "FP_unm_01_05") & (ds["unmapped_cls"] == "HB_HoleBreakout"))
            )
            is_any_unm = ds["status"].isin(["FP_unm_ge05", "FP_unm_01_05"])
            n_tcontam_base = int(is_target_contam.sum())
            n_any_unm_base = int(is_any_unm.sum())

            # Physics rejection mask
            rej_sc = (ds["pred_class"] == "spurious_copper") & (
                (ds["ring_copper_frac"] >= rp["sc_ring"]) |
                (ds["dE_full_copper"] >= rp["sc_dE"]) |
                (ds["box_copper_frac"] <= rp["sc_min_cop"])
            )
            rej_mb = (ds["pred_class"] == "mouse_bite") & (ds["near_hole_score"] >= rp["mb_hole"])
            keep_phys = ~(rej_sc | rej_mb)
            K = int(keep_phys.sum())

            # Matched-count pure confidence filter (keep top-K by conf)
            top_k_idx = ds["conf"].nlargest(K).index
            keep_conf = ds.index.isin(top_k_idx)

            def summarize(mask, label):
                sub = ds[mask]
                tp_k = int((sub["status"] == "TP").sum())
                tc_k = int(is_target_contam[mask].sum())
                au_k = int(is_any_unm[mask].sum())
                tp_rec_drop_pp = 100.0 * (n_tp_base - tp_k) / max(n_tp_base, 1)
                tc_rate_base = 100.0 * n_tcontam_base / max(n_tot, 1)
                tc_rate_k = 100.0 * tc_k / max(len(sub), 1)
                tc_rel_drop_pct = 100.0 * (tc_rate_base - tc_rate_k) / max(tc_rate_base, 1e-9)
                au_rate_k = 100.0 * au_k / max(len(sub), 1)
                return {
                    "rule": rname, "seed": seed, "filter": label,
                    "n_kept": len(sub), "kept_pct": round(100.0 * len(sub) / max(n_tot, 1), 1),
                    "TP_kept": tp_k, "TP_prec_pct": round(100.0 * tp_k / max(len(sub), 1), 2),
                    "TP_rec_drop_pp": round(tp_rec_drop_pp, 2),
                    "target_contam_n": tc_k,
                    "target_contam_rate_pct": round(tc_rate_k, 2),
                    "target_contam_rel_drop_pct": round(tc_rel_drop_pct, 1),
                    "any_unm_rate_pct": round(au_rate_k, 2),
                }

            gate_rows.append(summarize(np.ones(n_tot, dtype=bool), "0_base_c050"))
            gate_rows.append(summarize(keep_phys, "1_physics_filter"))
            gate_rows.append(summarize(keep_conf, "2_matched_conf_filter"))

    df_gate = pd.DataFrame(gate_rows)
    df_gate.to_csv(OUT_DIR / "narrow1_gate_vs_matched_conf.csv", index=False)

    print(df_gate.groupby(["rule", "filter"])[["n_kept", "TP_prec_pct", "TP_rec_drop_pp", "target_contam_rate_pct", "target_contam_rel_drop_pct", "any_unm_rate_pct"]].mean().round(2).to_string())
    print("\n--- Per-seed check for R2_moderate ---")
    print(df_gate[df_gate["rule"] == "R2_moderate"][["seed", "filter", "n_kept", "TP_prec_pct", "TP_rec_drop_pp", "target_contam_rate_pct", "target_contam_rel_drop_pct"]].to_string(index=False))

    print(f"\nDone in {time.time() - t0:.1f}s. Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
