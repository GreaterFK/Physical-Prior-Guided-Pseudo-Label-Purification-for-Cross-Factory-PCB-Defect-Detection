import os
import gc
import sys
import json
import math
import time
import shutil
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(os.environ.get("PPGST_ROOT", "."))
EXP_ROOT = ROOT / "RouteK_B_CrossFactory"
DATA_ROOT = EXP_ROOT / "data"
CFG_ROOT = EXP_ROOT / "configs"
RUNS_ROOT = EXP_ROOT / "runs"
OUT_DIR = EXP_ROOT / "metrics" / "narrow1_capped_confirm"
for d in [RUNS_ROOT, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

PCB_FOLD1_ROOT = ROOT / "RouteK_V2" / "data" / "pcb_ind_batch_disjoint"
DSPCB_ORIG_LBL_TRAIN = ROOT / "DataSets-ABK" / "DsPCBSD+" / "Data_YOLO" / "labels" / "train"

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

# ---------------- FROZEN NARROW PATH 1 HYPERPARAMETERS (DO NOT TUNE ON CONFIRM SET) ----------------
SEEDS = [42, 1024, 2026]
CANDIDATE_CONF_THR = 0.50
FROZEN_MB_NEAR_HOLE_THR = 0.55
FROZEN_SC_ATTACH_LOG_THR = 4.50
FROZEN_SC_DE_AB_THR = 22.0

ST_EPOCHS = 10
ST_LR0 = 0.002
ST_BATCH = 6
ST_IMGSZ = 640


def safe_copy_or_link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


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


def compute_ap_voc(recalls, precisions):
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def extract_image_physics_maps(im_bgr):
    H, W = im_bgr.shape[:2]
    lab = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    L_u8 = np.clip(L, 0, 255).astype(np.uint8)
    otsu_thr, copper_mask = cv2.threshold(L_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    copper_bool = copper_mask > 0
    copper_lab_med = np.median(lab[copper_bool], axis=0) if copper_bool.sum() >= 20 else np.median(lab.reshape(-1, 3), axis=0)
    _, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(copper_mask, connectivity=8)

    dark_thr = min(float(np.percentile(L, 12)), float(otsu_thr) * 0.55)
    dark_u8 = (L <= dark_thr).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dark_clean = cv2.morphologyEx(dark_u8, cv2.MORPH_OPEN, kernel)
    n_h, h_lbls, h_stats, h_cent = cv2.connectedComponentsWithStats(dark_clean, connectivity=8)
    holes = []
    for k in range(1, n_h):
        area = float(h_stats[k, cv2.CC_STAT_AREA])
        bw = float(h_stats[k, cv2.CC_STAT_WIDTH])
        bh = float(h_stats[k, cv2.CC_STAT_HEIGHT])
        if area < 35 or area > 0.35 * H * W:
            continue
        if max(bw / max(bh, 1.0), bh / max(bw, 1.0)) > 1.8:
            continue
        comp_mask = (h_lbls == k).astype(np.uint8)
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        perim = float(cv2.arcLength(contours[0], True))
        circ = (4.0 * math.pi * area) / max(perim * perim, 1e-6)
        if circ >= 0.45:
            holes.append((float(h_cent[k, 0]), float(h_cent[k, 1]), math.sqrt(area / math.pi), circ))

    return {
        "H": H, "W": W, "lab": lab, "copper_bool": copper_bool,
        "copper_lab_med": copper_lab_med, "cc_labels": cc_labels,
        "cc_stats": cc_stats, "holes": holes,
    }


def physics_should_reject(pmap, pcls, xyxy):
    """Frozen Narrow Path 1 physics gate (applied ONLY to MB=0 and SC=3; short=6 & open=7 untouched)."""
    if pcls not in (0, 3):
        return False
    H, W = pmap["H"], pmap["W"]
    x1 = int(np.clip(math.floor(xyxy[0]), 0, W - 1))
    y1 = int(np.clip(math.floor(xyxy[1]), 0, H - 1))
    x2 = int(np.clip(math.ceil(xyxy[2]), x1 + 1, W))
    y2 = int(np.clip(math.ceil(xyxy[3]), y1 + 1, H))
    box_area = max((x2 - x1) * (y2 - y1), 1)

    if pcls == 0:  # mouse_bite -> reject if sitting on a circular dark drill-hole rim (HB)
        bcx, bcy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        near_hole_score = 0.0
        for hcx, hcy, hrad, hcirc in pmap["holes"]:
            d_rim = max(0.0, math.hypot(bcx - hcx, bcy - hcy) - hrad)
            sc = math.exp(-d_rim / max(hrad * 0.8, 6.0)) * hcirc
            if sc > near_hole_score:
                near_hole_score = sc
        return near_hole_score >= FROZEN_MB_NEAR_HOLE_THR

    if pcls == 3:  # spurious_copper -> reject if attached to large external trace (SP) OR non-copper chroma (BMFO)
        sub_cc = pmap["cc_labels"][y1:y2, x1:x2]
        sub_cop = pmap["copper_bool"][y1:y2, x1:x2]
        if int(sub_cop.sum()) > 0:
            uniq_cc = np.unique(sub_cc[sub_cop])
            max_ext = max(int(pmap["cc_stats"][cid, cv2.CC_STAT_AREA]) for cid in uniq_cc)
            attach_log = math.log1p(float(max_ext) / float(box_area))
        else:
            attach_log = 0.0

        box_lab = pmap["lab"][y1:y2, x1:x2].reshape(-1, 3)
        box_L = box_lab[:, 0]
        fg = box_lab[box_L >= np.percentile(box_L, 50)]
        fg_med = np.median(fg if len(fg) > 0 else box_lab, axis=0)
        dE_ab = float(np.linalg.norm(fg_med[1:3] - pmap["copper_lab_med"][1:3]))
        return (attach_log >= FROZEN_SC_ATTACH_LOG_THR) or (dE_ab >= FROZEN_SC_DE_AB_THR)

    return False


def predict_dir(weight_path: Path, img_dir: Path, expected_stems: list, imgsz=640, conf=0.001, batch=4):
    """
    Pass directory path ONCE with stream=True so Ultralytics LoadImages reads `batch` images at a time
    (constant ~5 MB CPU RAM, zero list-batching explosion, zero predictor re-init leak).
    """
    model = YOLO(str(weight_path))
    by_stem = {}
    for idx, r in enumerate(model.predict(str(img_dir), imgsz=imgsz, conf=conf, iou=0.70, max_det=300, batch=batch, verbose=False, stream=True)):
        st = Path(r.path).stem
        if r.boxes is None or len(r.boxes) == 0:
            by_stem[st] = np.zeros((0, 6), dtype=np.float32)
        else:
            cls = r.boxes.cls.cpu().numpy().reshape(-1, 1)
            cf = r.boxes.conf.cpu().numpy().reshape(-1, 1)
            xyxy = r.boxes.xyxy.cpu().numpy()
            by_stem[st] = np.hstack([cls, cf, xyxy]).astype(np.float32)
        if (idx + 1) % 1000 == 0:
            gc.collect()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return [by_stem.get(st, np.zeros((0, 6), dtype=np.float32)) for st in expected_stems]


def load_target_eval_set(split_dir: Path):
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    paths = [str(p) for p in imgs]
    stems = [p.stem for p in imgs]
    gts_c4, gts_unm = [], []
    for p in imgs:
        im = cv2.imread(str(p))
        H, W = im.shape[:2]
        gm, gu = [], []
        for c, cx, cy, w, h in read_yolo_labels(lbl_dir / f"{p.stem}.txt"):
            x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
            if c in CORE4_DS_TO_PCB:
                gm.append([CORE4_DS_TO_PCB[c], x1, y1, x2, y2])
            else:
                gu.append([c, x1, y1, x2, y2])
        gts_c4.append(np.asarray(gm, dtype=np.float32) if gm else np.zeros((0, 5), dtype=np.float32))
        gts_unm.append(np.asarray(gu, dtype=np.float32) if gu else np.zeros((0, 5), dtype=np.float32))
    return paths, stems, gts_c4, gts_unm


def evaluate_core4_full(gts_c4, gts_unm, preds_all, eval_conf=0.25, contam_conf=0.50):
    p1_sc = {c: [] for c in CORE4_PCB_IDS}
    p1_tp = {c: [] for c in CORE4_PCB_IDS}
    p2_sc = {c: [] for c in CORE4_PCB_IDS}
    p2_tp = {c: [] for c in CORE4_PCB_IDS}
    cls_ngt = {c: 0 for c in CORE4_PCB_IDS}

    fp_c25 = Counter()
    c50_stats = Counter()

    for gm, gu, pr_all in zip(gts_c4, gts_unm, preds_all):
        pr_c4 = pr_all[np.isin(pr_all[:, 0], CORE4_PCB_IDS)] if len(pr_all) > 0 else np.zeros((0, 6), dtype=np.float32)

        # AP50 P1 & P2
        for c in CORE4_PCB_IDS:
            gc = gm[gm[:, 0] == c]
            pc = pr_c4[pr_c4[:, 0] == c]
            cls_ngt[c] += len(gc)
            if len(pc) == 0:
                continue
            order = np.argsort(-pc[:, 1])
            pc = pc[order]
            matched = np.zeros(len(gc), dtype=bool)
            ig = box_iou_matrix(pc[:, 2:6], gc[:, 1:5]) if len(gc) > 0 else np.zeros((len(pc), 0))
            iu = box_iou_matrix(pc[:, 2:6], gu[:, 1:5]) if len(gu) > 0 else np.zeros((len(pc), 0))
            for i in range(len(pc)):
                sc = float(pc[i, 1])
                hit = False
                if len(gc) > 0:
                    j = int(np.argmax(ig[i]))
                    if ig[i, j] >= 0.50 and not matched[j]:
                        matched[j] = True
                        hit = True
                p1_sc[c].append(sc); p1_tp[c].append(1 if hit else 0)
                if hit or not (iu.shape[1] > 0 and float(iu[i].max()) >= 0.50):
                    p2_sc[c].append(sc); p2_tp[c].append(1 if hit else 0)

        # Fixed-threshold stats at eval_conf (0.25) and contam_conf (0.50)
        for thr, counter_obj in [(eval_conf, fp_c25), (contam_conf, c50_stats)]:
            pc = pr_c4[pr_c4[:, 1] >= thr] if len(pr_c4) > 0 else np.zeros((0, 6), dtype=np.float32)
            matched_g = np.zeros(len(gm), dtype=bool)
            if len(pc) == 0:
                continue
            order = np.argsort(-pc[:, 1])
            pc = pc[order]
            im_ = box_iou_matrix(pc[:, 2:6], gm[:, 1:5]) if len(gm) > 0 else np.zeros((len(pc), 0))
            iu_ = box_iou_matrix(pc[:, 2:6], gu[:, 1:5]) if len(gu) > 0 else np.zeros((len(pc), 0))
            for i in range(len(pc)):
                pcls = int(pc[i, 0])
                counter_obj["n_pred"] += 1
                if pcls == 3:
                    counter_obj["n_pred_sc"] += 1
                elif pcls == 0:
                    counter_obj["n_pred_mb"] += 1
                best_s, best_j = -1.0, -1
                if len(gm) > 0:
                    sidx = np.where(gm[:, 0] == pcls)[0]
                    if len(sidx) > 0:
                        bj = sidx[int(np.argmax(im_[i, sidx]))]
                        best_s, best_j = float(im_[i, bj]), int(bj)
                if best_s >= 0.50 and not matched_g[best_j]:
                    matched_g[best_j] = True
                    counter_obj["TP"] += 1
                    continue
                max_m = float(im_[i].max()) if im_.shape[1] > 0 else 0.0
                max_u = float(iu_[i].max()) if iu_.shape[1] > 0 else 0.0
                best_u_id = int(gu[int(np.argmax(iu_[i])), 0]) if iu_.shape[1] > 0 else -1
                if max_m >= 0.50:
                    counter_obj["FP_core4_cls_dup"] += 1
                elif max_u >= 0.50:
                    counter_obj["FP_unm_ge05"] += 1
                    if pcls == 3 and best_u_id in (1, 8):  # SP_Spur(1) or BMFO(8) -> spurious_copper(3)
                        counter_obj["contam_SP_BMFO_to_SC"] += 1
                elif max_m >= 0.10:
                    counter_obj["FP_core4_loc"] += 1
                elif max_u >= 0.10:
                    counter_obj["FP_unm_01_05"] += 1
                    if pcls == 0 and best_u_id == 5:  # HB_HoleBreakout(5) -> mouse_bite(0)
                        counter_obj["contam_HB_to_MB"] += 1
                else:
                    counter_obj["FP_pure_bkg"] += 1

    ap_p1, ap_p2 = {}, {}
    for c in CORE4_PCB_IDS:
        for d_sc, d_tp, out_d in [(p1_sc, p1_tp, ap_p1), (p2_sc, p2_tp, ap_p2)]:
            sc = np.asarray(d_sc[c], dtype=np.float32)
            tp = np.asarray(d_tp[c], dtype=np.float32)
            if len(sc) == 0 or cls_ngt[c] == 0:
                out_d[c] = 0.0
            else:
                order = np.argsort(-sc)
                tpc = np.cumsum(tp[order])
                fpc = np.cumsum(1.0 - tp[order])
                out_d[c] = compute_ap_voc(tpc / cls_ngt[c], tpc / np.maximum(tpc + fpc, 1e-9))

    gt_tot = sum(cls_ngt.values())
    tp25 = fp_c25["TP"]
    npred25 = fp_c25["n_pred"]
    fp_unm25 = fp_c25["FP_unm_ge05"] + fp_c25["FP_unm_01_05"]

    npred50 = max(c50_stats["n_pred"], 1)
    n_sc50 = max(c50_stats["n_pred_sc"], 1)
    n_mb50 = max(c50_stats["n_pred_mb"], 1)
    tcontam50 = c50_stats["contam_SP_BMFO_to_SC"] + c50_stats["contam_HB_to_MB"]

    return {
        "P1_mAP50": round(float(np.mean(list(ap_p1.values()))), 4),
        "P2_mAP50": round(float(np.mean(list(ap_p2.values()))), 4),
        "AP50_mouse_bite": round(ap_p1[0], 4),
        "AP50_spurious_copper": round(ap_p1[3], 4),
        "AP50_short": round(ap_p1[6], 4),
        "AP50_open": round(ap_p1[7], 4),
        "Rec_c025": round(tp25 / max(gt_tot, 1), 4),
        "P1_Prec_c025": round(tp25 / max(npred25, 1), 4),
        "FP_unm_tot_c025": fp_unm25,
        "FP_pure_bkg_c025": fp_c25["FP_pure_bkg"],
        "c50_n_pred": c50_stats["n_pred"],
        "c50_TP_prec_pct": round(100.0 * c50_stats["TP"] / npred50, 2),
        "c50_SP_BMFO_to_SC_rate_pct": round(100.0 * c50_stats["contam_SP_BMFO_to_SC"] / n_sc50, 2),
        "c50_HB_to_MB_rate_pct": round(100.0 * c50_stats["contam_HB_to_MB"] / n_mb50, 2),
        "c50_target_contam_rate_pct": round(100.0 * tcontam50 / npred50, 2),
        "c50_target_contam_n": tcontam50,
    }


def generate_pseudo_labels_and_audit(seed: int, adapt_imgs: list):
    """
    Generate candidate pseudo-labels (conf>=0.50) on dspcb_target_adapt_unlabeled using frozen source teacher.
    Produce TWO strictly matched-count (K) pseudo-label sets:
      1) physics_purified: filtered by FROZEN Narrow Path 1 physics gate
      2) matched_conf: top-K by confidence (EXACT SAME total box count K!)
    Post-hoc audit of pseudo-label quality uses original train labels ONLY for reporting (never used for selection!).
    """
    print(f"\n  [Seed {seed}] Generating candidate pseudo-boxes on target_adapt ({len(adapt_imgs)} imgs) ...")
    adapt_dir = adapt_imgs[0].parent
    adapt_stems = [p.stem for p in adapt_imgs]
    preds_all = predict_dir(FULL_MODELS[seed], adapt_dir, adapt_stems, imgsz=ST_IMGSZ, conf=CANDIDATE_CONF_THR, batch=4)

    # Collect all candidate Core-4 boxes and compute physics rejection decision ONLY on images with >=1 MB/SC candidate
    cands = []  # dicts: img_idx, cls, conf, xyxy, xywhn, phys_reject
    img_dims = {}
    for img_idx, (p, pr) in enumerate(zip(adapt_imgs, preds_all)):
        if len(pr) == 0:
            continue
        pc = pr[np.isin(pr[:, 0], CORE4_PCB_IDS)]
        if len(pc) == 0:
            continue
        im = cv2.imread(str(p))
        H, W = im.shape[:2]
        img_dims[img_idx] = (W, H)
        need_pmap = bool(np.any(np.isin(pc[:, 0], [0, 3])))
        pmap = extract_image_physics_maps(im) if need_pmap else None
        for row in pc:
            pcls = int(row[0])
            pconf = float(row[1])
            x1, y1, x2, y2 = [float(v) for v in row[2:6]]
            cx = ((x1 + x2) / 2.0) / W
            cy = ((y1 + y2) / 2.0) / H
            bw = max((x2 - x1) / W, 1e-5)
            bh = max((y2 - y1) / H, 1e-5)
            rej = physics_should_reject(pmap, pcls, [x1, y1, x2, y2]) if pmap is not None else False
            cands.append({
                "img_idx": img_idx, "stem": p.stem, "cls": pcls, "conf": pconf,
                "xyxy": [x1, y1, x2, y2], "xywhn": [cx, cy, bw, bh], "phys_reject": rej,
            })

    n_cand = len(cands)
    phys_keep_mask = np.array([not c["phys_reject"] for c in cands], dtype=bool)
    K = int(phys_keep_mask.sum())
    # Matched-count pure confidence mask (top-K by conf)
    confs = np.array([c["conf"] for c in cands], dtype=np.float64)
    top_k_idx = np.argsort(-confs)[:K]
    conf_keep_mask = np.zeros(n_cand, dtype=bool)
    conf_keep_mask[top_k_idx] = True

    # Post-hoc audit of pseudo-label sets on target_adapt (STRICTLY for reporting!)
    by_img = defaultdict(list)
    for idx, c in enumerate(cands):
        by_img[c["img_idx"]].append(idx)

    # Load GT for target_adapt images that have candidates (for post-hoc quality audit only)
    gt_cache = {}
    for img_idx in by_img.keys():
        W, H = img_dims[img_idx]
        lbl_p = DSPCB_ORIG_LBL_TRAIN / f"{adapt_imgs[img_idx].stem}.txt"
        gm, gu = [], []
        for c, cx, cy, w, h in read_yolo_labels(lbl_p):
            x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
            if c in CORE4_DS_TO_PCB:
                gm.append([CORE4_DS_TO_PCB[c], x1, y1, x2, y2])
            else:
                gu.append([c, x1, y1, x2, y2])
        gt_cache[img_idx] = (
            np.asarray(gm, dtype=np.float32) if gm else np.zeros((0, 5), dtype=np.float32),
            np.asarray(gu, dtype=np.float32) if gu else np.zeros((0, 5), dtype=np.float32),
        )

    def audit_mask(mask, tag):
        tp_n, tc_sc, tc_mb, n_sc, n_mb = 0, 0, 0, 0, 0
        imgs_cov = set()
        for img_idx, idxs in by_img.items():
            sel = [cands[i] for i in idxs if mask[i]]
            if not sel:
                continue
            imgs_cov.add(img_idx)
            sel.sort(key=lambda x: -x["conf"])
            gm, gu = gt_cache[img_idx]
            matched_g = np.zeros(len(gm), dtype=bool)
            b_arr = np.array([x["xyxy"] for x in sel], dtype=np.float32)
            im_ = box_iou_matrix(b_arr, gm[:, 1:5]) if len(gm) > 0 else np.zeros((len(sel), 0))
            iu_ = box_iou_matrix(b_arr, gu[:, 1:5]) if len(gu) > 0 else np.zeros((len(sel), 0))
            for i, item in enumerate(sel):
                pcls = item["cls"]
                if pcls == 3: n_sc += 1
                if pcls == 0: n_mb += 1
                best_s, best_j = -1.0, -1
                if len(gm) > 0:
                    sidx = np.where(gm[:, 0] == pcls)[0]
                    if len(sidx) > 0:
                        bj = sidx[int(np.argmax(im_[i, sidx]))]
                        best_s, best_j = float(im_[i, bj]), int(bj)
                if best_s >= 0.50 and not matched_g[best_j]:
                    matched_g[best_j] = True
                    tp_n += 1
                else:
                    max_u = float(iu_[i].max()) if iu_.shape[1] > 0 else 0.0
                    u_id = int(gu[int(np.argmax(iu_[i])), 0]) if iu_.shape[1] > 0 else -1
                    if pcls == 3 and max_u >= 0.50 and u_id in (1, 8):
                        tc_sc += 1
                    elif pcls == 0 and 0.10 <= max_u < 0.50 and u_id == 5:
                        tc_mb += 1
        n_k = int(mask.sum())
        return {
            "seed": seed, "pseudo_set": tag, "n_pseudo_kept": n_k,
            "target_img_coverage_n": len(imgs_cov),
            "target_img_coverage_pct": round(100.0 * len(imgs_cov) / len(adapt_imgs), 2),
            "pseudo_TP_n": tp_n,
            "pseudo_TP_prec_pct": round(100.0 * tp_n / max(n_k, 1), 2),
            "SP_BMFO_to_SC_rate_pct": round(100.0 * tc_sc / max(n_sc, 1), 2),
            "HB_to_MB_rate_pct": round(100.0 * tc_mb / max(n_mb, 1), 2),
            "target_contam_n": tc_sc + tc_mb,
            "target_contam_rate_pct": round(100.0 * (tc_sc + tc_mb) / max(n_k, 1), 2),
        }

    aud_base = audit_mask(np.ones(n_cand, dtype=bool), "0_base_c050")
    aud_conf = audit_mask(conf_keep_mask, "1_matched_conf")
    aud_phys = audit_mask(phys_keep_mask, "2_physics_gate")
    for a in (aud_base, aud_conf, aud_phys):
        a["effective_TP_recall_vs_base_pct"] = round(100.0 * a["pseudo_TP_n"] / max(aud_base["pseudo_TP_n"], 1), 2)
    print(f"  [Pseudo Audit s{seed}] base_TP={aud_base['pseudo_TP_n']} | matched_conf: K={K}, TP_prec={aud_conf['pseudo_TP_prec_pct']}%, tc={aud_conf['target_contam_rate_pct']}% | physics_gate: K={K}, TP_prec={aud_phys['pseudo_TP_prec_pct']}%, tc={aud_phys['target_contam_rate_pct']}%")

    return cands, conf_keep_mask, phys_keep_mask, [aud_base, aud_conf, aud_phys]


def build_st_8cls_dataset(arm_tag: str, seed: int, adapt_imgs: list, cands: list, keep_mask: np.ndarray):
    """Build combined 8-class source (PCB-IND Fold 1 train_pool) + Core-4 pseudo-labeled target_adapt dataset."""
    ds_root = DATA_ROOT / f"narrow1_{arm_tag}_s{seed}"
    img_dir = ds_root / "images" / "train"
    lbl_dir = ds_root / "labels" / "train"
    if ds_root.exists():
        shutil.rmtree(ds_root)
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # 1) Full 8-class PCB-IND Fold 1 source train_pool (keeps source-private classes anchored!)
    src_im = PCB_FOLD1_ROOT / "images" / "train_pool"
    src_lb = PCB_FOLD1_ROOT / "labels" / "train_pool"
    for p in sorted(src_im.iterdir()):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        safe_copy_or_link(p, img_dir / f"src_{p.name}")
        safe_copy_or_link(src_lb / f"{p.stem}.txt", lbl_dir / f"src_{p.stem}.txt")

    # 2) Selected target_adapt images with kept pseudo-boxes
    per_img_lines = defaultdict(list)
    for c, keep in zip(cands, keep_mask):
        if keep:
            cx, cy, w, h = c["xywhn"]
            per_img_lines[c["img_idx"]].append(f"{c['cls']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    for img_idx, lines in per_img_lines.items():
        p = adapt_imgs[img_idx]
        safe_copy_or_link(p, img_dir / f"tgt_{p.name}")
        (lbl_dir / f"tgt_{p.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    yaml_p = CFG_ROOT / f"narrow1_{arm_tag}_s{seed}.yaml"
    yaml_text = (
        f"path: {ds_root.as_posix()}\n"
        f"train: images/train\n"
        f"val: {(PCB_FOLD1_ROOT / 'images' / 'val').as_posix()}\n"
        f"nc: 8\n"
        f"names:\n"
        + "".join([f"  {i}: {nm}\n" for i, nm in enumerate(PCB_CLASSES)])
    )
    yaml_p.write_text(yaml_text, encoding="utf-8")
    return yaml_p


def get_prefix_group(stem: str):
    if "_" in stem:
        p = stem.split("_")[0]
        return p if p in ("S", "Y", "E") else "OTHER_PREFIX"
    return "NO_PREFIX"


def run_prep_one(seed: int):
    yaml2 = CFG_ROOT / f"narrow1_Arm2_physics_gate_ST_s{seed}.yaml"
    aud_csv = OUT_DIR / "narrow1_pseudo_label_audit_target_adapt.csv"
    if yaml2.exists() and aud_csv.exists():
        df_chk = pd.read_csv(aud_csv)
        if (df_chk["seed"] == seed).any():
            print(f"[PREP s{seed}] Already completed, skipping.")
            return
    t0 = time.time()
    adapt_img_dir = DATA_ROOT / "dspcb_target_adapt_unlabeled" / "images"
    adapt_imgs = sorted([p for p in adapt_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    print(f"[PREP s{seed}] Target adapt unlabeled pool: {len(adapt_imgs)} images")
    cands, conf_mask, phys_mask, aud_list = generate_pseudo_labels_and_audit(seed, adapt_imgs)
    build_st_8cls_dataset("Arm1_matched_conf_ST", seed, adapt_imgs, cands, conf_mask)
    build_st_8cls_dataset("Arm2_physics_gate_ST", seed, adapt_imgs, cands, phys_mask)
    aud_csv = OUT_DIR / "narrow1_pseudo_label_audit_target_adapt.csv"
    df_new = pd.DataFrame(aud_list)
    if aud_csv.exists():
        df_old = pd.read_csv(aud_csv)
        df_old = df_old[df_old["seed"] != seed]
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(aud_csv, index=False)
    print(f"[PREP s{seed}] Done in {time.time() - t0:.1f}s.")


def run_train_one(seed: int, arm_tag: str):
    run_name = f"narrow1_{arm_tag}_s{seed}"
    best_pt = RUNS_ROOT / run_name / "weights" / "best.pt"
    if best_pt.exists():
        print(f"[TRAIN] {run_name} already exists, skipping.")
        return
    yaml_p = CFG_ROOT / f"narrow1_{arm_tag}_s{seed}.yaml"
    print(f"[TRAIN] {run_name} ({ST_EPOCHS} epochs, lr0={ST_LR0}, batch={ST_BATCH}, workers=0, mosaic=0.0) ...")
    m = YOLO(str(FULL_MODELS[seed]))
    def _gc_cb(trainer):
        if getattr(trainer, "batch_i", 0) % 200 == 0:
            gc.collect()
    m.add_callback("on_train_batch_end", _gc_cb)
    m.train(
        data=str(yaml_p),
        epochs=ST_EPOCHS, imgsz=ST_IMGSZ, batch=ST_BATCH, device=0, workers=0,
        lr0=ST_LR0, lrf=0.1, warmup_epochs=1.0, mosaic=0.0,
        seed=seed, deterministic=True, amp=False, plots=False, patience=0,
        project=str(RUNS_ROOT), name=run_name, exist_ok=True, verbose=False,
    )


def run_eval():
    t0 = time.time()
    dev_paths, dev_stems, dev_gts_c4, dev_gts_unm = load_target_eval_set(DATA_ROOT / "dspcb_dev_diag")
    conf_paths, conf_stems, conf_gts_c4, conf_gts_unm = load_target_eval_set(DATA_ROOT / "dspcb_target_confirm_SEALED")
    print(f"[EVAL] Loaded dev_diag={len(dev_paths)} imgs | target_confirm_SEALED={len(conf_paths)} imgs")

    eval_rows = []
    subgroup_rows = []
    for seed in SEEDS:
        arm_weights = {
            "Arm0_source_only": FULL_MODELS[seed],
            "Arm1_matched_conf_ST": RUNS_ROOT / f"narrow1_Arm1_matched_conf_ST_s{seed}" / "weights" / "best.pt",
            "Arm2_physics_gate_ST": RUNS_ROOT / f"narrow1_Arm2_physics_gate_ST_s{seed}" / "weights" / "best.pt",
        }
        for arm_name, wpath in arm_weights.items():
            for split_name, split_dir, stems, gc4, gunm in [
                ("dev_diag", DATA_ROOT / "dspcb_dev_diag" / "images", dev_stems, dev_gts_c4, dev_gts_unm),
                ("target_confirm_SEALED", DATA_ROOT / "dspcb_target_confirm_SEALED" / "images", conf_stems, conf_gts_c4, conf_gts_unm),
            ]:
                preds = predict_dir(wpath, split_dir, stems, imgsz=ST_IMGSZ, conf=0.001, batch=4)
                res = evaluate_core4_full(gc4, gunm, preds)
                eval_rows.append({"split": split_name, "arm": arm_name, "seed": seed, **res})
                if split_name == "target_confirm_SEALED":
                    p_groups = defaultdict(list)
                    for idx, st in enumerate(stems):
                        p_groups[get_prefix_group(st)].append(idx)
                    for pg, idxs in sorted(p_groups.items()):
                        if len(idxs) < 50:
                            continue
                        r_sub = evaluate_core4_full([gc4[i] for i in idxs], [gunm[i] for i in idxs], [preds[i] for i in idxs])
                        subgroup_rows.append({
                            "prefix_group": pg, "n_imgs": len(idxs), "arm": arm_name, "seed": seed,
                            "P1_mAP50": r_sub["P1_mAP50"], "P2_mAP50": r_sub["P2_mAP50"],
                            "Rec_c025": r_sub["Rec_c025"], "c50_target_contam_rate_pct": r_sub["c50_target_contam_rate_pct"],
                        })

    df_ev = pd.DataFrame(eval_rows)
    df_sg = pd.DataFrame(subgroup_rows)
    df_ev.to_csv(OUT_DIR / "narrow1_downstream_results_per_seed.csv", index=False)
    df_sg.to_csv(OUT_DIR / "narrow1_confirm_prefix_subgroups.csv", index=False)

    print("\n================ 2. TARGET_CONFIRM_SEALED: PER-SEED RESULTS ================")
    dc = df_ev[df_ev["split"] == "target_confirm_SEALED"]
    cols = ["arm", "seed", "P1_mAP50", "P2_mAP50", "AP50_mouse_bite", "AP50_spurious_copper", "AP50_short", "AP50_open", "Rec_c025", "c50_SP_BMFO_to_SC_rate_pct", "c50_HB_to_MB_rate_pct", "c50_target_contam_rate_pct"]
    print(dc[cols].to_string(index=False))

    print("\n================ 3. TARGET_CONFIRM_SEALED: 3-SEED MEAN & WORST SEED ================")
    print("--- MEAN ---")
    print(dc.groupby("arm")[["P1_mAP50", "P2_mAP50", "AP50_mouse_bite", "AP50_spurious_copper", "AP50_short", "AP50_open", "Rec_c025", "c50_target_contam_rate_pct"]].mean().round(4).to_string())
    print("--- MIN (WORST SEED for mAP/AP/Rec) ---")
    print(dc.groupby("arm")[["P1_mAP50", "P2_mAP50", "AP50_mouse_bite", "AP50_spurious_copper", "AP50_short", "AP50_open", "Rec_c025"]].min().round(4).to_string())

    print("\n================ 4. TARGET_CONFIRM_SEALED PREFIX SUBGROUPS (3-seed mean) ================")
    print(df_sg.groupby(["prefix_group", "arm"])[["n_imgs", "P1_mAP50", "P2_mAP50", "c50_target_contam_rate_pct"]].mean().round(4).to_string())
    print(f"\n[EVAL] Done in {time.time() - t0:.1f}s. Saved to {OUT_DIR}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "train", "eval"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arm", type=str, default="Arm1_matched_conf_ST")
    args = ap.parse_args()
    if args.stage == "prep":
        run_prep_one(args.seed)
    elif args.stage == "train":
        run_train_one(args.seed, args.arm)
    elif args.stage == "eval":
        run_eval()


if __name__ == "__main__":
    main()
