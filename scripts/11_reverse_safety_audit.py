import os
import gc
import math
import time
import random
import shutil
import argparse
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(os.environ.get("PPGST_ROOT", "."))
REV_ROOT = ROOT / "RouteK_B_Reverse"
DATA_ROOT = REV_ROOT / "data"
CFG_ROOT = REV_ROOT / "configs"
RUNS_ROOT = REV_ROOT / "runs"
OUT_DIR = REV_ROOT / "metrics" / "phase2_st_confirm"
for d in [DATA_ROOT, CFG_ROOT, RUNS_ROOT, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DSPCB_SRC_ROOT = DATA_ROOT / "dspcb_source_9cls"
PCB_FOLD1_ROOT = ROOT / "RouteK_V2" / "data" / "pcb_ind_batch_disjoint"

DS_CLASSES = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]
PCB_CLASSES = [
    "mouse_bite", "missing_copper", "scratch", "spurious_copper",
    "copper_burr", "stain", "short", "open"
]
CORE4_DS_TO_PCB = {0: 6, 2: 3, 3: 7, 4: 0}
CORE4_DS_IDS = sorted(CORE4_DS_TO_PCB.keys())   # [0, 2, 3, 4]
CORE4_PCB_IDS = sorted(CORE4_DS_TO_PCB.values())  # [0, 3, 6, 7]

# Exact frozen physics thresholds from Forward Narrow Path 1 (ZERO retuning!)
CANDIDATE_CONF_THR = 0.50
FROZEN_MB_NEAR_HOLE_THR = 0.55
FROZEN_SC_ATTACH_LOG_THR = 4.50
FROZEN_SC_DE_AB_THR = 22.0

# Self-training hyperparams (100% aligned with Forward Narrow Path 1 + GTX 1650 guardrails)
ST_EPOCHS = 10
ST_LR0 = 0.002
ST_BATCH = 6
ST_IMGSZ = 640
REPLAY_SEED = 20261128
ARMS = ["Rev_Arm1_matched_conf_ST", "Rev_Arm2_physics_gate_ST"]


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


def get_deterministic_dspcb_replay_stems():
    """1500 deterministic DsPCBSD+ source replay images (1000 Core4-pos + 500 non-Core4)."""
    lbl_dir = DSPCB_SRC_ROOT / "labels" / "train"
    core4_set = set(CORE4_DS_IDS)
    pos_stems, neg_stems = [], []
    for p in sorted(lbl_dir.glob("*.txt")):
        lines = [l.strip().split() for l in p.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        has_c4 = any(int(float(parts[0])) in core4_set for parts in lines if len(parts) >= 5)
        (pos_stems if has_c4 else neg_stems).append(p.stem)
    rng = random.Random(REPLAY_SEED)
    rng.shuffle(pos_stems)
    rng.shuffle(neg_stems)
    chosen = pos_stems[:1000] + neg_stems[:500]
    if len(chosen) < 1500:
        extra = [s for s in pos_stems[1000:] + neg_stems[500:]]
        chosen.extend(extra[: 1500 - len(chosen)])
    return set(chosen)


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


def check_hole_reject(pmap, xyxy):
    H, W = pmap["H"], pmap["W"]
    x1 = int(np.clip(math.floor(xyxy[0]), 0, W - 1))
    y1 = int(np.clip(math.floor(xyxy[1]), 0, H - 1))
    x2 = int(np.clip(math.ceil(xyxy[2]), x1 + 1, W))
    y2 = int(np.clip(math.ceil(xyxy[3]), y1 + 1, H))
    bcx, bcy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    near_hole_score = 0.0
    for hcx, hcy, hrad, hcirc in pmap["holes"]:
        d_rim = max(0.0, math.hypot(bcx - hcx, bcy - hcy) - hrad)
        sc = math.exp(-d_rim / max(hrad * 0.8, 6.0)) * hcirc
        if sc > near_hole_score:
            near_hole_score = sc
    return near_hole_score >= FROZEN_MB_NEAR_HOLE_THR


def check_sc_reject(pmap, xyxy):
    H, W = pmap["H"], pmap["W"]
    x1 = int(np.clip(math.floor(xyxy[0]), 0, W - 1))
    y1 = int(np.clip(math.floor(xyxy[1]), 0, H - 1))
    x2 = int(np.clip(math.ceil(xyxy[2]), x1 + 1, W))
    y2 = int(np.clip(math.ceil(xyxy[3]), y1 + 1, H))
    box_area = max((x2 - x1) * (y2 - y1), 1)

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


def predict_dir_raw_ds(weight_path: Path, img_dir: Path, expected_stems: list, imgsz=640, conf=0.001, batch=4):
    """Single directory-string streaming inference returning DsPCBSD+ class IDs."""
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


def build_st_dataset(arm_name: str, seed: int, kept_by_stem: dict, target_img_map: dict, replay_stems: set):
    ds_root = DATA_ROOT / f"st_{arm_name}_s{seed}"
    yaml_path = CFG_ROOT / f"st_{arm_name}_s{seed}.yaml"
    tr_img = ds_root / "images" / "train"
    tr_lbl = ds_root / "labels" / "train"
    val_img = DSPCB_SRC_ROOT / "images" / "val"

    if ds_root.exists():
        shutil.rmtree(ds_root)
    tr_img.mkdir(parents=True, exist_ok=True)
    tr_lbl.mkdir(parents=True, exist_ok=True)

    # 1) 1500 deterministic DsPCBSD+ source replay images (with 9-class labels)
    src_img_dir = DSPCB_SRC_ROOT / "images" / "train"
    src_lbl_dir = DSPCB_SRC_ROOT / "labels" / "train"
    n_src = 0
    for img_p in sorted(src_img_dir.iterdir()):
        if img_p.stem not in replay_stems:
            continue
        safe_copy_or_link(img_p, tr_img / f"src_{img_p.name}")
        lp = src_lbl_dir / f"{img_p.stem}.txt"
        dst_lp = tr_lbl / f"src_{img_p.stem}.txt"
        if lp.exists():
            safe_copy_or_link(lp, dst_lp)
        else:
            dst_lp.write_text("", encoding="utf-8")
        n_src += 1

    # 2) Target PCB-IND train_pool pseudo-labeled images (in DsPCBSD+ 9-class ID space!)
    n_tgt_imgs, n_tgt_boxes = 0, 0
    for st, boxes in kept_by_stem.items():
        if not boxes:
            continue
        img_p = target_img_map[st]
        im = cv2.imread(str(img_p))
        H, W = im.shape[:2]
        safe_copy_or_link(img_p, tr_img / f"tgt_{img_p.name}")
        lines = []
        for ds_cls, x1, y1, x2, y2 in boxes:
            cx = np.clip(((x1 + x2) / 2.0) / W, 0.0, 1.0)
            cy = np.clip(((y1 + y2) / 2.0) / H, 0.0, 1.0)
            bw = np.clip((x2 - x1) / W, 1e-4, 1.0)
            bh = np.clip((y2 - y1) / H, 1e-4, 1.0)
            lines.append(f"{int(ds_cls)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            n_tgt_boxes += 1
        (tr_lbl / f"tgt_{st}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        n_tgt_imgs += 1

    names_block = "\n".join([f"  {i}: {n}" for i, n in enumerate(DS_CLASSES)])
    yaml_path.write_text(
        f"path: {ds_root}\ntrain: images/train\nval: {val_img}\nnc: 9\nnames:\n{names_block}\n",
        encoding="utf-8",
    )
    print(f"[PREP] {arm_name}_s{seed}: src_replay={n_src}, tgt_imgs={n_tgt_imgs}, tgt_boxes={n_tgt_boxes}")


def stage_prep(seed: int):
    src_weight = RUNS_ROOT / f"rev_source_dspcb_9cls_s{seed}" / "weights" / "best.pt"
    if not src_weight.exists():
        raise FileNotFoundError(f"Missing Phase 1 source weight: {src_weight}")

    # Skip if both datasets already exist
    if all((CFG_ROOT / f"st_{arm}_s{seed}.yaml").exists() for arm in ARMS):
        print(f"[PREP] Reverse ST datasets for seed={seed} already exist. Skipping.")
        return

    tgt_img_dir = PCB_FOLD1_ROOT / "images" / "train_pool"
    tgt_imgs = sorted([p for p in tgt_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    tgt_stems = [p.stem for p in tgt_imgs]
    tgt_img_map = {p.stem: p for p in tgt_imgs}

    print(f"[PREP] Running streaming inference on PCB-IND train_pool ({len(tgt_imgs)} imgs) with {src_weight.name} ...")
    preds = predict_dir_raw_ds(src_weight, tgt_img_dir, tgt_stems, imgsz=640, conf=CANDIDATE_CONF_THR, batch=4)

    all_cands = []  # (conf, stem, ds_cls, x1, y1, x2, y2, phys_reject)
    for idx, (st, pr) in enumerate(zip(tgt_stems, preds)):
        if len(pr) == 0:
            continue
        pr_c4 = pr[np.isin(pr[:, 0], CORE4_DS_IDS)]
        if len(pr_c4) == 0:
            continue
        im_bgr = cv2.imread(str(tgt_img_map[st]))
        pmap = extract_image_physics_maps(im_bgr)
        for row in pr_c4:
            ds_cls = int(row[0])
            cf = float(row[1])
            xyxy = row[2:6]
            rej = False
            if ds_cls == 4:      # MB -> mouse_bite
                rej = check_hole_reject(pmap, xyxy)
            elif ds_cls == 2:    # SC -> spurious_copper
                rej = check_sc_reject(pmap, xyxy)
            all_cands.append((cf, st, ds_cls, float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]), rej))
        if (idx + 1) % 500 == 0:
            gc.collect()

    arm2_list = [c for c in all_cands if not c[7]]
    k_budget = len(arm2_list)
    arm1_list = sorted(all_cands, key=lambda x: -x[0])[:k_budget]

    def group_by_stem(clist):
        d = {}
        for _, st, ds_cls, x1, y1, x2, y2, _ in clist:
            d.setdefault(st, []).append((ds_cls, x1, y1, x2, y2))
        return d

    replay_stems = get_deterministic_dspcb_replay_stems()
    build_st_dataset("Rev_Arm1_matched_conf_ST", seed, group_by_stem(arm1_list), tgt_img_map, replay_stems)
    build_st_dataset("Rev_Arm2_physics_gate_ST", seed, group_by_stem(arm2_list), tgt_img_map, replay_stems)
    print(f"[PREP] Matched-K budget = {k_budget} / {len(all_cands)} candidates (rejected={len(all_cands) - k_budget}).")


def stage_train(seed: int, arm: str):
    run_name = f"{arm}_s{seed}"
    best_pt = RUNS_ROOT / run_name / "weights" / "best.pt"
    if best_pt.exists():
        print(f"[TRAIN] {run_name} already exists at {best_pt}. Skipping.")
        return

    src_weight = RUNS_ROOT / f"rev_source_dspcb_9cls_s{seed}" / "weights" / "best.pt"
    yaml_path = CFG_ROOT / f"st_{arm}_s{seed}.yaml"
    if not src_weight.exists() or not yaml_path.exists():
        raise FileNotFoundError(f"Missing weight or yaml: {src_weight}, {yaml_path}")

    print(f"\n[TRAIN] Starting {run_name} (epochs={ST_EPOCHS}, batch={ST_BATCH}, lr0={ST_LR0}, amp=False, workers=0, mosaic=0.0)")
    t0 = time.time()
    model = YOLO(str(src_weight))
    model.train(
        data=str(yaml_path),
        epochs=ST_EPOCHS,
        imgsz=ST_IMGSZ,
        batch=ST_BATCH,
        lr0=ST_LR0,
        device=0,
        workers=0,
        amp=False,
        mosaic=0.0,
        seed=seed,
        deterministic=True,
        project=str(RUNS_ROOT),
        name=run_name,
        exist_ok=True,
        plots=False,
        verbose=True,
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[TRAIN] {run_name} finished in {(time.time() - t0) / 60.0:.1f} min -> {best_pt}")


def load_pcb_split(split_name: str):
    img_dir = PCB_FOLD1_ROOT / "images" / split_name
    lbl_dir = PCB_FOLD1_ROOT / "labels" / split_name
    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    stems = [p.stem for p in imgs]
    gts_c4, gts_unm, is_empty, is_hard_neg = [], [], [], []
    for p in imgs:
        im = cv2.imread(str(p))
        H, W = im.shape[:2]
        gm, gu = [], []
        for c, cx, cy, w, h in read_yolo_labels(lbl_dir / f"{p.stem}.txt"):
            x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
            if c in CORE4_PCB_IDS:
                gm.append([c, x1, y1, x2, y2])
            else:
                gu.append([c, x1, y1, x2, y2])
        gts_c4.append(np.asarray(gm, dtype=np.float32) if gm else np.zeros((0, 5), dtype=np.float32))
        gts_unm.append(np.asarray(gu, dtype=np.float32) if gu else np.zeros((0, 5), dtype=np.float32))
        is_empty.append((len(gm) == 0) and (len(gu) == 0))
        is_hard_neg.append(len(gm) == 0)
    return img_dir, stems, gts_c4, gts_unm, is_empty, is_hard_neg


def eval_weight_on_pcb(weight_path: Path, split_name: str):
    img_dir, stems, gts_c4, gts_unm, is_empty, is_hard_neg = load_pcb_split(split_name)
    raw_preds = predict_dir_raw_ds(weight_path, img_dir, stems, imgsz=640, conf=0.001, batch=4)

    p1_sc = {c: [] for c in CORE4_PCB_IDS}
    p1_tp = {c: [] for c in CORE4_PCB_IDS}
    p2_sc = {c: [] for c in CORE4_PCB_IDS}
    p2_tp = {c: [] for c in CORE4_PCB_IDS}
    cls_ngt = {c: 0 for c in CORE4_PCB_IDS}
    c25 = Counter()
    c50 = Counter()
    empty_fp_c50, hneg_fp_c50 = 0, 0

    for gm, gu, pr_ds, emp, hneg in zip(gts_c4, gts_unm, raw_preds, is_empty, is_hard_neg):
        # Map DsPCBSD+ Core-4 -> PCB-IND Core-4
        if len(pr_ds) > 0:
            rows = []
            for r in pr_ds:
                ci = int(r[0])
                if ci in CORE4_DS_TO_PCB:
                    rows.append([float(CORE4_DS_TO_PCB[ci]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])])
            pr_c4 = np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 6), dtype=np.float32)
        else:
            pr_c4 = np.zeros((0, 6), dtype=np.float32)

        for c in CORE4_PCB_IDS:
            gc_b = gm[gm[:, 0] == c]
            pc = pr_c4[pr_c4[:, 0] == c]
            cls_ngt[c] += len(gc_b)
            if len(pc) == 0:
                continue
            pc = pc[np.argsort(-pc[:, 1])]
            matched = np.zeros(len(gc_b), dtype=bool)
            ig = box_iou_matrix(pc[:, 2:6], gc_b[:, 1:5]) if len(gc_b) > 0 else np.zeros((len(pc), 0))
            iu = box_iou_matrix(pc[:, 2:6], gu[:, 1:5]) if len(gu) > 0 else np.zeros((len(pc), 0))
            for i in range(len(pc)):
                sc = float(pc[i, 1])
                hit = False
                if len(gc_b) > 0:
                    j = int(np.argmax(ig[i]))
                    if ig[i, j] >= 0.50 and not matched[j]:
                        matched[j] = True
                        hit = True
                p1_sc[c].append(sc)
                p1_tp[c].append(1 if hit else 0)
                if hit or not (iu.shape[1] > 0 and float(iu[i].max()) >= 0.50):
                    p2_sc[c].append(sc)
                    p2_tp[c].append(1 if hit else 0)

        for thr, cnt in [(0.25, c25), (0.50, c50)]:
            pc = pr_c4[pr_c4[:, 1] >= thr] if len(pr_c4) > 0 else np.zeros((0, 6), dtype=np.float32)
            if thr == 0.50:
                if emp:
                    empty_fp_c50 += len(pc)
                if hneg:
                    hneg_fp_c50 += len(pc)
            if len(pc) == 0:
                continue
            pc = pc[np.argsort(-pc[:, 1])]
            matched_g = np.zeros(len(gm), dtype=bool)
            im_ = box_iou_matrix(pc[:, 2:6], gm[:, 1:5]) if len(gm) > 0 else np.zeros((len(pc), 0))
            iu_ = box_iou_matrix(pc[:, 2:6], gu[:, 1:5]) if len(gu) > 0 else np.zeros((len(pc), 0))
            for i in range(len(pc)):
                pcls = int(pc[i, 0])
                cnt["n_pred"] += 1
                best_s, best_j = -1.0, -1
                if len(gm) > 0:
                    sidx = np.where(gm[:, 0] == pcls)[0]
                    if len(sidx) > 0:
                        bj = sidx[int(np.argmax(im_[i, sidx]))]
                        best_s, best_j = float(im_[i, bj]), int(bj)
                if best_s >= 0.50 and not matched_g[best_j]:
                    matched_g[best_j] = True
                    cnt["TP"] += 1
                else:
                    max_m = float(im_[i].max()) if im_.shape[1] > 0 else 0.0
                    max_u = float(iu_[i].max()) if iu_.shape[1] > 0 else 0.0
                    if max_u >= 0.10 and max_u >= max_m:
                        cnt["FP_unm"] += 1
                    elif max_m < 0.10 and max_u < 0.10:
                        cnt["FP_pure_bkg"] += 1

    p1_aps, p2_aps = {}, {}
    for c in CORE4_PCB_IDS:
        ng = cls_ngt[c]
        for sc_map, tp_map, out_map in [(p1_sc, p1_tp, p1_aps), (p2_sc, p2_tp, p2_aps)]:
            if ng == 0 or len(sc_map[c]) == 0:
                out_map[c] = 0.0
                continue
            ord_ = np.argsort(-np.asarray(sc_map[c]))
            tp_a = np.asarray(tp_map[c])[ord_]
            fp_a = 1 - tp_a
            ct, cf = np.cumsum(tp_a), np.cumsum(fp_a)
            out_map[c] = compute_ap_voc(ct / max(ng, 1), ct / np.maximum(ct + cf, 1e-9))

    tot_gt = sum(cls_ngt.values())
    return {
        "P1_mAP50": round(float(np.mean(list(p1_aps.values()))), 4),
        "P2_mAP50": round(float(np.mean(list(p2_aps.values()))), 4),
        "AP50_mouse_bite": round(p1_aps[0], 4),
        "AP50_spurious_copper": round(p1_aps[3], 4),
        "AP50_short": round(p1_aps[6], 4),
        "AP50_open": round(p1_aps[7], 4),
        "Rec_c025": round(c25["TP"] / max(tot_gt, 1), 4),
        "P1_Prec_c025": round(c25["TP"] / max(c25["n_pred"], 1), 4),
        "c50_n_pred": c50["n_pred"],
        "c50_TP_prec_pct": round(100.0 * c50["TP"] / max(c50["n_pred"], 1), 2),
        "c50_unm_contam_rate_pct": round(100.0 * c50["FP_unm"] / max(c50["n_pred"], 1), 2),
        "c50_pure_bkg_rate_pct": round(100.0 * c50["FP_pure_bkg"] / max(c50["n_pred"], 1), 2),
        "c50_empty_fp": empty_fp_c50,
        "c50_hard_neg_fp": hneg_fp_c50,
    }


def stage_eval(seed: int):
    eval_arms = [
        ("Rev_Arm0_source_only", RUNS_ROOT / f"rev_source_dspcb_9cls_s{seed}" / "weights" / "best.pt"),
        ("Rev_Arm1_matched_conf_ST", RUNS_ROOT / f"Rev_Arm1_matched_conf_ST_s{seed}" / "weights" / "best.pt"),
        ("Rev_Arm2_physics_gate_ST", RUNS_ROOT / f"Rev_Arm2_physics_gate_ST_s{seed}" / "weights" / "best.pt"),
    ]
    rows = []
    for split_name in ["val", "test"]:
        for arm_name, wpath in eval_arms:
            if not wpath.exists():
                raise FileNotFoundError(f"Missing weight for eval: {wpath}")
            print(f"[EVAL] {arm_name} on PCB-IND {split_name} ...")
            res = eval_weight_on_pcb(wpath, split_name)
            row = {"split": split_name, "arm": arm_name, "seed": seed, **res}
            rows.append(row)
            print(f"  {split_name} | {arm_name}: P1={res['P1_mAP50']} P2={res['P2_mAP50']} "
                  f"Rec@0.25={res['Rec_c025']} unm@0.50={res['c50_unm_contam_rate_pct']}% emptyFP={res['c50_empty_fp']}")

    out_csv = OUT_DIR / f"rev_phase2_st_confirm_s{seed}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n[EVAL] Saved reverse ST confirmation results to {out_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["prep", "train", "eval"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arm", type=str, default="Rev_Arm1_matched_conf_ST")
    args = parser.parse_args()

    if args.stage == "prep":
        stage_prep(args.seed)
    elif args.stage == "train":
        stage_train(args.seed, args.arm)
    elif args.stage == "eval":
        stage_eval(args.seed)


if __name__ == "__main__":
    main()
