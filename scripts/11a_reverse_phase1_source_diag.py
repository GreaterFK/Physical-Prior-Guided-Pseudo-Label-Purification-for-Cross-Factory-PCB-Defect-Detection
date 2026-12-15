import os
import gc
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
REV_ROOT = ROOT / "RouteK_B_Reverse"
DATA_ROOT = REV_ROOT / "data"
CFG_ROOT = REV_ROOT / "configs"
RUNS_ROOT = REV_ROOT / "runs"
OUT_DIR = REV_ROOT / "metrics" / "phase1_diag"
for d in [DATA_ROOT, CFG_ROOT, RUNS_ROOT, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Source: DsPCBSD+ (deduplicated splits from RouteK_B_Ablation manifest)
DSPCB_MANIFEST = ROOT / "RouteK_B_Ablation" / "notes" / "dspcb_dedup_split_manifest.csv"
DSPCB_YOLO_ROOT = ROOT / "DataSets-ABK" / "DsPCBSD+" / "Data_YOLO"
PRETRAINED_YOLO11N = ROOT / "routeK_experiment_scripts" / "yolo11n.pt"

# Target: PCB-IND v4 batch-disjoint (test stays STRICTLY SEALED in Phase 1!)
PCB_FOLD1_ROOT = ROOT / "RouteK_V2" / "data" / "pcb_ind_batch_disjoint"

DS_CLASSES = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]
PCB_CLASSES = [
    "mouse_bite", "missing_copper", "scratch", "spurious_copper",
    "copper_burr", "stain", "short", "open"
]
CORE4_DS_TO_PCB = {0: 6, 2: 3, 3: 7, 4: 0}
CORE4_PCB_IDS = sorted(CORE4_DS_TO_PCB.values())  # [0, 3, 6, 7]
UNM_PCB_IDS = [1, 2, 4, 5]  # missing_copper, scratch, copper_burr, stain

# Exact frozen physics thresholds from Forward Narrow Path 1 (ZERO retuning!)
CANDIDATE_CONF_THR = 0.50
FROZEN_MB_NEAR_HOLE_THR = 0.55
FROZEN_SC_ATTACH_LOG_THR = 4.50
FROZEN_SC_DE_AB_THR = 22.0

# Source training params (GTX 1650 4GB + VS Code safe)
SRC_EPOCHS = 30
SRC_BATCH = 6
SRC_IMGSZ = 640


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


# ---------------- EXACT FROZEN PHYSICS MAPS (BIT-FOR-BIT IDENTICAL TO FORWARD) ----------------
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


def compute_box_physics(pmap, xyxy):
    H, W = pmap["H"], pmap["W"]
    x1 = int(np.clip(math.floor(xyxy[0]), 0, W - 1))
    y1 = int(np.clip(math.floor(xyxy[1]), 0, H - 1))
    x2 = int(np.clip(math.ceil(xyxy[2]), x1 + 1, W))
    y2 = int(np.clip(math.ceil(xyxy[3]), y1 + 1, H))
    box_area = max((x2 - x1) * (y2 - y1), 1)
    bcx, bcy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

    near_hole_score = 0.0
    for hcx, hcy, hrad, hcirc in pmap["holes"]:
        d_rim = max(0.0, math.hypot(bcx - hcx, bcy - hcy) - hrad)
        sc = math.exp(-d_rim / max(hrad * 0.8, 6.0)) * hcirc
        if sc > near_hole_score:
            near_hole_score = sc

    sub_cc = pmap["cc_labels"][y1:y2, x1:x2]
    sub_cop = pmap["copper_bool"][y1:y2, x1:x2]
    cop_frac = float(sub_cop.sum()) / float(box_area)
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

    return {
        "near_hole_score": near_hole_score,
        "attach_log_ratio": attach_log,
        "dE_ab_copper": dE_ab,
        "box_copper_frac": cop_frac,
    }


def predict_dir_mapped_to_pcb(weight_path: Path, img_dir: Path, expected_stems: list, imgsz=640, conf=0.001, batch=4):
    """Single directory-string streaming inference, mapping DsPCBSD+ Core-4 IDs -> PCB-IND Core-4 IDs."""
    model = YOLO(str(weight_path))
    by_stem = {}
    for idx, r in enumerate(model.predict(str(img_dir), imgsz=imgsz, conf=conf, iou=0.70, max_det=300, batch=batch, verbose=False, stream=True)):
        st = Path(r.path).stem
        if r.boxes is None or len(r.boxes) == 0:
            by_stem[st] = np.zeros((0, 6), dtype=np.float32)
        else:
            cls = r.boxes.cls.cpu().numpy()
            cf = r.boxes.conf.cpu().numpy()
            xyxy = r.boxes.xyxy.cpu().numpy()
            rows = []
            for c, s, bb in zip(cls, cf, xyxy):
                ci = int(c)
                if ci in CORE4_DS_TO_PCB:
                    rows.append([float(CORE4_DS_TO_PCB[ci]), float(s), float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])])
            by_stem[st] = np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 6), dtype=np.float32)
        if (idx + 1) % 1000 == 0:
            gc.collect()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return [by_stem.get(st, np.zeros((0, 6), dtype=np.float32)) for st in expected_stems]


def stage_prep_source():
    """Build clean deduplicated 9-class DsPCBSD+ source dataset (train=5771, val=2051)."""
    ds_root = DATA_ROOT / "dspcb_source_9cls"
    yaml_path = CFG_ROOT / "dspcb_source_9cls.yaml"
    train_img = ds_root / "images" / "train"
    val_img = ds_root / "images" / "val"
    train_lbl = ds_root / "labels" / "train"
    val_lbl = ds_root / "labels" / "val"

    if yaml_path.exists() and train_img.exists() and len(list(train_img.glob("*"))) >= 5771 and len(list(val_img.glob("*"))) >= 2051:
        print("[PREP] dspcb_source_9cls already prepared. Skipping.")
        return

    df = pd.read_csv(DSPCB_MANIFEST)
    role_to_split = {
        "target_adapt_unlabeled": ("train", train_img, train_lbl),
        "dev_diag": ("val", val_img, val_lbl),
    }
    counts = Counter()
    for _, row in df.iterrows():
        role = str(row["routeK_B_role"])
        if role not in role_to_split:
            continue
        _, dst_img_dir, dst_lbl_dir = role_to_split[role]
        orig_split = str(row["split"])  # "train" or "val"
        rel_path = str(row["rel_path"])
        stem = str(row["stem"])
        src_img = DSPCB_YOLO_ROOT / rel_path
        src_lbl = DSPCB_YOLO_ROOT / "labels" / orig_split / f"{stem}.txt"
        safe_copy_or_link(src_img, dst_img_dir / src_img.name)
        dst_lbl = dst_lbl_dir / f"{stem}.txt"
        if src_lbl.exists():
            safe_copy_or_link(src_lbl, dst_lbl)
        else:
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            dst_lbl.write_text("", encoding="utf-8")
        counts[role] += 1

    names_block = "\n".join([f"  {i}: {n}" for i, n in enumerate(DS_CLASSES)])
    yaml_path.write_text(
        f"path: {ds_root}\ntrain: images/train\nval: images/val\nnc: 9\nnames:\n{names_block}\n",
        encoding="utf-8",
    )
    print(f"[PREP] Done. train={counts['target_adapt_unlabeled']}, val={counts['dev_diag']}, yaml={yaml_path}")


def stage_train_source(seed: int):
    run_name = f"rev_source_dspcb_9cls_s{seed}"
    best_pt = RUNS_ROOT / run_name / "weights" / "best.pt"
    if best_pt.exists():
        print(f"[TRAIN] {run_name} already exists at {best_pt}. Skipping.")
        return

    yaml_path = CFG_ROOT / "dspcb_source_9cls.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Missing {yaml_path}. Run --stage prep_source first.")

    init_w = str(PRETRAINED_YOLO11N) if PRETRAINED_YOLO11N.exists() else "yolo11n.pt"
    print(f"\n[TRAIN] Starting {run_name} (init={init_w}, epochs={SRC_EPOCHS}, batch={SRC_BATCH}, amp=False, workers=0)")
    t0 = time.time()
    model = YOLO(init_w)
    model.train(
        data=str(yaml_path),
        epochs=SRC_EPOCHS,
        imgsz=SRC_IMGSZ,
        batch=SRC_BATCH,
        device=0,
        workers=0,
        amp=False,
        mosaic=0.5,
        close_mosaic=10,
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
    return img_dir, imgs, stems, gts_c4, gts_unm, is_empty, is_hard_neg


def evaluate_and_diagnose_split(split_name: str, weight_path: Path):
    img_dir, imgs, stems, gts_c4, gts_unm, is_empty, is_hard_neg = load_pcb_split(split_name)
    preds_all = predict_dir_mapped_to_pcb(weight_path, img_dir, stems, imgsz=640, conf=0.001, batch=4)

    p1_sc = {c: [] for c in CORE4_PCB_IDS}
    p1_tp = {c: [] for c in CORE4_PCB_IDS}
    p2_sc = {c: [] for c in CORE4_PCB_IDS}
    p2_tp = {c: [] for c in CORE4_PCB_IDS}
    cls_ngt = {c: 0 for c in CORE4_PCB_IDS}

    fp_c25 = Counter()
    empty_fp_c25, empty_img_fp_c25 = 0, 0
    empty_fp_c50, empty_img_fp_c50 = 0, 0
    hard_neg_fp_c50 = 0

    # Collect every conf>=0.50 Core-4 prediction with exact GT attribution + physics features
    c50_records = []

    for idx, (img_p, gm, gu, pr_c4, emp, hneg) in enumerate(zip(imgs, gts_c4, gts_unm, preds_all, is_empty, is_hard_neg)):
        # 1) P1 / P2 mAP50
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

        # 2) Operational conf>=0.25 stats + empty-board FP audit
        pc25 = pr_c4[pr_c4[:, 1] >= 0.25] if len(pr_c4) > 0 else np.zeros((0, 6), dtype=np.float32)
        if emp:
            empty_fp_c25 += len(pc25)
            if len(pc25) > 0:
                empty_img_fp_c25 += 1
        if len(pc25) > 0:
            pc25 = pc25[np.argsort(-pc25[:, 1])]
            matched_g = np.zeros(len(gm), dtype=bool)
            im_ = box_iou_matrix(pc25[:, 2:6], gm[:, 1:5]) if len(gm) > 0 else np.zeros((len(pc25), 0))
            iu_ = box_iou_matrix(pc25[:, 2:6], gu[:, 1:5]) if len(gu) > 0 else np.zeros((len(pc25), 0))
            for i in range(len(pc25)):
                pcls = int(pc25[i, 0])
                fp_c25["n_pred"] += 1
                best_s, best_j = -1.0, -1
                if len(gm) > 0:
                    sidx = np.where(gm[:, 0] == pcls)[0]
                    if len(sidx) > 0:
                        bj = sidx[int(np.argmax(im_[i, sidx]))]
                        best_s, best_j = float(im_[i, bj]), int(bj)
                if best_s >= 0.50 and not matched_g[best_j]:
                    matched_g[best_j] = True
                    fp_c25["TP"] += 1
                else:
                    max_m = float(im_[i].max()) if im_.shape[1] > 0 else 0.0
                    max_u = float(iu_[i].max()) if iu_.shape[1] > 0 else 0.0
                    if max_u >= 0.10 and max_u >= max_m:
                        fp_c25["FP_unm"] += 1
                    elif max_m < 0.10 and max_u < 0.10:
                        fp_c25["FP_pure_bkg"] += 1
                    else:
                        fp_c25["FP_loc_or_cls"] += 1

        # 3) High-confidence conf>=0.50 detailed attribution + frozen physics features
        pc50 = pr_c4[pr_c4[:, 1] >= CANDIDATE_CONF_THR] if len(pr_c4) > 0 else np.zeros((0, 6), dtype=np.float32)
        if emp:
            empty_fp_c50 += len(pc50)
            if len(pc50) > 0:
                empty_img_fp_c50 += 1
        if hneg:
            hard_neg_fp_c50 += len(pc50)
        if len(pc50) == 0:
            continue

        pc50 = pc50[np.argsort(-pc50[:, 1])]
        matched_g50 = np.zeros(len(gm), dtype=bool)
        im50 = box_iou_matrix(pc50[:, 2:6], gm[:, 1:5]) if len(gm) > 0 else np.zeros((len(pc50), 0))
        iu50 = box_iou_matrix(pc50[:, 2:6], gu[:, 1:5]) if len(gu) > 0 else np.zeros((len(pc50), 0))

        im_bgr = cv2.imread(str(img_p))
        pmap = extract_image_physics_maps(im_bgr)

        for i in range(len(pc50)):
            pcls = int(pc50[i, 0])
            conf = float(pc50[i, 1])
            xyxy = pc50[i, 2:6]
            best_s, best_j = -1.0, -1
            if len(gm) > 0:
                sidx = np.where(gm[:, 0] == pcls)[0]
                if len(sidx) > 0:
                    bj = sidx[int(np.argmax(im50[i, sidx]))]
                    best_s, best_j = float(im50[i, bj]), int(bj)
            if best_s >= 0.50 and not matched_g50[best_j]:
                matched_g50[best_j] = True
                attr = "TP"
                unm_cls_name = ""
            else:
                max_m = float(im50[i].max()) if im50.shape[1] > 0 else 0.0
                max_u = float(iu50[i].max()) if iu50.shape[1] > 0 else 0.0
                if max_u >= 0.10 and max_u >= max_m:
                    u_idx = int(np.argmax(iu50[i]))
                    u_cls = int(gu[u_idx, 0])
                    unm_cls_name = PCB_CLASSES[u_cls]
                    attr = f"unm_{unm_cls_name}"
                elif max_m >= 0.10:
                    attr = "loc_or_cls_core4"
                    unm_cls_name = ""
                else:
                    attr = "empty_bkg" if emp else "defect_img_bkg"
                    unm_cls_name = ""

            phys = compute_box_physics(pmap, xyxy)
            hole_rej = (pcls == 0) and (phys["near_hole_score"] >= FROZEN_MB_NEAR_HOLE_THR)
            sc_rej = (pcls == 3) and ((phys["attach_log_ratio"] >= FROZEN_SC_ATTACH_LOG_THR) or (phys["dE_ab_copper"] >= FROZEN_SC_DE_AB_THR))
            c50_records.append({
                "split": split_name,
                "stem": img_p.stem,
                "pred_cls_id": pcls,
                "pred_cls": PCB_CLASSES[pcls],
                "conf": conf,
                "attr": attr,
                "is_tp": int(attr == "TP"),
                "is_unm": int(attr.startswith("unm_")),
                "unm_cls": unm_cls_name,
                "is_pure_bkg": int(attr in {"empty_bkg", "defect_img_bkg"}),
                "is_empty_img": int(emp),
                "near_hole_score": phys["near_hole_score"],
                "attach_log_ratio": phys["attach_log_ratio"],
                "dE_ab_copper": phys["dE_ab_copper"],
                "box_copper_frac": phys["box_copper_frac"],
                "hole_rej": int(hole_rej),
                "sc_rej": int(sc_rej),
                "full_rej": int(hole_rej or sc_rej),
            })

        if (idx + 1) % 500 == 0:
            gc.collect()

    # Compute P1/P2 mAP50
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
    n_empty = sum(is_empty)
    n_hneg = sum(is_hard_neg)
    summary_row = {
        "split": split_name,
        "n_images": len(imgs),
        "P1_mAP50": round(float(np.mean(list(p1_aps.values()))), 4),
        "P2_mAP50": round(float(np.mean(list(p2_aps.values()))), 4),
        "AP50_mouse_bite": round(p1_aps[0], 4),
        "AP50_spurious_copper": round(p1_aps[3], 4),
        "AP50_short": round(p1_aps[6], 4),
        "AP50_open": round(p1_aps[7], 4),
        "Rec_c025": round(fp_c25["TP"] / max(tot_gt, 1), 4),
        "P1_Prec_c025": round(fp_c25["TP"] / max(fp_c25["n_pred"], 1), 4),
        "FP_unm_c025": fp_c25["FP_unm"],
        "FP_pure_bkg_c025": fp_c25["FP_pure_bkg"],
        "empty_img_n": n_empty,
        "empty_fp_c025": empty_fp_c25,
        "empty_img_with_fp_c025_pct": round(100.0 * empty_img_fp_c25 / max(n_empty, 1), 2),
        "empty_fp_c050": empty_fp_c50,
        "empty_img_with_fp_c050_pct": round(100.0 * empty_img_fp_c50 / max(n_empty, 1), 2),
        "hard_neg_img_n": n_hneg,
        "hard_neg_fp_c050": hard_neg_fp_c50,
    }
    return summary_row, pd.DataFrame(c50_records)


def audit_pseudo_subsets(df_c50: pd.DataFrame, split_name: str):
    if len(df_c50) == 0:
        return []
    df_full = df_c50[df_c50["full_rej"] == 0]
    k_target = len(df_full)
    df_matched = df_c50.sort_values("conf", ascending=False).head(k_target)
    subsets = [
        ("0_base_c050", df_c50),
        ("1_matched_conf", df_matched),
        ("2a_hole_only", df_c50[df_c50["hole_rej"] == 0]),
        ("2b_sc_only", df_c50[df_c50["sc_rej"] == 0]),
        ("2_physics_gate_full", df_full),
    ]
    base_tp = max(int(df_c50["is_tp"].sum()), 1)
    rows = []
    for name, sub in subsets:
        n = len(sub)
        tp = int(sub["is_tp"].sum())
        unm = int(sub["is_unm"].sum())
        bkg = int(sub["is_pure_bkg"].sum())
        emp_fp = int((sub["attr"] == "empty_bkg").sum())
        rows.append({
            "split": split_name,
            "subset": name,
            "n_kept": n,
            "TP_n": tp,
            "TP_prec_pct": round(100.0 * tp / max(n, 1), 2),
            "eff_TP_recall_vs_base_pct": round(100.0 * tp / base_tp, 2),
            "unm_n": unm,
            "unm_rate_pct": round(100.0 * unm / max(n, 1), 2),
            "unm_copper_burr_n": int((sub["unm_cls"] == "copper_burr").sum()),
            "unm_stain_n": int((sub["unm_cls"] == "stain").sum()),
            "unm_missing_copper_n": int((sub["unm_cls"] == "missing_copper").sum()),
            "unm_scratch_n": int((sub["unm_cls"] == "scratch").sum()),
            "pure_bkg_n": bkg,
            "pure_bkg_rate_pct": round(100.0 * bkg / max(n, 1), 2),
            "empty_img_fp_n": emp_fp,
        })
    return rows


def stage_diag(seed: int):
    weight_path = RUNS_ROOT / f"rev_source_dspcb_9cls_s{seed}" / "weights" / "best.pt"
    if not weight_path.exists():
        raise FileNotFoundError(f"Missing trained source weight: {weight_path}")

    summary_rows, audit_rows, breakdown_rows, feat_rows = [], [], [], []
    # STRICTLY evaluate ONLY val and train_pool in Phase 1; PCB-IND test stays SEALED!
    for split_name in ["val", "train_pool"]:
        print(f"\n[DIAG] Evaluating {weight_path.name} zero-shot on PCB-IND {split_name} ...")
        srow, df_c50 = evaluate_and_diagnose_split(split_name, weight_path)
        summary_rows.append(srow)
        print(f"  {split_name}: P1={srow['P1_mAP50']} P2={srow['P2_mAP50']} Rec@0.25={srow['Rec_c025']} "
              f"EmptyFP@0.50={srow['empty_fp_c050']}/{srow['empty_img_n']} c50_n={len(df_c50)}")

        audit_rows.extend(audit_pseudo_subsets(df_c50, split_name))

        if len(df_c50) > 0:
            # Breakdown by pred_cls x attr
            piv = df_c50.groupby(["pred_cls", "attr"]).size().reset_index(name="count")
            piv.insert(0, "split", split_name)
            breakdown_rows.append(piv)

            # Physics feature distribution stats (check Otsu polarity & feature separation on green PCB-IND)
            for pcls in ["mouse_bite", "spurious_copper"]:
                sub_c = df_c50[df_c50["pred_cls"] == pcls]
                for grp_name, mask in [
                    ("TP", sub_c["is_tp"] == 1),
                    ("unm_copper_burr", sub_c["unm_cls"] == "copper_burr"),
                    ("unm_stain", sub_c["unm_cls"] == "stain"),
                    ("unm_missing_copper", sub_c["unm_cls"] == "missing_copper"),
                    ("unm_scratch", sub_c["unm_cls"] == "scratch"),
                    ("pure_bkg", sub_c["is_pure_bkg"] == 1),
                ]:
                    g = sub_c[mask]
                    if len(g) == 0:
                        continue
                    feat_rows.append({
                        "split": split_name,
                        "pred_cls": pcls,
                        "group": grp_name,
                        "n": len(g),
                        "near_hole_med": round(float(g["near_hole_score"].median()), 3),
                        "attach_log_med": round(float(g["attach_log_ratio"].median()), 3),
                        "dE_ab_med": round(float(g["dE_ab_copper"].median()), 2),
                        "cop_frac_med": round(float(g["box_copper_frac"].median()), 3),
                        "hole_rej_pct": round(100.0 * float(g["hole_rej"].mean()), 1),
                        "sc_rej_pct": round(100.0 * float(g["sc_rej"].mean()), 1),
                    })

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / f"rev_phase1_zeroshot_summary_s{seed}.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(OUT_DIR / f"rev_phase1_physics_gate_audit_s{seed}.csv", index=False)
    if breakdown_rows:
        pd.concat(breakdown_rows, ignore_index=True).to_csv(OUT_DIR / f"rev_phase1_contam_breakdown_c050_s{seed}.csv", index=False)
    if feat_rows:
        pd.DataFrame(feat_rows).to_csv(OUT_DIR / f"rev_phase1_physics_feature_stats_s{seed}.csv", index=False)
    print(f"\n[DIAG] All Phase 1 reverse diagnostic CSVs saved to {OUT_DIR}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["prep_source", "train_source", "diag"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.stage == "prep_source":
        stage_prep_source()
    elif args.stage == "train_source":
        stage_train_source(args.seed)
    elif args.stage == "diag":
        stage_diag(args.seed)


if __name__ == "__main__":
    main()
