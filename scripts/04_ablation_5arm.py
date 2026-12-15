import os
import gc
import math
import time
import random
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
EXP_ROOT = ROOT / "RouteK_B_Ablation"
SRC_DATA_ROOT = EXP_ROOT / "data"
DATA_ROOT = EXP_ROOT / "data"
CFG_ROOT = EXP_ROOT / "configs"
RUNS_ROOT = EXP_ROOT / "runs"
PREV_METRIC_DIR = EXP_ROOT / "metrics" / "narrow1_capped_confirm"
OUT_DIR = EXP_ROOT / "metrics" / "narrow1_ablation"
for d in [DATA_ROOT, CFG_ROOT, RUNS_ROOT, OUT_DIR]:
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
CORE4_DS_TO_PCB = {0: 6, 2: 3, 3: 7, 4: 0}
CORE4_PCB_IDS = sorted(CORE4_DS_TO_PCB.values())  # [0, 3, 6, 7]

# ---------------- FROZEN PARAMS (100% IDENTICAL TO Arm1 / Arm2) ----------------
SEEDS = [42, 1024, 2026]
ABLATION_ARMS = ["Arm2a_hole_only_ST", "Arm2b_sc_only_ST"]
CANDIDATE_CONF_THR = 0.50
FROZEN_MB_NEAR_HOLE_THR = 0.55
FROZEN_SC_ATTACH_LOG_THR = 4.50
FROZEN_SC_DE_AB_THR = 22.0

ST_EPOCHS = 10
ST_LR0 = 0.002
ST_BATCH = 6
ST_IMGSZ = 640
REPLAY_SEED = 20261128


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


def get_deterministic_source_replay_stems():
    """Exact same 1500 source replay stems (1000 Core4-pos + 500 non-Core4 anchor) used in Arm1/Arm2."""
    src_lbl_dir = PCB_FOLD1_ROOT / "labels" / "train_pool"
    core4_set = set(CORE4_PCB_IDS)
    pos_stems, neg_stems = [], []
    for p in sorted(src_lbl_dir.glob("*.txt")):
        lines = [l.strip().split() for l in p.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        has_c4 = any(int(float(parts[0])) in core4_set for parts in lines if len(parts) >= 5)
        (pos_stems if has_c4 else neg_stems).append(p.stem)
    rng = random.Random(REPLAY_SEED)
    rng.shuffle(pos_stems)
    rng.shuffle(neg_stems)
    return set(pos_stems[:1000] + neg_stems[:500])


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
    """MB drill-hole neighborhood prior."""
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
    """SC copper topology attachment + self-normalized chroma consistency prior."""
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


def predict_dir(weight_path: Path, img_dir: Path, expected_stems: list, imgsz=640, conf=0.001, batch=4):
    """Single directory-string streaming inference (constant low RAM, aligned by stem)."""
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
    return img_dir, stems, gts_c4, gts_unm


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

        for c in CORE4_PCB_IDS:
            gc_b = gm[gm[:, 0] == c]
            pc = pr_c4[pr_c4[:, 0] == c]
            cls_ngt[c] += len(gc_b)
            if len(pc) == 0:
                continue
            order = np.argsort(-pc[:, 1])
            pc = pc[order]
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
                    if pcls == 3 and best_u_id in (1, 8):
                        counter_obj["contam_SP_BMFO_to_SC"] += 1
                elif max_m >= 0.10:
                    counter_obj["FP_core4_loc"] += 1
                elif max_u >= 0.10:
                    counter_obj["FP_unm_01_05"] += 1
                    if pcls == 0 and best_u_id == 5:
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


def build_ablation_dataset(arm_tag: str, seed: int, adapt_imgs: list, cands: list, keep_mask: np.ndarray, replay_stems: set):
    ds_root = DATA_ROOT / f"narrow1_{arm_tag}_s{seed}"
    img_dir = ds_root / "images" / "train"
    lbl_dir = ds_root / "labels" / "train"
    if ds_root.exists():
        shutil.rmtree(ds_root)
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # 1) Exact same 1500 deterministic source replay images as Arm1 / Arm2
    src_im = PCB_FOLD1_ROOT / "images" / "train_pool"
    src_lb = PCB_FOLD1_ROOT / "labels" / "train_pool"
    for p in sorted(src_im.iterdir()):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if p.stem in replay_stems:
            safe_copy_or_link(p, img_dir / f"src_{p.name}")
            safe_copy_or_link(src_lb / f"{p.stem}.txt", lbl_dir / f"src_{p.stem}.txt")

    # 2) Kept target pseudo-labeled images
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


def run_prep_one(seed: int):
    yaml_a = CFG_ROOT / f"narrow1_Arm2a_hole_only_ST_s{seed}.yaml"
    yaml_b = CFG_ROOT / f"narrow1_Arm2b_sc_only_ST_s{seed}.yaml"
    aud_csv = OUT_DIR / "narrow1_ablation_pseudo_audit.csv"
    if yaml_a.exists() and yaml_b.exists() and aud_csv.exists():
        df_chk = pd.read_csv(aud_csv)
        if (df_chk["seed"] == seed).any():
            print(f"[ABLATION PREP s{seed}] Already completed, skipping.")
            return

    t0 = time.time()
    adapt_dir = SRC_DATA_ROOT / "dspcb_target_adapt_unlabeled" / "images"
    adapt_imgs = sorted([p for p in adapt_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    adapt_stems = [p.stem for p in adapt_imgs]
    print(f"[ABLATION PREP s{seed}] Inferring teacher on target_adapt ({len(adapt_imgs)} imgs) ...")
    preds_all = predict_dir(FULL_MODELS[seed], adapt_dir, adapt_stems, imgsz=ST_IMGSZ, conf=CANDIDATE_CONF_THR, batch=4)

    cands = []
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
            rej_hole = check_hole_reject(pmap, [x1, y1, x2, y2]) if (pmap is not None and pcls == 0) else False
            rej_sc = check_sc_reject(pmap, [x1, y1, x2, y2]) if (pmap is not None and pcls == 3) else False
            cands.append({
                "img_idx": img_idx, "stem": p.stem, "cls": pcls, "conf": pconf,
                "xyxy": [x1, y1, x2, y2], "xywhn": [cx, cy, bw, bh],
                "rej_hole": rej_hole, "rej_sc": rej_sc,
            })

    mask_hole_only = np.array([not c["rej_hole"] for c in cands], dtype=bool)
    mask_sc_only = np.array([not c["rej_sc"] for c in cands], dtype=bool)

    # Post-hoc pseudo-label audit (reporting only)
    by_img = defaultdict(list)
    for idx, c in enumerate(cands):
        by_img[c["img_idx"]].append(idx)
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

    aud_rows = [
        audit_mask(mask_hole_only, "Arm2a_hole_only"),
        audit_mask(mask_sc_only, "Arm2b_sc_only"),
    ]
    replay_stems = get_deterministic_source_replay_stems()
    build_ablation_dataset("Arm2a_hole_only_ST", seed, adapt_imgs, cands, mask_hole_only, replay_stems)
    build_ablation_dataset("Arm2b_sc_only_ST", seed, adapt_imgs, cands, mask_sc_only, replay_stems)

    df_new = pd.DataFrame(aud_rows)
    if aud_csv.exists():
        df_old = pd.read_csv(aud_csv)
        df_old = df_old[df_old["seed"] != seed]
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(aud_csv, index=False)
    print(f"[ABLATION PREP s{seed}] Done in {time.time() - t0:.1f}s.")
    print(df_new[["pseudo_set", "n_pseudo_kept", "pseudo_TP_prec_pct", "SP_BMFO_to_SC_rate_pct", "HB_to_MB_rate_pct", "target_contam_rate_pct"]].to_string(index=False))


def run_train_one(seed: int, arm_tag: str):
    run_name = f"narrow1_{arm_tag}_s{seed}"
    best_pt = RUNS_ROOT / run_name / "weights" / "best.pt"
    if best_pt.exists():
        print(f"[TRAIN] {run_name} already exists, skipping.")
        return
    yaml_p = CFG_ROOT / f"narrow1_{arm_tag}_s{seed}.yaml"
    print(f"[TRAIN] {run_name} ({ST_EPOCHS} epochs, lr0={ST_LR0}, batch={ST_BATCH}, workers=0, amp=False, mosaic=0.0) ...")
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
    dev_dir, dev_stems, dev_gts_c4, dev_gts_unm = load_target_eval_set(SRC_DATA_ROOT / "dspcb_dev_diag")
    conf_dir, conf_stems, conf_gts_c4, conf_gts_unm = load_target_eval_set(SRC_DATA_ROOT / "dspcb_target_confirm_SEALED")
    print(f"[ABLATION EVAL] Loaded dev_diag={len(dev_stems)} imgs | target_confirm_SEALED={len(conf_stems)} imgs")

    new_rows = []
    for seed in SEEDS:
        for arm_name in ABLATION_ARMS:
            wpath = RUNS_ROOT / f"narrow1_{arm_name}_s{seed}" / "weights" / "best.pt"
            for split_name, sdir, stems, gc4, gunm in [
                ("dev_diag", dev_dir, dev_stems, dev_gts_c4, dev_gts_unm),
                ("target_confirm_SEALED", conf_dir, conf_stems, conf_gts_c4, conf_gts_unm),
            ]:
                preds = predict_dir(wpath, sdir, stems, imgsz=ST_IMGSZ, conf=0.001, batch=4)
                res = evaluate_core4_full(gc4, gunm, preds)
                new_rows.append({"split": split_name, "arm": arm_name, "seed": seed, **res})

    df_new = pd.DataFrame(new_rows)
    prev_csv = PREV_METRIC_DIR / "narrow1_downstream_results_per_seed.csv"
    if prev_csv.exists():
        df_prev = pd.read_csv(prev_csv)
        df_all = pd.concat([df_prev, df_new], ignore_index=True)
    else:
        df_all = df_new

    arm_order = [
        "Arm0_source_only",
        "Arm1_matched_conf_ST",
        "Arm2a_hole_only_ST",
        "Arm2b_sc_only_ST",
        "Arm2_physics_gate_ST",
    ]
    df_all["arm"] = pd.Categorical(df_all["arm"], categories=arm_order, ordered=True)
    df_all = df_all.sort_values(["split", "arm", "seed"]).reset_index(drop=True)
    df_all.to_csv(OUT_DIR / "narrow1_ablation_5arm_per_seed.csv", index=False)

    dc = df_all[df_all["split"] == "target_confirm_SEALED"]
    cols_sum = [
        "P1_mAP50", "P2_mAP50", "AP50_mouse_bite", "AP50_spurious_copper",
        "AP50_short", "AP50_open", "Rec_c025",
        "c50_SP_BMFO_to_SC_rate_pct", "c50_HB_to_MB_rate_pct", "c50_target_contam_rate_pct"
    ]
    df_sum = dc.groupby("arm", observed=True)[cols_sum].mean().round(4)
    df_sum.to_csv(OUT_DIR / "narrow1_ablation_5arm_summary.csv")

    print("\n================ 5-ARM COMPONENT ABLATION ON target_confirm_SEALED (3-seed mean) ================")
    print(df_sum.to_string())
    print("\n================ 5-ARM WORST SEED (MIN P1_mAP50) ================")
    print(dc.groupby("arm", observed=True)[["P1_mAP50", "P2_mAP50", "AP50_mouse_bite", "AP50_spurious_copper", "AP50_short", "AP50_open"]].min().round(4).to_string())
    print(f"\n[ABLATION EVAL] Done in {time.time() - t0:.1f}s. Saved to {OUT_DIR}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "train", "eval"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arm", type=str, default="Arm2a_hole_only_ST")
    args = ap.parse_args()
    if args.stage == "prep":
        run_prep_one(args.seed)
    elif args.stage == "train":
        run_train_one(args.seed, args.arm)
    elif args.stage == "eval":
        run_eval()


if __name__ == "__main__":
    main()
