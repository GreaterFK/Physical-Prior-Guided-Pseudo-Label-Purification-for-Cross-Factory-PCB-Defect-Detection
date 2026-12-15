import os
import gc
import math
import time
import random
import shutil
import argparse
import urllib.request
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(os.environ.get("PPGST_ROOT", "."))
CS_ROOT = ROOT / "RouteK_B_CrossScale"
DATA_ROOT = CS_ROOT / "data"
CFG_ROOT = CS_ROOT / "configs"
RUNS_ROOT = CS_ROOT / "runs"
OUT_DIR = CS_ROOT / "metrics" / "v11s_generalization"
for d in [DATA_ROOT, CFG_ROOT, RUNS_ROOT, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Exact same source & deduplicated target datasets used in YOLO11n / YOLOv8n
PCB_SOURCE_YAML = ROOT / "RouteK_V2" / "configs" / "train_b100_full.yaml"
PCB_FOLD1_ROOT = ROOT / "RouteK_V2" / "data" / "pcb_ind_batch_disjoint"
ABL_DATA_ROOT = ROOT / "RouteK_B_Ablation" / "data"
DSPCB_ORIG_LBL_TRAIN = ROOT / "DataSets-ABK" / "DsPCBSD+" / "Data_YOLO" / "labels" / "train"

PCB_CLASSES = [
    "mouse_bite", "missing_copper", "scratch", "spurious_copper",
    "copper_burr", "stain", "short", "open"
]
CORE4_DS_TO_PCB = {0: 6, 2: 3, 3: 7, 4: 0}
CORE4_PCB_IDS = sorted(CORE4_DS_TO_PCB.values())  # [0, 3, 6, 7]

# Exact frozen Narrow Path 1 physics thresholds (ZERO retuning!)
CANDIDATE_CONF_THR = 0.50
FROZEN_MB_NEAR_HOLE_THR = 0.55
FROZEN_SC_ATTACH_LOG_THR = 4.50
FROZEN_SC_DE_AB_THR = 22.0

# GTX 1650 (4GB VRAM) safe settings for YOLO11s (~9.4M params): batch=2 (~1.1-1.8 GB VRAM, zero WDDM shared-RAM spill)
SRC_EPOCHS = 40
SRC_BATCH = 2
ST_EPOCHS = 10
ST_LR0 = 0.002
ST_BATCH = 2
PRED_BATCH = 4
IMGSZ = 640
REPLAY_SEED = 20261128
ST_ARMS = ["v11s_Arm1_matched_conf_ST", "v11s_Arm2_physics_gate_ST"]


def now_ts() -> str:
    return time.strftime("%H:%M:%S")


def fmt_dur(sec: float) -> str:
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h > 0 else f"{m}m{s:02d}s"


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
    """Exact same 1500 PCB-IND source replay stems (1000 Core4-pos + 500 non-Core4)."""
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


# ---------------- EXACT FROZEN PHYSICS MAPS (BIT-FOR-BIT IDENTICAL) ----------------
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


def predict_dir(weight_path: Path, img_dir: Path, expected_stems: list, imgsz=640, conf=0.001, batch=4, tag="Infer"):
    """Single directory-string streaming inference (constant low RAM, aligned by stem)."""
    model = YOLO(str(weight_path))
    by_stem = {}
    total_n = max(len(expected_stems), 1)
    t_start = time.time()
    t_last = t_start
    for idx, r in enumerate(model.predict(str(img_dir), imgsz=imgsz, conf=conf, iou=0.70, max_det=300, batch=batch, verbose=False, stream=True)):
        st = Path(r.path).stem
        if r.boxes is None or len(r.boxes) == 0:
            by_stem[st] = np.zeros((0, 6), dtype=np.float32)
        else:
            cls = r.boxes.cls.cpu().numpy().reshape(-1, 1)
            cf = r.boxes.conf.cpu().numpy().reshape(-1, 1)
            xyxy = r.boxes.xyxy.cpu().numpy()
            by_stem[st] = np.hstack([cls, cf, xyxy]).astype(np.float32)
        done = idx + 1
        now = time.time()
        if done % 1000 == 0 or (now - t_last) >= 60.0 or done == total_n:
            el = now - t_start
            eta = el * (total_n - done) / max(done, 1)
            print(f"  [TIME {now_ts()}] {tag} {done}/{total_n} ({100.0 * done / total_n:.1f}%) | elapsed={fmt_dur(el)} | ETA={fmt_dur(eta)}", flush=True)
            t_last = now
        if done % 1000 == 0:
            gc.collect()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return [by_stem.get(st, np.zeros((0, 6), dtype=np.float32)) for st in expected_stems]


def ensure_yolo11s_weights() -> Path:
    w_dir = CS_ROOT / "weights"
    w_dir.mkdir(parents=True, exist_ok=True)
    w_path = w_dir / "yolo11s.pt"
    if w_path.exists() and w_path.stat().st_size > 10_000_000:
        return w_path
    tmp_path = w_dir / "yolo11s_download.tmp"
    urls = [
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt",
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt",
    ]
    last_err = None
    for url in urls:
        try:
            print(f"[WEIGHTS] Downloading {url} -> {w_path} ...", flush=True)
            if tmp_path.exists():
                tmp_path.unlink()
            urllib.request.urlretrieve(url, str(tmp_path))
            if tmp_path.exists() and tmp_path.stat().st_size > 10_000_000:
                tmp_path.replace(w_path)
                print(f"[WEIGHTS] Saved {w_path} ({w_path.stat().st_size / 1e6:.2f} MB)", flush=True)
                return w_path
        except Exception as e:
            last_err = e
            print(f"[WEIGHTS] Download failed for {url}: {e}", flush=True)
    raise RuntimeError(f"Failed to download yolo11s.pt into {w_path}: {last_err}")


def completed_epochs(run_dir: Path) -> int:
    res = run_dir / "results.csv"
    if not res.exists():
        return 0
    lines = [l for l in res.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    return max(0, len(lines) - 1)


def attach_callbacks(model: YOLO, total_epochs: int, label: str):
    t_start = time.time()
    state = {"n": 0, "ep_start": t_start}
    def on_batch_end(trainer):
        state["n"] += 1
        if state["n"] % 200 == 0:
            gc.collect()
    def on_epoch_start(trainer):
        state["ep_start"] = time.time()
    def on_epoch_end(trainer):
        now = time.time()
        ep = int(getattr(trainer, "epoch", 0)) + 1
        tot = int(getattr(trainer, "epochs", total_epochs))
        ep_dt = now - state["ep_start"]
        elapsed = now - t_start
        eta = (elapsed / max(ep, 1)) * max(tot - ep, 0)
        print(f"  [TIME {now_ts()}] {label} Epoch {ep}/{tot} | ep={fmt_dur(ep_dt)} | elapsed={fmt_dur(elapsed)} | ETA={fmt_dur(eta)}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    model.add_callback("on_train_batch_end", on_batch_end)
    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_train_epoch_end", on_epoch_end)


def stage_train_source(seed: int):
    run_name = f"v11s_source_pcb_s{seed}"
    run_dir = RUNS_ROOT / run_name
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    done_ep = completed_epochs(run_dir)
    if best_pt.exists() and done_ep >= SRC_EPOCHS:
        print(f"[SRC_TRAIN] {run_name} already completed ({done_ep} epochs) at {best_pt}. Skipping.", flush=True)
        return

    if not PCB_SOURCE_YAML.exists():
        raise FileNotFoundError(f"Missing PCB source yaml: {PCB_SOURCE_YAML}")

    t0 = time.time()
    if last_pt.exists() and 0 < done_ep < SRC_EPOCHS:
        print(f"\n[SRC_TRAIN] Resuming {run_name} from epoch {done_ep + 1}/{SRC_EPOCHS} using {last_pt}", flush=True)
        model = YOLO(str(last_pt))
        attach_callbacks(model, total_epochs=SRC_EPOCHS, label=run_name)
        model.train(resume=True)
    else:
        pretrained_w = ensure_yolo11s_weights()
        print(f"\n[SRC_TRAIN] Starting {run_name} ({pretrained_w}, epochs={SRC_EPOCHS}, batch={SRC_BATCH}, amp=False, workers=0)", flush=True)
        model = YOLO(str(pretrained_w))
        attach_callbacks(model, total_epochs=SRC_EPOCHS, label=run_name)
        model.train(
            data=str(PCB_SOURCE_YAML),
            epochs=SRC_EPOCHS,
            imgsz=IMGSZ,
            batch=SRC_BATCH,
            device=0,
            workers=0,
            amp=False,
            seed=seed,
            deterministic=False,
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
    print(f"[SRC_TRAIN] {run_name} finished in {fmt_dur(time.time() - t0)} -> {best_pt}", flush=True)


def build_st_dataset(arm_name: str, seed: int, kept_by_stem: dict, target_img_map: dict, replay_stems: set):
    ds_root = DATA_ROOT / f"st_{arm_name}_s{seed}"
    yaml_path = CFG_ROOT / f"st_{arm_name}_s{seed}.yaml"
    tr_img = ds_root / "images" / "train"
    tr_lbl = ds_root / "labels" / "train"
    val_img = PCB_FOLD1_ROOT / "images" / "val"

    if ds_root.exists():
        shutil.rmtree(ds_root)
    tr_img.mkdir(parents=True, exist_ok=True)
    tr_lbl.mkdir(parents=True, exist_ok=True)

    src_img_dir = PCB_FOLD1_ROOT / "images" / "train_pool"
    src_lbl_dir = PCB_FOLD1_ROOT / "labels" / "train_pool"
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

    n_tgt_imgs, n_tgt_boxes = 0, 0
    for st, boxes in kept_by_stem.items():
        if not boxes:
            continue
        img_p = target_img_map[st]
        im = cv2.imread(str(img_p))
        H, W = im.shape[:2]
        safe_copy_or_link(img_p, tr_img / f"tgt_{img_p.name}")
        lines = []
        for pcb_cls, x1, y1, x2, y2 in boxes:
            cx = np.clip(((x1 + x2) / 2.0) / W, 0.0, 1.0)
            cy = np.clip(((y1 + y2) / 2.0) / H, 0.0, 1.0)
            bw = np.clip((x2 - x1) / W, 1e-4, 1.0)
            bh = np.clip((y2 - y1) / H, 1e-4, 1.0)
            lines.append(f"{int(pcb_cls)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            n_tgt_boxes += 1
        (tr_lbl / f"tgt_{st}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        n_tgt_imgs += 1

    names_block = "\n".join([f"  {i}: {n}" for i, n in enumerate(PCB_CLASSES)])
    yaml_path.write_text(
        f"path: {ds_root}\ntrain: images/train\nval: {val_img}\nnc: 8\nnames:\n{names_block}\n",
        encoding="utf-8",
    )
    print(f"[PREP_ST] {arm_name}_s{seed}: src_replay={n_src}, tgt_imgs={n_tgt_imgs}, tgt_boxes={n_tgt_boxes}", flush=True)


def audit_pseudo_list(seed: int, set_name: str, clist: list, target_img_map: dict, total_target_imgs: int, base_tp_n: int = None):
    by_stem = {}
    for _, st, pcb_cls, x1, y1, x2, y2, _ in clist:
        by_stem.setdefault(st, []).append((pcb_cls, x1, y1, x2, y2))

    tp_n, sp_bmfo_sc, hb_mb, n_sc, n_mb = 0, 0, 0, 0, 0
    for st, boxes in by_stem.items():
        im = cv2.imread(str(target_img_map[st]))
        H, W = im.shape[:2]
        gm, gu = [], []
        for c, cx, cy, w, h in read_yolo_labels(DSPCB_ORIG_LBL_TRAIN / f"{st}.txt"):
            x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
            if c in CORE4_DS_TO_PCB:
                gm.append([CORE4_DS_TO_PCB[c], x1, y1, x2, y2])
            else:
                gu.append([c, x1, y1, x2, y2])
        gm = np.asarray(gm, dtype=np.float32) if gm else np.zeros((0, 5), dtype=np.float32)
        gu = np.asarray(gu, dtype=np.float32) if gu else np.zeros((0, 5), dtype=np.float32)

        p_arr = np.asarray([[b[1], b[2], b[3], b[4]] for b in boxes], dtype=np.float32)
        im_ = box_iou_matrix(p_arr, gm[:, 1:5]) if len(gm) > 0 else np.zeros((len(boxes), 0))
        iu_ = box_iou_matrix(p_arr, gu[:, 1:5]) if len(gu) > 0 else np.zeros((len(boxes), 0))
        matched_g = np.zeros(len(gm), dtype=bool)
        for i, (pcls, _, _, _, _) in enumerate(boxes):
            if pcls == 3:
                n_sc += 1
            elif pcls == 0:
                n_mb += 1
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
                max_m = float(im_[i].max()) if im_.shape[1] > 0 else 0.0
                max_u = float(iu_[i].max()) if iu_.shape[1] > 0 else 0.0
                if max_u >= 0.10 and max_u >= max_m:
                    u_cls = int(gu[int(np.argmax(iu_[i])), 0])
                    if pcls == 3 and u_cls in {1, 8}:
                        sp_bmfo_sc += 1
                    elif pcls == 0 and u_cls == 5:
                        hb_mb += 1

    n_kept = len(clist)
    target_contam_n = sp_bmfo_sc + hb_mb
    denom_tp = base_tp_n if base_tp_n is not None else max(tp_n, 1)
    return {
        "seed": seed,
        "pseudo_set": set_name,
        "n_pseudo_kept": n_kept,
        "target_img_coverage_n": len(by_stem),
        "target_img_coverage_pct": round(100.0 * len(by_stem) / max(total_target_imgs, 1), 2),
        "pseudo_TP_n": tp_n,
        "pseudo_TP_prec_pct": round(100.0 * tp_n / max(n_kept, 1), 2),
        "SP_BMFO_to_SC_rate_pct": round(100.0 * sp_bmfo_sc / max(n_sc, 1), 2),
        "HB_to_MB_rate_pct": round(100.0 * hb_mb / max(n_mb, 1), 2),
        "target_contam_n": target_contam_n,
        "target_contam_rate_pct": round(100.0 * target_contam_n / max(n_kept, 1), 2),
        "effective_TP_recall_vs_base_pct": round(100.0 * tp_n / max(denom_tp, 1), 2),
    }


def stage_prep_st(seed: int):
    src_weight = RUNS_ROOT / f"v11s_source_pcb_s{seed}" / "weights" / "best.pt"
    if not src_weight.exists():
        raise FileNotFoundError(f"Missing YOLO11s source weight: {src_weight}")

    audit_csv = OUT_DIR / f"v11s_pseudo_audit_s{seed}.csv"
    if audit_csv.exists() and all((CFG_ROOT / f"st_{arm}_s{seed}.yaml").exists() for arm in ST_ARMS):
        print(f"[PREP_ST] YOLO11s ST datasets & audit for seed={seed} already exist. Skipping.", flush=True)
        return

    tgt_img_dir = ABL_DATA_ROOT / "dspcb_target_adapt_unlabeled" / "images"
    tgt_imgs = sorted([p for p in tgt_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    tgt_stems = [p.stem for p in tgt_imgs]
    tgt_img_map = {p.stem: p for p in tgt_imgs}

    print(f"[PREP_ST] Streaming inference on DsPCBSD+ target_adapt ({len(tgt_imgs)} imgs) with {src_weight.name} ...", flush=True)
    preds = predict_dir(src_weight, tgt_img_dir, tgt_stems, imgsz=IMGSZ, conf=CANDIDATE_CONF_THR, batch=PRED_BATCH, tag=f"v11s_s{seed}_Adapt")

    all_cands = []
    t_phys = time.time()
    t_last = t_phys
    tot_n = max(len(tgt_stems), 1)
    for idx, (st, pr) in enumerate(zip(tgt_stems, preds)):
        done = idx + 1
        now = time.time()
        if done % 1000 == 0 or (now - t_last) >= 60.0 or done == tot_n:
            el = now - t_phys
            eta = el * (tot_n - done) / max(done, 1)
            print(f"  [TIME {now_ts()}] PhysicsGate {done}/{tot_n} ({100.0 * done / tot_n:.1f}%) | elapsed={fmt_dur(el)} | ETA={fmt_dur(eta)}", flush=True)
            t_last = now
        if len(pr) == 0:
            continue
        pr_c4 = pr[np.isin(pr[:, 0], CORE4_PCB_IDS)]
        if len(pr_c4) == 0:
            continue
        im_bgr = cv2.imread(str(tgt_img_map[st]))
        pmap = extract_image_physics_maps(im_bgr)
        for row in pr_c4:
            pcls = int(row[0])
            cf = float(row[1])
            xyxy = row[2:6]
            rej = False
            if pcls == 0:
                rej = check_hole_reject(pmap, xyxy)
            elif pcls == 3:
                rej = check_sc_reject(pmap, xyxy)
            all_cands.append((cf, st, pcls, float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]), rej))
        if done % 500 == 0:
            gc.collect()

    arm2_list = [c for c in all_cands if not c[7]]
    k_budget = len(arm2_list)
    arm1_list = sorted(all_cands, key=lambda x: -x[0])[:k_budget]

    r0 = audit_pseudo_list(seed, "0_base_c050", all_cands, tgt_img_map, len(tgt_imgs))
    r1 = audit_pseudo_list(seed, "1_matched_conf", arm1_list, tgt_img_map, len(tgt_imgs), base_tp_n=r0["pseudo_TP_n"])
    r2 = audit_pseudo_list(seed, "2_physics_gate", arm2_list, tgt_img_map, len(tgt_imgs), base_tp_n=r0["pseudo_TP_n"])
    pd.DataFrame([r0, r1, r2]).to_csv(audit_csv, index=False)
    print(f"[AUDIT] v11s s{seed} matched_conf contam={r1['target_contam_rate_pct']}% TP_prec={r1['pseudo_TP_prec_pct']}% | "
          f"physics_gate contam={r2['target_contam_rate_pct']}% TP_prec={r2['pseudo_TP_prec_pct']}%", flush=True)

    def group_by_stem(clist):
        d = {}
        for _, st, pcls, x1, y1, x2, y2, _ in clist:
            d.setdefault(st, []).append((pcls, x1, y1, x2, y2))
        return d

    replay_stems = get_deterministic_source_replay_stems()
    build_st_dataset("v11s_Arm1_matched_conf_ST", seed, group_by_stem(arm1_list), tgt_img_map, replay_stems)
    build_st_dataset("v11s_Arm2_physics_gate_ST", seed, group_by_stem(arm2_list), tgt_img_map, replay_stems)


def stage_train_st(seed: int, arm: str):
    run_name = f"{arm}_s{seed}"
    run_dir = RUNS_ROOT / run_name
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    done_ep = completed_epochs(run_dir)
    if best_pt.exists() and done_ep >= ST_EPOCHS:
        print(f"[ST_TRAIN] {run_name} already completed ({done_ep} epochs) at {best_pt}. Skipping.", flush=True)
        return

    src_weight = RUNS_ROOT / f"v11s_source_pcb_s{seed}" / "weights" / "best.pt"
    yaml_path = CFG_ROOT / f"st_{arm}_s{seed}.yaml"
    if not src_weight.exists() or not yaml_path.exists():
        raise FileNotFoundError(f"Missing weight or yaml: {src_weight}, {yaml_path}")

    t0 = time.time()
    if last_pt.exists() and 0 < done_ep < ST_EPOCHS:
        print(f"\n[ST_TRAIN] Resuming {run_name} from epoch {done_ep + 1}/{ST_EPOCHS} using {last_pt}", flush=True)
        model = YOLO(str(last_pt))
        attach_callbacks(model, total_epochs=ST_EPOCHS, label=run_name)
        model.train(resume=True)
    else:
        print(f"\n[ST_TRAIN] Starting {run_name} (epochs={ST_EPOCHS}, batch={ST_BATCH}, lr0={ST_LR0}, amp=False, workers=0, mosaic=0.0)", flush=True)
        model = YOLO(str(src_weight))
        attach_callbacks(model, total_epochs=ST_EPOCHS, label=run_name)
        model.train(
            data=str(yaml_path),
            epochs=ST_EPOCHS,
            imgsz=IMGSZ,
            batch=ST_BATCH,
            lr0=ST_LR0,
            device=0,
            workers=0,
            amp=False,
            mosaic=0.0,
            seed=seed,
            deterministic=False,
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
    print(f"[ST_TRAIN] {run_name} finished in {fmt_dur(time.time() - t0)} -> {best_pt}", flush=True)


def load_dspcb_eval_set(split_dir: Path):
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


def evaluate_core4_dspcb(gts_c4, gts_unm, preds_all):
    p1_sc = {c: [] for c in CORE4_PCB_IDS}
    p1_tp = {c: [] for c in CORE4_PCB_IDS}
    p2_sc = {c: [] for c in CORE4_PCB_IDS}
    p2_tp = {c: [] for c in CORE4_PCB_IDS}
    cls_ngt = {c: 0 for c in CORE4_PCB_IDS}
    fp_c25 = Counter()
    c50 = Counter()

    for gm, gu, pr_all in zip(gts_c4, gts_unm, preds_all):
        pr_c4 = pr_all[np.isin(pr_all[:, 0], CORE4_PCB_IDS)] if len(pr_all) > 0 else np.zeros((0, 6), dtype=np.float32)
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

        for thr, cnt in [(0.25, fp_c25), (0.50, c50)]:
            pc = pr_c4[pr_c4[:, 1] >= thr] if len(pr_c4) > 0 else np.zeros((0, 6), dtype=np.float32)
            if len(pc) == 0:
                continue
            pc = pc[np.argsort(-pc[:, 1])]
            matched_g = np.zeros(len(gm), dtype=bool)
            im_ = box_iou_matrix(pc[:, 2:6], gm[:, 1:5]) if len(gm) > 0 else np.zeros((len(pc), 0))
            iu_ = box_iou_matrix(pc[:, 2:6], gu[:, 1:5]) if len(gu) > 0 else np.zeros((len(pc), 0))
            for i in range(len(pc)):
                pcls = int(pc[i, 0])
                cnt["n_pred"] += 1
                if pcls == 3:
                    cnt["n_sc"] += 1
                elif pcls == 0:
                    cnt["n_mb"] += 1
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
                        u_cls = int(gu[int(np.argmax(iu_[i])), 0])
                        if pcls == 3 and u_cls in {1, 8}:
                            cnt["SP_BMFO_to_SC"] += 1
                        elif pcls == 0 and u_cls == 5:
                            cnt["HB_to_MB"] += 1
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
    t_contam = c50["SP_BMFO_to_SC"] + c50["HB_to_MB"]
    return {
        "P1_mAP50": round(float(np.mean(list(p1_aps.values()))), 4),
        "P2_mAP50": round(float(np.mean(list(p2_aps.values()))), 4),
        "AP50_mouse_bite": round(p1_aps[0], 4),
        "AP50_spurious_copper": round(p1_aps[3], 4),
        "AP50_short": round(p1_aps[6], 4),
        "AP50_open": round(p1_aps[7], 4),
        "Rec_c025": round(fp_c25["TP"] / max(tot_gt, 1), 4),
        "P1_Prec_c025": round(fp_c25["TP"] / max(fp_c25["n_pred"], 1), 4),
        "c50_n_pred": c50["n_pred"],
        "c50_TP_prec_pct": round(100.0 * c50["TP"] / max(c50["n_pred"], 1), 2),
        "c50_SP_BMFO_to_SC_rate_pct": round(100.0 * c50["SP_BMFO_to_SC"] / max(c50["n_sc"], 1), 2),
        "c50_HB_to_MB_rate_pct": round(100.0 * c50["HB_to_MB"] / max(c50["n_mb"], 1), 2),
        "c50_target_contam_rate_pct": round(100.0 * t_contam / max(c50["n_pred"], 1), 2),
    }


def stage_eval(seeds: list):
    splits = [
        ("dev_diag", ABL_DATA_ROOT / "dspcb_dev_diag"),
        ("target_confirm_SEALED", ABL_DATA_ROOT / "dspcb_target_confirm_SEALED"),
    ]
    rows = []
    for split_name, split_dir in splits:
        img_dir, stems, gts_c4, gts_unm = load_dspcb_eval_set(split_dir)
        for seed in seeds:
            arm_weights = [
                ("v11s_Arm0_source_only", RUNS_ROOT / f"v11s_source_pcb_s{seed}" / "weights" / "best.pt"),
                ("v11s_Arm1_matched_conf_ST", RUNS_ROOT / f"v11s_Arm1_matched_conf_ST_s{seed}" / "weights" / "best.pt"),
                ("v11s_Arm2_physics_gate_ST", RUNS_ROOT / f"v11s_Arm2_physics_gate_ST_s{seed}" / "weights" / "best.pt"),
            ]
            for arm_name, wpath in arm_weights:
                if not wpath.exists():
                    raise FileNotFoundError(f"Missing weight: {wpath}")
                print(f"[EVAL] {split_name} | {arm_name} | s{seed} ...", flush=True)
                preds = predict_dir(wpath, img_dir, stems, imgsz=IMGSZ, conf=0.001, batch=PRED_BATCH, tag=f"{split_name}_{arm_name}_s{seed}")
                res = evaluate_core4_dspcb(gts_c4, gts_unm, preds)
                rows.append({"split": split_name, "arm": arm_name, "seed": seed, **res})
                print(f"  P1={res['P1_mAP50']} P2={res['P2_mAP50']} MB={res['AP50_mouse_bite']} SC={res['AP50_spurious_copper']} "
                      f"contam@0.50={res['c50_target_contam_rate_pct']}%", flush=True)

    df_all = pd.DataFrame(rows)
    df_all.to_csv(OUT_DIR / "v11s_results_per_seed.csv", index=False)

    df_seal = df_all[df_all["split"] == "target_confirm_SEALED"]
    num_cols = [
        "P1_mAP50", "P2_mAP50", "AP50_mouse_bite", "AP50_spurious_copper",
        "AP50_short", "AP50_open", "Rec_c025", "c50_SP_BMFO_to_SC_rate_pct",
        "c50_HB_to_MB_rate_pct", "c50_target_contam_rate_pct",
    ]
    arm_order = ["v11s_Arm0_source_only", "v11s_Arm1_matched_conf_ST", "v11s_Arm2_physics_gate_ST"]
    df_sum = df_seal.groupby("arm", as_index=False)[num_cols].mean()
    df_sum["arm"] = pd.Categorical(df_sum["arm"], categories=arm_order, ordered=True)
    df_sum = df_sum.sort_values("arm").round(4)
    df_sum.to_csv(OUT_DIR / "v11s_results_summary.csv", index=False)
    print(f"\n[EVAL] Saved YOLO11s results (seeds={seeds}) to {OUT_DIR}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["train_source", "prep_st", "train_st", "eval"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--arm", type=str, default="v11s_Arm1_matched_conf_ST")
    args = parser.parse_args()

    t0 = time.time()
    print(f"[STAGE START {now_ts()}] stage={args.stage} seed={args.seed} arm={args.arm}", flush=True)
    if args.stage == "train_source":
        stage_train_source(args.seed)
    elif args.stage == "prep_st":
        stage_prep_st(args.seed)
    elif args.stage == "train_st":
        stage_train_st(args.seed, args.arm)
    elif args.stage == "eval":
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        stage_eval(seeds)
    print(f"[STAGE END   {now_ts()}] stage={args.stage} total_elapsed={fmt_dur(time.time() - t0)}", flush=True)


if __name__ == "__main__":
    main()
