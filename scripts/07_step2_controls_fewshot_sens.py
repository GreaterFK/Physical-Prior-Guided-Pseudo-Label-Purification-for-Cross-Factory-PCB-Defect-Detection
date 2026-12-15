import os
import gc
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
STEP2_ROOT = ROOT / "RouteK_B_Step2_Controls"
DATA_ROOT = STEP2_ROOT / "data"
CFG_ROOT = STEP2_ROOT / "configs"
RUNS_ROOT = STEP2_ROOT / "runs"
OUT_DIR = STEP2_ROOT / "metrics"
for d in [DATA_ROOT, CFG_ROOT, RUNS_ROOT, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

PCB_FOLD1_ROOT = ROOT / "RouteK_V2" / "data" / "pcb_ind_batch_disjoint"
ABL_DATA_ROOT = ROOT / "RouteK_B_Ablation" / "data"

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
SH_OP_PCB_IDS = {6, 7}  # Drop MB (0) and SC (3) completely for Arm1d sanity control

CANDIDATE_CONF_THR = 0.50
ST_EPOCHS = 10
ST_LR0 = 0.002
ST_BATCH = 6
PRED_BATCH = 4
IMGSZ = 640
REPLAY_SEED = 20261128
FEWSHOT_KS = [16, 32, 100, 500]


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


def completed_epochs(run_dir: Path) -> int:
    res = run_dir / "results.csv"
    if not res.exists():
        return 0
    lines = [l for l in res.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    return max(0, len(lines) - 1)


def get_deterministic_source_replay_stems():
    """Exact same 1500 PCB-IND source replay stems (1000 Core4-pos + 500 non-Core4) used in Arm1/Arm2."""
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


def write_yaml(ds_root: Path, yaml_path: Path):
    val_img = PCB_FOLD1_ROOT / "images" / "val"
    names_block = "\n".join([f"  {i}: {n}" for i, n in enumerate(PCB_CLASSES)])
    yaml_path.write_text(
        f"path: {ds_root}\ntrain: images/train\nval: {val_img}\nnc: 8\nnames:\n{names_block}\n",
        encoding="utf-8",
    )


def copy_source_replay(tr_img: Path, tr_lbl: Path, replay_stems: set) -> int:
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
    return n_src


# ---------------- CONTROL 1: Arm1d Drop-MB/SC (3 seeds) ----------------
def stage_prep_drop_mb_sc(seed: int):
    ds_root = DATA_ROOT / f"st_Arm1d_drop_MB_SC_s{seed}"
    yaml_path = CFG_ROOT / f"st_Arm1d_drop_MB_SC_s{seed}.yaml"
    if yaml_path.exists() and (ds_root / "images" / "train").exists():
        print(f"[PREP_DROP] Dataset already exists for s{seed}. Skipping.")
        return

    src_weight = FULL_MODELS[seed]
    tgt_img_dir = ABL_DATA_ROOT / "dspcb_target_adapt_unlabeled" / "images"
    tgt_imgs = sorted([p for p in tgt_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    tgt_stems = [p.stem for p in tgt_imgs]
    tgt_img_map = {p.stem: p for p in tgt_imgs}

    preds = predict_dir(src_weight, tgt_img_dir, tgt_stems, imgsz=IMGSZ, conf=CANDIDATE_CONF_THR, batch=PRED_BATCH, tag=f"DropMBSC_s{seed}")

    if ds_root.exists():
        shutil.rmtree(ds_root)
    tr_img = ds_root / "images" / "train"
    tr_lbl = ds_root / "labels" / "train"
    tr_img.mkdir(parents=True, exist_ok=True)
    tr_lbl.mkdir(parents=True, exist_ok=True)

    replay_stems = get_deterministic_source_replay_stems()
    n_src = copy_source_replay(tr_img, tr_lbl, replay_stems)

    n_tgt_imgs, n_tgt_boxes = 0, 0
    for st, pr in zip(tgt_stems, preds):
        if len(pr) == 0:
            continue
        pr_keep = pr[np.isin(pr[:, 0], list(SH_OP_PCB_IDS))]
        if len(pr_keep) == 0:
            continue
        img_p = tgt_img_map[st]
        im = cv2.imread(str(img_p))
        H, W = im.shape[:2]
        safe_copy_or_link(img_p, tr_img / f"tgt_{img_p.name}")
        lines = []
        for row in pr_keep:
            pcls = int(row[0])
            x1, y1, x2, y2 = float(row[2]), float(row[3]), float(row[4]), float(row[5])
            cx = np.clip(((x1 + x2) / 2.0) / W, 0.0, 1.0)
            cy = np.clip(((y1 + y2) / 2.0) / H, 0.0, 1.0)
            bw = np.clip((x2 - x1) / W, 1e-4, 1.0)
            bh = np.clip((y2 - y1) / H, 1e-4, 1.0)
            lines.append(f"{pcls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            n_tgt_boxes += 1
        (tr_lbl / f"tgt_{st}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        n_tgt_imgs += 1

    write_yaml(ds_root, yaml_path)
    print(f"[PREP_DROP] s{seed}: src_replay={n_src}, tgt_imgs(SH/OP only)={n_tgt_imgs}, tgt_boxes={n_tgt_boxes}", flush=True)


def stage_train_yolo(run_name: str, seed: int, yaml_path: Path):
    run_dir = RUNS_ROOT / run_name
    best_pt = run_dir / "weights" / "best.pt"
    if best_pt.exists() and completed_epochs(run_dir) >= ST_EPOCHS:
        print(f"[TRAIN] {run_name} already completed ({completed_epochs(run_dir)}/{ST_EPOCHS} epochs). Skipping.")
        return

    src_weight = FULL_MODELS[seed]
    print(f"\n[TRAIN] Starting {run_name} (epochs={ST_EPOCHS}, batch={ST_BATCH}, lr0={ST_LR0}, amp=False, workers=0, mosaic=0.0)", flush=True)
    t0 = time.time()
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
    print(f"[TRAIN] {run_name} finished in {fmt_dur(time.time() - t0)} -> {best_pt}", flush=True)


# ---------------- CONTROL 2: Few-Shot Target Supervised Reference (s42) ----------------
def stage_prep_fewshot(k_sup: int, seed: int = 42):
    ds_root = DATA_ROOT / f"fewshot_k{k_sup}_s{seed}"
    yaml_path = CFG_ROOT / f"fewshot_k{k_sup}_s{seed}.yaml"
    if yaml_path.exists() and (ds_root / "images" / "train").exists():
        print(f"[PREP_FS] Few-shot K={k_sup} s{seed} already exists. Skipping.")
        return

    dev_img_dir = ABL_DATA_ROOT / "dspcb_dev_diag" / "images"
    dev_lbl_dir = ABL_DATA_ROOT / "dspcb_dev_diag" / "labels"
    dev_imgs = sorted([p for p in dev_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    rng = random.Random(seed + 1000)
    rng.shuffle(dev_imgs)
    chosen = dev_imgs[:k_sup]

    if ds_root.exists():
        shutil.rmtree(ds_root)
    tr_img = ds_root / "images" / "train"
    tr_lbl = ds_root / "labels" / "train"
    tr_img.mkdir(parents=True, exist_ok=True)
    tr_lbl.mkdir(parents=True, exist_ok=True)

    replay_stems = get_deterministic_source_replay_stems()
    n_src = copy_source_replay(tr_img, tr_lbl, replay_stems)

    # Oversample target few-shot images up to ~500 presentations so small K is not drowned by 1500 replay imgs
    repeat = max(1, round(500 / k_sup))
    n_c4_boxes_unique = 0
    for img_p in chosen:
        raw_lbls = read_yolo_labels(dev_lbl_dir / f"{img_p.stem}.txt")
        c4_lines = []
        for c, cx, cy, w, h in raw_lbls:
            if c in CORE4_DS_TO_PCB:
                c4_lines.append(f"{CORE4_DS_TO_PCB[c]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        n_c4_boxes_unique += len(c4_lines)
        txt_out = ("\n".join(c4_lines) + "\n") if c4_lines else ""
        for r_idx in range(repeat):
            safe_copy_or_link(img_p, tr_img / f"fs{r_idx}_{img_p.name}")
            (tr_lbl / f"fs{r_idx}_{img_p.stem}.txt").write_text(txt_out, encoding="utf-8")

    write_yaml(ds_root, yaml_path)
    print(f"[PREP_FS] K={k_sup} s{seed}: src_replay={n_src}, unique_tgt_imgs={len(chosen)}, unique_core4_boxes={n_c4_boxes_unique}, repeat={repeat} (total_tgt={len(chosen)*repeat})", flush=True)


# ---------------- SEALED EVALUATION (BIT-FOR-BIT SAME AS MAIN) ----------------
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
        "c50_n_pred": c50["n_pred"],
        "c50_TP_prec_pct": round(100.0 * c50["TP"] / max(c50["n_pred"], 1), 2),
        "c50_HB_to_MB_rate_pct": round(100.0 * c50["HB_to_MB"] / max(c50["n_mb"], 1), 2),
        "c50_SP_BMFO_to_SC_rate_pct": round(100.0 * c50["SP_BMFO_to_SC"] / max(c50["n_sc"], 1), 2),
        "c50_target_contam_rate_pct": round(100.0 * t_contam / max(c50["n_pred"], 1), 2),
    }


def stage_eval_all():
    img_dir, stems, gts_c4, gts_unm = load_dspcb_eval_set(ABL_DATA_ROOT / "dspcb_target_confirm_SEALED")

    # 1) Eval Drop-MB/SC (3 seeds)
    drop_rows = []
    for s in [42, 1024, 2026]:
        w = RUNS_ROOT / f"Arm1d_drop_MB_SC_s{s}" / "weights" / "best.pt"
        if not w.exists():
            print(f"[WARN] Missing {w}, skipping s{s}")
            continue
        preds = predict_dir(w, img_dir, stems, imgsz=IMGSZ, conf=0.001, batch=PRED_BATCH, tag=f"Eval_DropMBSC_s{s}")
        res = evaluate_core4_dspcb(gts_c4, gts_unm, preds)
        drop_rows.append({"arm": "Arm1d_drop_MB_SC", "seed": s, **res})
        print(f"  [DROP s{s}] P1={res['P1_mAP50']} P2={res['P2_mAP50']} MB={res['AP50_mouse_bite']} SC={res['AP50_spurious_copper']} contam={res['c50_target_contam_rate_pct']}%", flush=True)
    if drop_rows:
        df_d = pd.DataFrame(drop_rows)
        df_d.to_csv(OUT_DIR / "step2_drop_mb_sc_per_seed.csv", index=False)
        num_c = ["P1_mAP50", "P2_mAP50", "AP50_mouse_bite", "AP50_spurious_copper", "AP50_short", "AP50_open", "c50_HB_to_MB_rate_pct", "c50_SP_BMFO_to_SC_rate_pct", "c50_target_contam_rate_pct"]
        sum_row = {"arm": "Arm1d_drop_MB_SC", "n_seeds": len(df_d)}
        for c in num_c:
            sum_row[f"{c}_mean"] = round(float(df_d[c].mean()), 4)
            sum_row[f"{c}_sd"] = round(float(df_d[c].std(ddof=1)) if len(df_d) > 1 else 0.0, 4)
        pd.DataFrame([sum_row]).to_csv(OUT_DIR / "step2_drop_mb_sc_summary.csv", index=False)

    # 2) Eval Few-Shot Reference (s42)
    fs_rows = []
    for k in FEWSHOT_KS:
        w = RUNS_ROOT / f"fewshot_k{k}_s42" / "weights" / "best.pt"
        if not w.exists():
            print(f"[WARN] Missing {w}, skipping K={k}")
            continue
        preds = predict_dir(w, img_dir, stems, imgsz=IMGSZ, conf=0.001, batch=PRED_BATCH, tag=f"Eval_FewShot_K{k}")
        res = evaluate_core4_dspcb(gts_c4, gts_unm, preds)
        fs_rows.append({"arm": f"FewShot_K{k}", "k_labeled_imgs": k, "seed": 42, **res})
        print(f"  [FEWSHOT K={k}] P1={res['P1_mAP50']} P2={res['P2_mAP50']} MB={res['AP50_mouse_bite']} SC={res['AP50_spurious_copper']} contam={res['c50_target_contam_rate_pct']}%", flush=True)
    if fs_rows:
        pd.DataFrame(fs_rows).to_csv(OUT_DIR / "step2_fewshot_ref_s42.csv", index=False)

    print(f"\n[EVAL DONE] Saved Step 2 metrics to {OUT_DIR}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["prep_drop", "train_drop", "prep_fs", "train_fs", "eval"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k_sup", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    print(f"[STAGE START {now_ts()}] stage={args.stage} seed={args.seed} k_sup={args.k_sup}", flush=True)
    if args.stage == "prep_drop":
        stage_prep_drop_mb_sc(args.seed)
    elif args.stage == "train_drop":
        stage_train_yolo(f"Arm1d_drop_MB_SC_s{args.seed}", args.seed, CFG_ROOT / f"st_Arm1d_drop_MB_SC_s{args.seed}.yaml")
    elif args.stage == "prep_fs":
        stage_prep_fewshot(args.k_sup, seed=args.seed)
    elif args.stage == "train_fs":
        stage_train_yolo(f"fewshot_k{args.k_sup}_s{args.seed}", args.seed, CFG_ROOT / f"fewshot_k{args.k_sup}_s{args.seed}.yaml")
    elif args.stage == "eval":
        stage_eval_all()
    print(f"[STAGE END   {now_ts()}] stage={args.stage} total_elapsed={fmt_dur(time.time() - t0)}", flush=True)


if __name__ == "__main__":
    main()
