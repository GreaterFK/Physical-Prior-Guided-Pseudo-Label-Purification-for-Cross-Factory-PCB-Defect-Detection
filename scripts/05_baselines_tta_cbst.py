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
BASE_ROOT = ROOT / "RouteK_B_Baselines"
DATA_ROOT = BASE_ROOT / "data"
CFG_ROOT = BASE_ROOT / "configs"
RUNS_ROOT = BASE_ROOT / "runs"
OUT_DIR = BASE_ROOT / "metrics" / "narrow1_baselines"
for d in [DATA_ROOT, CFG_ROOT, RUNS_ROOT, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

ABL_ROOT = ROOT / "RouteK_B_Ablation"
ABL_DATA_ROOT = ABL_ROOT / "data"
PREV_METRIC_DIR = ABL_ROOT / "metrics" / "narrow1_capped_confirm"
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

SEEDS = [42, 1024, 2026]
BASELINE_ARMS = ["Arm1b_TTA_consistency_ST", "Arm1c_CBST_balanced_ST"]
CANDIDATE_CONF_THR = 0.50
TTA_MATCH_IOU = 0.50

# Exact same ST hyperparams as Arm1 / Arm2 (GTX 1650 4GB + Windows safe)
ST_EPOCHS = 10
ST_LR0 = 0.002
ST_BATCH = 6
PRED_BATCH = 4
IMGSZ = 640
REPLAY_SEED = 20261128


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
    """Exact same 1500 PCB-IND source replay stems used in Arm1 / Arm2."""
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


def get_arm2_k_budget(seed: int) -> int:
    """Read exact K budget kept by Arm2_physics_gate on target_adapt_unlabeled for strict Matched-K."""
    aud = pd.read_csv(PREV_METRIC_DIR / "narrow1_pseudo_label_audit_target_adapt.csv")
    row = aud[(aud["seed"] == seed) & (aud["pseudo_set"] == "2_physics_gate")]
    if len(row) != 1:
        raise ValueError(f"Could not find unique 2_physics_gate K budget for seed={seed}")
    return int(row.iloc[0]["n_pseudo_kept"])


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


def ensure_hflip_target_dir(src_img_dir: Path) -> Path:
    """Create horizontally flipped copy of target_adapt_unlabeled once for clean streaming TTA."""
    flip_dir = DATA_ROOT / "dspcb_target_adapt_hflip" / "images"
    src_imgs = sorted([p for p in src_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if flip_dir.exists() and len(list(flip_dir.glob("*"))) >= len(src_imgs):
        return flip_dir
    flip_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    t_last = t0
    tot = len(src_imgs)
    print(f"[HFLIP] Creating horizontally flipped target images ({tot} imgs) -> {flip_dir}", flush=True)
    for idx, p in enumerate(src_imgs):
        dst = flip_dir / p.name
        if not dst.exists():
            im = cv2.imread(str(p))
            cv2.imwrite(str(dst), cv2.flip(im, 1))
        done = idx + 1
        now = time.time()
        if done % 1000 == 0 or (now - t_last) >= 60.0 or done == tot:
            el = now - t0
            eta = el * (tot - done) / max(done, 1)
            print(f"  [TIME {now_ts()}] HFlip {done}/{tot} ({100.0 * done / tot:.1f}%) | elapsed={fmt_dur(el)} | ETA={fmt_dur(eta)}", flush=True)
            t_last = now
    return flip_dir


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
    print(f"[PREP] {arm_name}_s{seed}: src_replay={n_src}, tgt_imgs={n_tgt_imgs}, tgt_boxes={n_tgt_boxes}", flush=True)


def audit_pseudo_list(seed: int, set_name: str, clist: list, target_img_map: dict, total_target_imgs: int, base_tp_n: int):
    by_stem = {}
    for item in clist:
        st, pcb_cls, x1, y1, x2, y2 = item["stem"], item["cls"], item["x1"], item["y1"], item["x2"], item["y2"]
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
    t_contam = sp_bmfo_sc + hb_mb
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
        "target_contam_n": t_contam,
        "target_contam_rate_pct": round(100.0 * t_contam / max(n_kept, 1), 2),
        "effective_TP_recall_vs_base_pct": round(100.0 * tp_n / max(base_tp_n, 1), 2),
    }


def stage_prep():
    audit_csv = OUT_DIR / "narrow1_baselines_pseudo_audit.csv"
    if audit_csv.exists() and all((CFG_ROOT / f"st_{arm}_s{s}.yaml").exists() for s in SEEDS for arm in BASELINE_ARMS):
        print("[PREP] All baseline ST datasets & audit already exist. Skipping.", flush=True)
        return

    tgt_img_dir = ABL_DATA_ROOT / "dspcb_target_adapt_unlabeled" / "images"
    tgt_imgs = sorted([p for p in tgt_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    tgt_stems = [p.stem for p in tgt_imgs]
    tgt_img_map = {p.stem: p for p in tgt_imgs}
    flip_img_dir = ensure_hflip_target_dir(tgt_img_dir)
    replay_stems = get_deterministic_source_replay_stems()

    # Pre-read image widths for exact horizontal flip un-mapping
    widths = {}
    for p in tgt_imgs:
        im = cv2.imread(str(p))
        widths[p.stem] = float(im.shape[1])

    audit_rows = []
    for seed in SEEDS:
        wpath = FULL_MODELS[seed]
        k_budget = get_arm2_k_budget(seed)
        print(f"\n[PREP] Seed={seed} (Matched-K budget={k_budget}) using {wpath.name}", flush=True)

        preds_orig = predict_dir(wpath, tgt_img_dir, tgt_stems, imgsz=IMGSZ, conf=CANDIDATE_CONF_THR, batch=PRED_BATCH, tag=f"s{seed}_Orig")
        # Lower flip conf (0.25) so marginally softer flipped matches still register stability properly
        preds_flip = predict_dir(wpath, flip_img_dir, tgt_stems, imgsz=IMGSZ, conf=0.25, batch=PRED_BATCH, tag=f"s{seed}_HFlip")

        all_cands = []
        n_tta_consistent = 0
        for st, po, pf in zip(tgt_stems, preds_orig, preds_flip):
            if len(po) == 0:
                continue
            po_c4 = po[np.isin(po[:, 0], CORE4_PCB_IDS)]
            if len(po_c4) == 0:
                continue
            W = widths[st]
            pf_c4 = pf[np.isin(pf[:, 0], CORE4_PCB_IDS)].copy() if len(pf) > 0 else np.zeros((0, 6), dtype=np.float32)
            if len(pf_c4) > 0:
                # Un-flip x1, x2 back to original image coordinates
                ox1 = np.clip(W - pf_c4[:, 4], 0.0, W)
                ox2 = np.clip(W - pf_c4[:, 2], 0.0, W)
                pf_c4[:, 2] = ox1
                pf_c4[:, 4] = ox2

            for row in po_c4:
                pcls = int(row[0])
                cf = float(row[1])
                box = row[2:6]
                matched_flip_conf = 0.0
                if len(pf_c4) > 0:
                    same_c = pf_c4[pf_c4[:, 0] == pcls]
                    if len(same_c) > 0:
                        ious = box_iou_matrix(box.reshape(1, 4), same_c[:, 2:6])[0]
                        best_i = int(np.argmax(ious))
                        if float(ious[best_i]) >= TTA_MATCH_IOU:
                            matched_flip_conf = float(same_c[best_i, 1])
                is_cons = matched_flip_conf > 0.0
                if is_cons:
                    n_tta_consistent += 1
                tta_score = 0.5 * (cf + matched_flip_conf) if is_cons else 0.0
                all_cands.append({
                    "stem": st, "cls": pcls, "conf": cf,
                    "x1": float(box[0]), "y1": float(box[1]), "x2": float(box[2]), "y2": float(box[3]),
                    "tta_cons": int(is_cons), "tta_score": tta_score,
                })

        # Baseline 1b: TTA Prediction-Stability Filtering (OTF-inspired, strict Matched-K)
        tta_sorted = sorted(all_cands, key=lambda d: (-d["tta_cons"], -d["tta_score"], -d["conf"]))
        arm1b_list = tta_sorted[:k_budget]

        # Baseline 1c: Class-Balanced Self-Training (CBST, per-class normalized confidence percentile, strict Matched-K)
        by_cls = {c: [] for c in CORE4_PCB_IDS}
        for d in all_cands:
            by_cls[d["cls"]].append(d)
        cbst_pool = []
        for c in CORE4_PCB_IDS:
            arr = sorted(by_cls[c], key=lambda d: -d["conf"])
            nc = max(len(arr), 1)
            for rank_idx, d in enumerate(arr):
                d_copy = dict(d)
                d_copy["cbst_pct"] = (rank_idx + 0.5) / float(nc)
                cbst_pool.append(d_copy)
        arm1c_list = sorted(cbst_pool, key=lambda d: (d["cbst_pct"], -d["conf"]))[:k_budget]

        # Post-hoc audit
        prev_aud = pd.read_csv(PREV_METRIC_DIR / "narrow1_pseudo_label_audit_target_adapt.csv")
        base_tp_n = int(prev_aud[(prev_aud["seed"] == seed) & (prev_aud["pseudo_set"] == "0_base_c050")].iloc[0]["pseudo_TP_n"])
        r1b = audit_pseudo_list(seed, "1b_TTA_consistency", arm1b_list, tgt_img_map, len(tgt_imgs), base_tp_n)
        r1b["n_tta_consistent_total"] = n_tta_consistent
        r1c = audit_pseudo_list(seed, "1c_CBST_balanced", arm1c_list, tgt_img_map, len(tgt_imgs), base_tp_n)
        r1c["n_tta_consistent_total"] = -1
        audit_rows.extend([r1b, r1c])
        print(f"[AUDIT] s{seed} TTA_cons(tot={n_tta_consistent}/{len(all_cands)}): contam={r1b['target_contam_rate_pct']}% TP_prec={r1b['pseudo_TP_prec_pct']}% | "
              f"CBST: contam={r1c['target_contam_rate_pct']}% TP_prec={r1c['pseudo_TP_prec_pct']}%", flush=True)

        def group_by_stem(clist):
            g = {}
            for d in clist:
                g.setdefault(d["stem"], []).append((d["cls"], d["x1"], d["y1"], d["x2"], d["y2"]))
            return g

        build_st_dataset("Arm1b_TTA_consistency_ST", seed, group_by_stem(arm1b_list), tgt_img_map, replay_stems)
        build_st_dataset("Arm1c_CBST_balanced_ST", seed, group_by_stem(arm1c_list), tgt_img_map, replay_stems)

    pd.DataFrame(audit_rows).to_csv(audit_csv, index=False)
    print(f"\n[PREP] Saved baseline pseudo-label audit to {audit_csv}", flush=True)


def stage_train(seed: int, arm: str):
    run_name = f"narrow1_{arm}_s{seed}"
    run_dir = RUNS_ROOT / run_name
    best_pt = run_dir / "weights" / "best.pt"
    if best_pt.exists() and completed_epochs(run_dir) >= ST_EPOCHS:
        print(f"[TRAIN] {run_name} already completed ({completed_epochs(run_dir)} epochs). Skipping.", flush=True)
        return

    src_weight = FULL_MODELS[seed]
    yaml_path = CFG_ROOT / f"st_{arm}_s{seed}.yaml"
    if not src_weight.exists() or not yaml_path.exists():
        raise FileNotFoundError(f"Missing weight or yaml: {src_weight}, {yaml_path}")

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
        "FP_unm_tot_c025": fp_c25["FP_unm"],
        "FP_pure_bkg_c025": fp_c25["FP_pure_bkg"],
        "c50_n_pred": c50["n_pred"],
        "c50_TP_prec_pct": round(100.0 * c50["TP"] / max(c50["n_pred"], 1), 2),
        "c50_SP_BMFO_to_SC_rate_pct": round(100.0 * c50["SP_BMFO_to_SC"] / max(c50["n_sc"], 1), 2),
        "c50_HB_to_MB_rate_pct": round(100.0 * c50["HB_to_MB"] / max(c50["n_mb"], 1), 2),
        "c50_target_contam_rate_pct": round(100.0 * t_contam / max(c50["n_pred"], 1), 2),
        "c50_target_contam_n": t_contam,
    }


def stage_eval():
    splits = [
        ("dev_diag", ABL_DATA_ROOT / "dspcb_dev_diag"),
        ("target_confirm_SEALED", ABL_DATA_ROOT / "dspcb_target_confirm_SEALED"),
    ]
    new_rows = []
    for split_name, split_dir in splits:
        img_dir, stems, gts_c4, gts_unm = load_dspcb_eval_set(split_dir)
        for arm in BASELINE_ARMS:
            for seed in SEEDS:
                wpath = RUNS_ROOT / f"narrow1_{arm}_s{seed}" / "weights" / "best.pt"
                if not wpath.exists():
                    raise FileNotFoundError(f"Missing baseline weight: {wpath}")
                print(f"[EVAL] {split_name} | {arm} | s{seed} ...", flush=True)
                preds = predict_dir(wpath, img_dir, stems, imgsz=IMGSZ, conf=0.001, batch=PRED_BATCH, tag=f"{split_name}_{arm}_s{seed}")
                res = evaluate_core4_dspcb(gts_c4, gts_unm, preds)
                new_rows.append({"split": split_name, "arm": arm, "seed": seed, **res})
                print(f"  P1={res['P1_mAP50']} P2={res['P2_mAP50']} MB={res['AP50_mouse_bite']} SC={res['AP50_spurious_copper']} "
                      f"contam@0.50={res['c50_target_contam_rate_pct']}%", flush=True)

    df_prev = pd.read_csv(PREV_METRIC_DIR / "narrow1_downstream_results_per_seed.csv")
    df_new = pd.DataFrame(new_rows)
    common_cols = [c for c in df_prev.columns if c in df_new.columns]
    df_all = pd.concat([df_prev[common_cols], df_new[common_cols]], ignore_index=True)
    df_all.to_csv(OUT_DIR / "narrow1_baselines_5method_per_seed.csv", index=False)

    df_seal = df_all[df_all["split"] == "target_confirm_SEALED"]
    num_cols = [
        "P1_mAP50", "P2_mAP50", "AP50_mouse_bite", "AP50_spurious_copper",
        "AP50_short", "AP50_open", "Rec_c025", "c50_SP_BMFO_to_SC_rate_pct",
        "c50_HB_to_MB_rate_pct", "c50_target_contam_rate_pct",
    ]
    arm_order = [
        "Arm0_source_only",
        "Arm1_matched_conf_ST",
        "Arm1b_TTA_consistency_ST",
        "Arm1c_CBST_balanced_ST",
        "Arm2_physics_gate_ST",
    ]
    df_sum = df_seal.groupby("arm", as_index=False)[num_cols].mean()
    df_sum["arm"] = pd.Categorical(df_sum["arm"], categories=arm_order, ordered=True)
    df_sum = df_sum.sort_values("arm").round(4)
    df_sum.to_csv(OUT_DIR / "narrow1_baselines_5method_summary.csv", index=False)
    print(f"\n[EVAL] Saved 5-method horizontal baseline comparison to {OUT_DIR}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["prep", "train", "eval"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arm", type=str, default="Arm1b_TTA_consistency_ST")
    args = parser.parse_args()

    t0 = time.time()
    print(f"[STAGE START {now_ts()}] stage={args.stage} seed={args.seed} arm={args.arm}", flush=True)
    if args.stage == "prep":
        stage_prep()
    elif args.stage == "train":
        stage_train(args.seed, args.arm)
    elif args.stage == "eval":
        stage_eval()
    print(f"[STAGE END   {now_ts()}] stage={args.stage} total_elapsed={fmt_dur(time.time() - t0)}", flush=True)


if __name__ == "__main__":
    main()
