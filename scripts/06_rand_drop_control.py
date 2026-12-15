r"""
Arm1e: Class- & Image-Matched Random-Rejection Control (GTX 1650 4GB + Windows Safe)
Isolates physical-prior selectivity from class-quota, target-image-count, and training-step effects:
  --stage prep  : Build 3-seed (42, 1024, 2026) Arm1e datasets matching Arm2's exact per-class
                  pseudo-box counts (N_MB, N_SC, N_SH, N_OP), exact target image count N_tgt_imgs,
                  and exact 1,500 source-replay images via random rejection of MB/SC candidates.
  --stage train : Fine-tune 10 epochs from FULL_MODELS[seed] (workers=0, amp=False, mosaic=0.0,
                  batch=4 for s42, batch=6 for s1024/2026 — exact Arm2 recipe).
  --stage eval  : Evaluate under official Ultralytics 8.4.202 compute_ap + Plan-A (conf=0.001,
                  NMS IoU=0.60, Unified P2 IoU>=0.10, IoA>=0.50), compute paired Bootstrap & t-tests.
  --stage all   : Run all 3 stages sequentially.
"""
import os
import gc
import time
import shutil
import argparse
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(os.environ.get("PPGST_ROOT", "."))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "RouteK_B_PlanA_Audit" / "_yolo_cfg"))

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel
from ultralytics import YOLO

CTRL_ROOT = ROOT / "RouteK_B_Step2_Controls"
DATA_ROOT = CTRL_ROOT / "data"
CFG_ROOT = CTRL_ROOT / "configs"
RUNS_ROOT = CTRL_ROOT / "runs"

ABL_ROOT = ROOT / "RouteK_B_Ablation"
ABL_DATA = ABL_ROOT / "data"
ADAPT_IMG_DIR = ABL_DATA / "dspcb_target_adapt_unlabeled" / "images"
SEALED_IMG_DIR = ABL_DATA / "dspcb_target_confirm_SEALED" / "images"
SEALED_LBL_DIR = ABL_DATA / "dspcb_target_confirm_SEALED" / "labels"
DSPCB_ORIG_LBL_TRAIN = ROOT / "DataSets-ABK" / "DsPCBSD+" / "Data_YOLO" / "labels" / "train"
PCB_FOLD1_ROOT = ROOT / "RouteK_V2" / "data" / "pcb_ind_batch_disjoint"

OUT_DIR = ROOT / "RouteK_B_PlanA_Audit" / "metrics_v2_official_ap"
NPZ_DIR = ROOT / "RouteK_B_PlanA_Audit" / "per_img_npz"
for d in [DATA_ROOT, CFG_ROOT, RUNS_ROOT, OUT_DIR, NPZ_DIR]:
    d.mkdir(parents=True, exist_ok=True)

FULL_MODELS = {
    42: ROOT / "RouteK_V2" / "runs" / "bd_b100_full_s42" / "weights" / "best.pt",
    1024: ROOT / "RouteK_V2" / "runs" / "bd_b100_full_s1024" / "weights" / "best.pt",
    2026: ROOT / "RouteK_V2" / "runs" / "bd_b100_full_s2026" / "weights" / "best.pt",
}

PCB_CLASSES = [
    "mouse_bite", "missing_copper", "scratch", "spurious_copper",
    "copper_burr", "stain", "short", "open",
]
CORE4_DS_TO_PCB = {0: 6, 2: 3, 3: 7, 4: 0}
CORE4_PCB_IDS = sorted(CORE4_DS_TO_PCB.values())  # [0:MB, 3:SC, 6:SH, 7:OP]

SEEDS = [42, 1024, 2026]
CANDIDATE_CONF_THR = 0.50
ST_EPOCHS = 10
ST_LR0 = 0.002
IMGSZ = 640
PRED_BATCH = 4
CONF_EVAL = 0.001
NMS_IOU = 0.60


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


def box_iou_and_ioa_matrix(pred_xyxy: np.ndarray, gt_xyxy: np.ndarray):
    if len(pred_xyxy) == 0 or len(gt_xyxy) == 0:
        z = np.zeros((len(pred_xyxy), len(gt_xyxy)), dtype=np.float32)
        return z, z
    x1 = np.maximum(pred_xyxy[:, None, 0], gt_xyxy[None, :, 0])
    y1 = np.maximum(pred_xyxy[:, None, 1], gt_xyxy[None, :, 1])
    x2 = np.minimum(pred_xyxy[:, None, 2], gt_xyxy[None, :, 2])
    y2 = np.minimum(pred_xyxy[:, None, 3], gt_xyxy[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_p = np.maximum(0.0, pred_xyxy[:, 2] - pred_xyxy[:, 0]) * np.maximum(0.0, pred_xyxy[:, 3] - pred_xyxy[:, 1])
    area_g = np.maximum(0.0, gt_xyxy[:, 2] - gt_xyxy[:, 0]) * np.maximum(0.0, gt_xyxy[:, 3] - gt_xyxy[:, 1])
    iou = inter / np.maximum(area_p[:, None] + area_g[None, :] - inter, 1e-9)
    ioa = inter / np.maximum(area_p[:, None], 1e-9)
    return iou.astype(np.float32), ioa.astype(np.float32)


def compute_ap_101_official(recalls, precisions):
    mrec = np.concatenate(([0.0], recalls, [recalls[-1] if len(recalls) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def predict_dir_streaming(weight_path: Path, img_dir: Path, expected_stems: list, conf: float, iou: float, tag: str):
    """Single directory-string streaming inference (Windows/GTX-1650 safe)."""
    model = YOLO(str(weight_path))
    by_stem = {}
    t0 = time.time()
    t_last = t0
    total_n = max(len(expected_stems), 1)
    for idx, r in enumerate(model.predict(
        source=str(img_dir),
        imgsz=IMGSZ,
        conf=conf,
        iou=iou,
        max_det=300,
        batch=PRED_BATCH,
        device=0 if torch.cuda.is_available() else "cpu",
        half=False,
        workers=0,
        stream=True,
        verbose=False,
    )):
        st = Path(r.path).stem
        if r.boxes is not None and len(r.boxes) > 0:
            cls_ = r.boxes.cls.detach().cpu().numpy().astype(np.float32)
            cf_ = r.boxes.conf.detach().cpu().numpy().astype(np.float32)
            xyxy = r.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            by_stem[st] = np.column_stack([cls_, cf_, xyxy]).astype(np.float32)
        else:
            by_stem[st] = np.zeros((0, 6), dtype=np.float32)
        done = idx + 1
        now = time.time()
        if done % 1000 == 0 or (now - t_last) >= 60.0 or done == total_n:
            el = now - t0
            eta = el * (total_n - done) / max(done, 1)
            print(f"  [{now_ts()}] {tag}: {done}/{total_n} ({100.0*done/total_n:.1f}%) | elapsed={fmt_dur(el)}, ETA={fmt_dur(eta)}", flush=True)
            t_last = now
        if done % 1000 == 0:
            gc.collect()
    dt = max(time.time() - t0, 1e-6)
    fps = round(len(expected_stems) / dt, 1)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return [by_stem.get(st, np.zeros((0, 6), dtype=np.float32)) for st in expected_stems], fps


def get_arm2_quotas(seed: int):
    arm2_lbl_dir = ABL_DATA / f"narrow1_Arm2_physics_gate_ST_s{seed}" / "labels" / "train"
    cls_counts = Counter()
    n_tgt_imgs = 0
    for lp in sorted(arm2_lbl_dir.glob("tgt_*.txt")):
        items = read_yolo_labels(lp)
        if items:
            n_tgt_imgs += 1
            for item in items:
                cls_counts[item[0]] += 1
    n_src_imgs = len(list(arm2_lbl_dir.glob("src_*.txt")))
    return {
        "n_src_imgs": n_src_imgs,
        "n_tgt_imgs": n_tgt_imgs,
        "quotas": {c: cls_counts[c] for c in CORE4_PCB_IDS},
    }


def select_class_and_img_matched_random_mask(cands: list, quotas: dict, target_n_imgs: int, seed: int):
    """
    Matches Arm2's exact per-class box counts (N_MB, N_SC, N_SH, N_OP) AND exact target image count
    using randomized selection without physical cues (SH/OP pass through 100% as in Arm2).
    """
    n_cand = len(cands)
    cands_cls = np.array([c["cls"] for c in cands], dtype=np.int64)
    cands_img = np.array([c["img_idx"] for c in cands], dtype=np.int64)

    mb_idx = np.where(cands_cls == 0)[0]
    sc_idx = np.where(cands_cls == 3)[0]
    shop_idx = np.where(np.isin(cands_cls, [6, 7]))[0]

    n_mb = quotas[0]
    n_sc = quotas[3]
    assert len(shop_idx) == quotas[6] + quotas[7], f"SH/OP count mismatch: {len(shop_idx)} vs {quotas[6] + quotas[7]}"

    rng = np.random.default_rng(20261211 + seed)
    best_mask = None
    best_diff = 10**9

    # Phase 1: Pure random draws searching for exact image-count hit
    for _ in range(3000):
        sel_mb = rng.choice(mb_idx, size=n_mb, replace=False)
        sel_sc = rng.choice(sc_idx, size=n_sc, replace=False)
        mask = np.zeros(n_cand, dtype=bool)
        mask[shop_idx] = True
        mask[sel_mb] = True
        mask[sel_sc] = True
        cur_imgs = int(np.unique(cands_img[mask]).size)
        diff = abs(cur_imgs - target_n_imgs)
        if diff < best_diff:
            best_diff = diff
            best_mask = mask
            if diff == 0:
                print(f"  [Match s{seed}] Pure random draw hit exact target_n_imgs={target_n_imgs}!", flush=True)
                return best_mask

    # Phase 2: Random same-class solo-vs-shared swaps until cur_imgs == target_n_imgs
    mask = best_mask.copy()
    for step in range(20000):
        img_box_cnt = Counter(cands_img[mask].tolist())
        cur_imgs = len(img_box_cnt)
        if cur_imgs == target_n_imgs:
            print(f"  [Match s{seed}] Converged to exact target_n_imgs={target_n_imgs} in {step} random swaps.", flush=True)
            return mask

        need_more = cur_imgs < target_n_imgs
        swapped = False
        for pcls in rng.permutation([0, 3]):
            kept_pool = [i for i in range(n_cand) if mask[i] and cands_cls[i] == pcls]
            drop_pool = [i for i in range(n_cand) if (not mask[i]) and cands_cls[i] == pcls]
            if need_more:
                # Drop a box from an image with >=2 kept boxes; add a box on an currently-empty image
                can_drop = [i for i in kept_pool if img_box_cnt[int(cands_img[i])] >= 2]
                can_add = [i for i in drop_pool if int(cands_img[i]) not in img_box_cnt]
            else:
                # Drop a solo kept box (img_cnt==1); add a box onto an already-present image
                can_drop = [i for i in kept_pool if img_box_cnt[int(cands_img[i])] == 1]
                can_add = [i for i in drop_pool if int(cands_img[i]) in img_box_cnt]
            if can_drop and can_add:
                i_drop = int(rng.choice(can_drop))
                i_add = int(rng.choice(can_add))
                mask[i_drop] = False
                mask[i_add] = True
                swapped = True
                break
        if not swapped:
            # Fallback random move on MB/SC to escape local deadlock
            pcls = int(rng.choice([0, 3]))
            kept_pool = [i for i in range(n_cand) if mask[i] and cands_cls[i] == pcls]
            drop_pool = [i for i in range(n_cand) if (not mask[i]) and cands_cls[i] == pcls]
            mask[int(rng.choice(kept_pool))] = False
            mask[int(rng.choice(drop_pool))] = True

    raise RuntimeError(f"Failed to match target_n_imgs={target_n_imgs} (got {len(set(cands_img[mask].tolist()))})")


def audit_pseudo_labels(seed: int, adapt_imgs: list, cands: list, keep_mask: np.ndarray):
    by_img = defaultdict(list)
    for idx, c in enumerate(cands):
        by_img[c["img_idx"]].append(idx)

    tp_n = tc_sc = tc_mb = n_sc = n_mb = 0
    imgs_cov = set()
    for img_idx, idxs in by_img.items():
        sel = [cands[i] for i in idxs if keep_mask[i]]
        if not sel:
            continue
        imgs_cov.add(img_idx)
        sel.sort(key=lambda x: -x["conf"])
        W, H = cands[idxs[0]]["W"], cands[idxs[0]]["H"]
        lbl_p = DSPCB_ORIG_LBL_TRAIN / f"{adapt_imgs[img_idx].stem}.txt"
        gm, gu = [], []
        for c, cx, cy, w, h in read_yolo_labels(lbl_p):
            x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
            if c in CORE4_DS_TO_PCB:
                gm.append([CORE4_DS_TO_PCB[c], x1, y1, x2, y2])
            else:
                gu.append([c, x1, y1, x2, y2])
        gm_a = np.asarray(gm, dtype=np.float32) if gm else np.zeros((0, 5), dtype=np.float32)
        gu_a = np.asarray(gu, dtype=np.float32) if gu else np.zeros((0, 5), dtype=np.float32)
        matched_g = np.zeros(len(gm_a), dtype=bool)
        b_arr = np.array([x["xyxy"] for x in sel], dtype=np.float32)
        im_, _ = box_iou_and_ioa_matrix(b_arr, gm_a[:, 1:5]) if len(gm_a) > 0 else (np.zeros((len(sel), 0)), None)
        iu_, _ = box_iou_and_ioa_matrix(b_arr, gu_a[:, 1:5]) if len(gu_a) > 0 else (np.zeros((len(sel), 0)), None)
        for i, item in enumerate(sel):
            pcls = item["cls"]
            if pcls == 3:
                n_sc += 1
            elif pcls == 0:
                n_mb += 1
            best_s, best_j = -1.0, -1
            if len(gm_a) > 0:
                sidx = np.where((gm_a[:, 0] == pcls) & (~matched_g))[0]
                if len(sidx) > 0:
                    bj = sidx[int(np.argmax(im_[i, sidx]))]
                    best_s, best_j = float(im_[i, bj]), int(bj)
            if best_s >= 0.50:
                matched_g[best_j] = True
                tp_n += 1
            else:
                max_u = float(iu_[i].max()) if iu_.shape[1] > 0 else 0.0
                u_id = int(gu_a[int(np.argmax(iu_[i])), 0]) if iu_.shape[1] > 0 else -1
                if pcls == 3 and max_u >= 0.50 and u_id in (1, 8):
                    tc_sc += 1
                elif pcls == 0 and 0.10 <= max_u < 0.50 and u_id == 5:
                    tc_mb += 1
    n_k = int(keep_mask.sum())
    return {
        "seed": seed,
        "pseudo_set": "1e_class_rand_drop",
        "n_pseudo_kept": n_k,
        "n_MB": sum(1 for c, k in zip(cands, keep_mask) if k and c["cls"] == 0),
        "n_SC": sum(1 for c, k in zip(cands, keep_mask) if k and c["cls"] == 3),
        "n_SH": sum(1 for c, k in zip(cands, keep_mask) if k and c["cls"] == 6),
        "n_OP": sum(1 for c, k in zip(cands, keep_mask) if k and c["cls"] == 7),
        "target_img_coverage_n": len(imgs_cov),
        "pseudo_TP_n": tp_n,
        "pseudo_TP_prec_pct": round(100.0 * tp_n / max(n_k, 1), 2),
        "SP_BMFO_to_SC_rate_pct": round(100.0 * tc_sc / max(n_sc, 1), 2),
        "HB_to_MB_rate_pct": round(100.0 * tc_mb / max(n_mb, 1), 2),
        "target_contam_n": tc_sc + tc_mb,
        "target_contam_rate_pct": round(100.0 * (tc_sc + tc_mb) / max(n_k, 1), 2),
    }


def stage_prep():
    print(f"\n[{now_ts()}] === STAGE 1: prep (Class- & Image-Matched Random Rejection datasets) ===", flush=True)
    t_stage = time.time()
    audit_csv = OUT_DIR / "v2_arm1e_randdrop_pseudo_audit.csv"
    existing_aud = pd.read_csv(audit_csv) if audit_csv.exists() else pd.DataFrame()
    done_seeds = set(existing_aud["seed"].tolist()) if len(existing_aud) > 0 else set()
    aud_rows = existing_aud.to_dict("records") if len(existing_aud) > 0 else []

    adapt_imgs = sorted([p for p in ADAPT_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    adapt_stems = [p.stem for p in adapt_imgs]

    for seed in SEEDS:
        ds_root = DATA_ROOT / f"st_Arm1e_class_rand_drop_s{seed}"
        yaml_p = CFG_ROOT / f"st_Arm1e_class_rand_drop_s{seed}.yaml"
        arm2_info = get_arm2_quotas(seed)
        if yaml_p.exists() and (ds_root / "labels" / "train").exists() and seed in done_seeds:
            n_tgt = len(list((ds_root / "labels" / "train").glob("tgt_*.txt")))
            n_src = len(list((ds_root / "labels" / "train").glob("src_*.txt")))
            if n_tgt == arm2_info["n_tgt_imgs"] and n_src == arm2_info["n_src_imgs"]:
                print(f"  [SKIP] s{seed} dataset & audit already verified (src={n_src}, tgt={n_tgt}).", flush=True)
                continue

        print(f"  [PREP s{seed}] Target Arm2 quotas: {arm2_info}", flush=True)
        preds_all, _ = predict_dir_streaming(FULL_MODELS[seed], ADAPT_IMG_DIR, adapt_stems, conf=CANDIDATE_CONF_THR, iou=0.70, tag=f"Adapt_Cand_s{seed}")

        cands = []
        for img_idx, (p, pr) in enumerate(zip(adapt_imgs, preds_all)):
            if len(pr) == 0:
                continue
            pc = pr[np.isin(pr[:, 0], CORE4_PCB_IDS)]
            if len(pc) == 0:
                continue
            im = cv2.imread(str(p))
            H, W = im.shape[:2]
            for row in pc:
                pcls = int(row[0])
                pconf = float(row[1])
                x1, y1, x2, y2 = [float(v) for v in row[2:6]]
                cx, cy = ((x1 + x2) / 2.0) / W, ((y1 + y2) / 2.0) / H
                bw, bh = max((x2 - x1) / W, 1e-5), max((y2 - y1) / H, 1e-5)
                cands.append({
                    "img_idx": img_idx, "stem": p.stem, "cls": pcls, "conf": pconf,
                    "W": W, "H": H, "xyxy": [x1, y1, x2, y2], "xywhn": [cx, cy, bw, bh],
                })

        keep_mask = select_class_and_img_matched_random_mask(cands, arm2_info["quotas"], arm2_info["n_tgt_imgs"], seed)

        # Verify exact match before writing dataset
        kept_cls = Counter(c["cls"] for c, k in zip(cands, keep_mask) if k)
        kept_imgs = {c["img_idx"] for c, k in zip(cands, keep_mask) if k}
        assert kept_cls == arm2_info["quotas"], f"Quota mismatch: {kept_cls} vs {arm2_info['quotas']}"
        assert len(kept_imgs) == arm2_info["n_tgt_imgs"], f"Img count mismatch: {len(kept_imgs)} vs {arm2_info['n_tgt_imgs']}"

        if ds_root.exists():
            shutil.rmtree(ds_root)
        tr_img = ds_root / "images" / "train"
        tr_lbl = ds_root / "labels" / "train"
        tr_img.mkdir(parents=True, exist_ok=True)
        tr_lbl.mkdir(parents=True, exist_ok=True)

        # Copy/hardlink exact same 1,500 src_* from Arm2's train dir
        arm2_img_dir = ABL_DATA / f"narrow1_Arm2_physics_gate_ST_s{seed}" / "images" / "train"
        arm2_lbl_dir = ABL_DATA / f"narrow1_Arm2_physics_gate_ST_s{seed}" / "labels" / "train"
        n_src = 0
        for p in sorted(arm2_img_dir.glob("src_*")):
            safe_copy_or_link(p, tr_img / p.name)
            lp = arm2_lbl_dir / f"{p.stem}.txt"
            if lp.exists():
                safe_copy_or_link(lp, tr_lbl / f"{p.stem}.txt")
            else:
                (tr_lbl / f"{p.stem}.txt").write_text("", encoding="utf-8")
            n_src += 1
        assert n_src == arm2_info["n_src_imgs"] == 1500, f"Unexpected src count: {n_src}"

        per_img_lines = defaultdict(list)
        for c, k in zip(cands, keep_mask):
            if k:
                cx, cy, bw, bh = c["xywhn"]
                per_img_lines[c["img_idx"]].append(f"{c['cls']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        for img_idx, lines in per_img_lines.items():
            p = adapt_imgs[img_idx]
            safe_copy_or_link(p, tr_img / f"tgt_{p.name}")
            (tr_lbl / f"tgt_{p.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        yaml_text = (
            f"path: {ds_root.as_posix()}\n"
            f"train: images/train\n"
            f"val: {(PCB_FOLD1_ROOT / 'images' / 'val').as_posix()}\n"
            f"nc: 8\n"
            f"names:\n"
            + "".join([f"  {i}: {nm}\n" for i, nm in enumerate(PCB_CLASSES)])
        )
        yaml_p.write_text(yaml_text, encoding="utf-8")

        aud = audit_pseudo_labels(seed, adapt_imgs, cands, keep_mask)
        aud_rows = [r for r in aud_rows if r["seed"] != seed]
        aud_rows.append(aud)
        pd.DataFrame(aud_rows).sort_values("seed").to_csv(audit_csv, index=False)
        print(f"  [PREP s{seed}] DONE: src={n_src}, tgt_imgs={len(kept_imgs)}, K={aud['n_pseudo_kept']}, TP_prec={aud['pseudo_TP_prec_pct']}%, r_tgt_pseudo={aud['target_contam_rate_pct']}%", flush=True)

    df_aud = pd.read_csv(audit_csv)
    print("\n=== Arm1e Pseudo-Label Quality Summary (3 seeds) ===", flush=True)
    print(df_aud.to_string(index=False), flush=True)
    print(f"[{now_ts()}] STAGE prep finished in {fmt_dur(time.time() - t_stage)}", flush=True)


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
        print(f"  [TIME {now_ts()}] {label} Ep {ep}/{tot} | ep={fmt_dur(ep_dt)} | elapsed={fmt_dur(elapsed)} | ETA={fmt_dur(eta)}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    model.add_callback("on_train_batch_end", on_batch_end)
    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_train_epoch_end", on_epoch_end)


def stage_train():
    print(f"\n[{now_ts()}] === STAGE 2: train (Arm1e 3 seeds, exact Arm2 hyperparams) ===", flush=True)
    t_stage = time.time()
    for seed in SEEDS:
        run_name = f"Arm1e_class_rand_drop_s{seed}"
        run_dir = RUNS_ROOT / run_name
        best_pt = run_dir / "weights" / "best.pt"
        if best_pt.exists() and completed_epochs(run_dir) >= ST_EPOCHS:
            print(f"  [SKIP] {run_name} already completed ({completed_epochs(run_dir)}/{ST_EPOCHS} ep).", flush=True)
            continue
        yaml_p = CFG_ROOT / f"st_Arm1e_class_rand_drop_s{seed}.yaml"
        assert yaml_p.exists(), f"Missing dataset yaml: {yaml_p} (run --stage prep first)"
        batch_sz = 4 if seed == 42 else 6  # Exact match to Arm2 args.yaml
        print(f"\n  [TRAIN {now_ts()}] {run_name} (seed={seed}, epochs={ST_EPOCHS}, batch={batch_sz}, mosaic=0.0, amp=False, workers=0)", flush=True)
        t0 = time.time()
        model = YOLO(str(FULL_MODELS[seed]))
        attach_callbacks(model, ST_EPOCHS, run_name)
        model.train(
            data=str(yaml_p),
            epochs=ST_EPOCHS,
            imgsz=IMGSZ,
            batch=batch_sz,
            device=0,
            workers=0,
            amp=False,
            mosaic=0.0,
            lr0=ST_LR0,
            lrf=0.1,
            warmup_epochs=1.0,
            seed=seed,
            deterministic=True,
            patience=0,
            project=str(RUNS_ROOT),
            name=run_name,
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        dt = time.time() - t0
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        print(f"  [TRAIN DONE {now_ts()}] {run_name} elapsed={fmt_dur(dt)}", flush=True)
    print(f"[{now_ts()}] STAGE train finished in {fmt_dur(time.time() - t_stage)}", flush=True)


def load_sealed_gt():
    imgs = sorted([p for p in SEALED_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    stems = [p.stem for p in imgs]
    gts_c4, gts_unm = [], []
    for p in imgs:
        im = cv2.imread(str(p))
        H, W = im.shape[:2]
        gm, gu = [], []
        for c, cx, cy, w, h in read_yolo_labels(SEALED_LBL_DIR / f"{p.stem}.txt"):
            x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
            if c in CORE4_DS_TO_PCB:
                gm.append([CORE4_DS_TO_PCB[c], x1, y1, x2, y2])
            else:
                gu.append([c, x1, y1, x2, y2])
        gts_c4.append(np.asarray(gm, dtype=np.float32) if gm else np.zeros((0, 5), dtype=np.float32))
        gts_unm.append(np.asarray(gu, dtype=np.float32) if gu else np.zeros((0, 5), dtype=np.float32))
    return stems, gts_c4, gts_unm


def evaluate_official_sealed(gts_c4, gts_unm, preds_all):
    p1_sc, p1_tp = {c: [] for c in CORE4_PCB_IDS}, {c: [] for c in CORE4_PCB_IDS}
    p2u_sc, p2u_tp = {c: [] for c in CORE4_PCB_IDS}, {c: [] for c in CORE4_PCB_IDS}
    p2a_sc, p2a_tp = {c: [] for c in CORE4_PCB_IDS}, {c: [] for c in CORE4_PCB_IDS}
    cls_ngt = {c: 0 for c in CORE4_PCB_IDS}
    n_ign_u_c50 = 0

    n_imgs = len(gts_c4)
    img_c50_npred = np.zeros(n_imgs, dtype=np.int32)
    img_c50_tgt = np.zeros(n_imgs, dtype=np.int32)
    img_c50_unm = np.zeros(n_imgs, dtype=np.int32)
    img_c50_hb_mb = np.zeros(n_imgs, dtype=np.int32)
    img_c50_n_mb = np.zeros(n_imgs, dtype=np.int32)
    img_c50_spb_sc = np.zeros(n_imgs, dtype=np.int32)
    img_c50_n_sc = np.zeros(n_imgs, dtype=np.int32)
    img_c50_bkg = np.zeros(n_imgs, dtype=np.int32)
    img_c25_tp = np.zeros(n_imgs, dtype=np.int32)
    img_c25_gt = np.zeros(n_imgs, dtype=np.int32)

    fp_c25, c50 = Counter(), Counter()

    for idx_img, (gm, gu, pr_all) in enumerate(zip(gts_c4, gts_unm, preds_all)):
        img_c25_gt[idx_img] = len(gm)
        pr_c4 = pr_all[np.isin(pr_all[:, 0], CORE4_PCB_IDS)] if len(pr_all) > 0 else np.zeros((0, 6), dtype=np.float32)

        for c in CORE4_PCB_IDS:
            gc_b = gm[gm[:, 0] == c]
            pc = pr_c4[pr_c4[:, 0] == c]
            cls_ngt[c] += len(gc_b)
            if len(pc) == 0:
                continue
            pc = pc[np.argsort(-pc[:, 1])]
            matched = np.zeros(len(gc_b), dtype=bool)
            ig_cls, _ = box_iou_and_ioa_matrix(pc[:, 2:6], gc_b[:, 1:5]) if len(gc_b) > 0 else (np.zeros((len(pc), 0)), np.zeros((len(pc), 0)))
            ig_all, _ = box_iou_and_ioa_matrix(pc[:, 2:6], gm[:, 1:5]) if len(gm) > 0 else (np.zeros((len(pc), 0)), np.zeros((len(pc), 0)))
            iu_iou, iu_ioa = box_iou_and_ioa_matrix(pc[:, 2:6], gu[:, 1:5]) if len(gu) > 0 else (np.zeros((len(pc), 0)), np.zeros((len(pc), 0)))
            for i in range(len(pc)):
                sc = float(pc[i, 1])
                hit = False
                if len(gc_b) > 0:
                    avail = np.where(~matched)[0]
                    if len(avail) > 0:
                        j = int(avail[int(np.argmax(ig_cls[i, avail]))])
                        if ig_cls[i, j] >= 0.50:
                            matched[j] = True
                            hit = True
                p1_sc[c].append(sc)
                p1_tp[c].append(1 if hit else 0)
                max_u_iou = float(iu_iou[i].max()) if iu_iou.shape[1] > 0 else 0.0
                max_u_ioa = float(iu_ioa[i].max()) if iu_ioa.shape[1] > 0 else 0.0
                max_m_iou = float(ig_all[i].max()) if ig_all.shape[1] > 0 else 0.0
                ign_u = (not hit) and (max_u_iou >= 0.10) and (max_u_iou >= max_m_iou)
                ign_a = (not hit) and (max_u_ioa >= 0.50) and (max_u_iou >= max_m_iou)
                if ign_u:
                    if sc >= 0.50:
                        n_ign_u_c50 += 1
                else:
                    p2u_sc[c].append(sc)
                    p2u_tp[c].append(1 if hit else 0)
                if not ign_a:
                    p2a_sc[c].append(sc)
                    p2a_tp[c].append(1 if hit else 0)

        for thr, cnt in [(0.25, fp_c25), (0.50, c50)]:
            pc = pr_c4[pr_c4[:, 1] >= thr] if len(pr_c4) > 0 else np.zeros((0, 6), dtype=np.float32)
            if len(pc) == 0:
                continue
            pc = pc[np.argsort(-pc[:, 1])]
            matched_g = np.zeros(len(gm), dtype=bool)
            im_, _ = box_iou_and_ioa_matrix(pc[:, 2:6], gm[:, 1:5]) if len(gm) > 0 else (np.zeros((len(pc), 0)), np.zeros((len(pc), 0)))
            iu_, _ = box_iou_and_ioa_matrix(pc[:, 2:6], gu[:, 1:5]) if len(gu) > 0 else (np.zeros((len(pc), 0)), np.zeros((len(pc), 0)))
            for i in range(len(pc)):
                pcls = int(pc[i, 0])
                cnt["n_pred"] += 1
                if thr == 0.50:
                    img_c50_npred[idx_img] += 1
                    if pcls == 3:
                        cnt["n_sc"] += 1
                        img_c50_n_sc[idx_img] += 1
                    elif pcls == 0:
                        cnt["n_mb"] += 1
                        img_c50_n_mb[idx_img] += 1
                best_s, best_j = -1.0, -1
                if len(gm) > 0:
                    sidx = np.where((gm[:, 0] == pcls) & (~matched_g))[0]
                    if len(sidx) > 0:
                        bj = sidx[int(np.argmax(im_[i, sidx]))]
                        best_s, best_j = float(im_[i, bj]), int(bj)
                if best_s >= 0.50:
                    matched_g[best_j] = True
                    cnt["TP"] += 1
                    if thr == 0.25:
                        img_c25_tp[idx_img] += 1
                elif thr == 0.50:
                    max_m = float(im_[i].max()) if im_.shape[1] > 0 else 0.0
                    max_u = float(iu_[i].max()) if iu_.shape[1] > 0 else 0.0
                    if max_u >= 0.10 and max_u >= max_m:
                        cnt["FP_unm"] += 1
                        img_c50_unm[idx_img] += 1
                        u_cls = int(gu[int(np.argmax(iu_[i])), 0])
                        if pcls == 3 and u_cls in (1, 8):
                            cnt["SP_BMFO_to_SC"] += 1
                            img_c50_spb_sc[idx_img] += 1
                            img_c50_tgt[idx_img] += 1
                        elif pcls == 0 and u_cls == 5:
                            cnt["HB_to_MB"] += 1
                            img_c50_hb_mb[idx_img] += 1
                            img_c50_tgt[idx_img] += 1
                    elif max_m < 0.10 and max_u < 0.10:
                        cnt["FP_pure_bkg"] += 1
                        img_c50_bkg[idx_img] += 1

    def calc_map(sc_map, tp_map):
        aps = {}
        for c in CORE4_PCB_IDS:
            ng = cls_ngt[c]
            if ng == 0 or len(sc_map[c]) == 0:
                aps[c] = 0.0
                continue
            ord_ = np.argsort(-np.asarray(sc_map[c]))
            tp_a = np.asarray(tp_map[c])[ord_]
            ct, cf = np.cumsum(tp_a), np.cumsum(1 - tp_a)
            aps[c] = compute_ap_101_official(ct / max(ng, 1), ct / np.maximum(ct + cf, 1e-16))
        return aps

    p1_aps = calc_map(p1_sc, p1_tp)
    p2u_aps = calc_map(p2u_sc, p2u_tp)
    p2a_aps = calc_map(p2a_sc, p2a_tp)
    n50 = max(c50["n_pred"], 1)
    tgt_n = c50["SP_BMFO_to_SC"] + c50["HB_to_MB"]
    metrics = {
        "P1_mAP50": round(float(np.mean(list(p1_aps.values()))) * 100.0, 2),
        "P2_unified_mAP50": round(float(np.mean(list(p2u_aps.values()))) * 100.0, 2),
        "P2_ioa50_mAP50": round(float(np.mean(list(p2a_aps.values()))) * 100.0, 2),
        "P2_u_n_ign_c50": n_ign_u_c50,
        "AP50_MB": round(p1_aps[0] * 100.0, 2),
        "AP50_SC": round(p1_aps[3] * 100.0, 2),
        "AP50_SH": round(p1_aps[6] * 100.0, 2),
        "AP50_OP": round(p1_aps[7] * 100.0, 2),
        "Rec_c025": round(fp_c25["TP"] / max(sum(cls_ngt.values()), 1) * 100.0, 2),
        "c50_n_pred": c50["n_pred"],
        "c50_HB_to_MB_pct": round(100.0 * c50["HB_to_MB"] / max(c50["n_mb"], 1), 2),
        "c50_SP_BMFO_to_SC_pct": round(100.0 * c50["SP_BMFO_to_SC"] / max(c50["n_sc"], 1), 2),
        "c50_r_tgt_pct": round(100.0 * tgt_n / n50, 2),
        "c50_r_unm_pct": round(100.0 * c50["FP_unm"] / n50, 2),
        "c50_pure_bkg_pct": round(100.0 * c50["FP_pure_bkg"] / n50, 2),
    }
    per_img = {
        "npred": img_c50_npred,
        "tgt": img_c50_tgt,
        "unm": img_c50_unm,
        "hb_mb": img_c50_hb_mb,
        "n_mb": img_c50_n_mb,
        "spb_sc": img_c50_spb_sc,
        "n_sc": img_c50_n_sc,
        "bkg": img_c50_bkg,
        "c25_tp": img_c25_tp,
        "c25_gt": img_c25_gt,
    }
    return metrics, per_img


def stage_eval():
    print(f"\n[{now_ts()}] === STAGE 3: eval (Official AP50 + Paired Bootstrap & t-tests vs Arm2) ===", flush=True)
    t_stage = time.time()
    out_csv = OUT_DIR / "v2_arm1e_randdrop_per_seed.csv"
    sum_csv = OUT_DIR / "v2_arm1e_randdrop_summary.csv"
    stats_csv = OUT_DIR / "v2_arm1e_vs_arm2_stats.csv"

    stems, gts_c4, gts_unm = load_sealed_gt()
    existing = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    done_seeds = set(existing["seed"].tolist()) if len(existing) > 0 else set()
    rows = existing.to_dict("records") if len(existing) > 0 else []

    for idx, seed in enumerate(SEEDS, 1):
        npz_p = NPZ_DIR / f"Arm1e_ClassRandDrop_s{seed}.npz"
        if seed in done_seeds and npz_p.exists():
            print(f"  [{idx}/3] SKIP cached Arm1e s{seed}", flush=True)
            continue
        wpath = RUNS_ROOT / f"Arm1e_class_rand_drop_s{seed}" / "weights" / "best.pt"
        assert wpath.exists(), f"Missing trained weight: {wpath}"
        preds_all, fps = predict_dir_streaming(wpath, SEALED_IMG_DIR, stems, conf=CONF_EVAL, iou=NMS_IOU, tag=f"Eval_Arm1e_s{seed}")
        m, per_img = evaluate_official_sealed(gts_c4, gts_unm, preds_all)
        rows = [r for r in rows if r["seed"] != seed]
        rows.append({"arm": "Arm1e_ClassRandDrop", "seed": seed, **m, "fps_2000": fps})
        pd.DataFrame(rows).sort_values("seed").to_csv(out_csv, index=False)
        np.savez_compressed(npz_p, **per_img)
        print(f"    [Arm1e s{seed}] P1={m['P1_mAP50']:.2f}% | P2_u={m['P2_unified_mAP50']:.2f}% | MB={m['AP50_MB']:.2f}% | SC={m['AP50_SC']:.2f}% | N_sh={m['c50_n_pred']} | r_tgt={m['c50_r_tgt_pct']:.2f}% | r_unm={m['c50_r_unm_pct']:.2f}%", flush=True)

    df_1e = pd.read_csv(out_csv).sort_values("seed")
    metric_cols = ["P1_mAP50", "P2_unified_mAP50", "P2_ioa50_mAP50", "P2_u_n_ign_c50", "AP50_MB", "AP50_SC", "AP50_SH", "AP50_OP", "Rec_c025", "c50_n_pred", "c50_r_tgt_pct", "c50_r_unm_pct", "c50_pure_bkg_pct"]
    sum_rec = {"arm": "Arm1e_ClassRandDrop", "n_seeds": len(df_1e)}
    for col in metric_cols:
        sum_rec[f"{col}_mean"] = round(float(df_1e[col].mean()), 2)
        sum_rec[f"{col}_sd"] = round(float(df_1e[col].std(ddof=1)), 2)
    df_sum = pd.DataFrame([sum_rec])
    df_sum.to_csv(sum_csv, index=False)
    print("\n=== Arm1e Summary (3 seeds, Official AP50) ===", flush=True)
    print(df_sum.to_string(index=False), flush=True)

    # Stats: Arm2_PPG_ST vs Arm1e_ClassRandDrop
    stat_rows = []
    df_main = pd.read_csv(OUT_DIR / "v2_main_per_seed.csv")
    df_a2 = df_main[df_main["arm"] == "Arm2_PPG_ST"].sort_values("seed")
    for mcol in ["P1_mAP50", "P2_unified_mAP50", "P2_ioa50_mAP50", "AP50_MB", "AP50_SC", "Rec_c025"]:
        v2 = df_a2[mcol].to_numpy(dtype=float)
        v1e = df_1e[mcol].to_numpy(dtype=float)
        t_st, p_val = ttest_rel(v2, v1e)
        stat_rows.append({
            "test_type": "paired_ttest_df2",
            "metric": mcol,
            "arm2_mean": round(float(v2.mean()), 2),
            "arm1e_mean": round(float(v1e.mean()), 2),
            "diff_arm2_minus_arm1e": round(float((v2 - v1e).mean()), 2),
            "ci95_lo": np.nan,
            "ci95_hi": np.nan,
            "t_stat": round(float(t_st), 4),
            "p_value": round(float(p_val), 4),
        })

    # 10,000-iter image-level paired Bootstrap
    rng = np.random.default_rng(20261207)
    B = 10000
    a2_npz = {k: np.stack([np.load(NPZ_DIR / f"Arm2_PPG_ST_s{s}.npz")[k] for s in SEEDS], axis=0) for k in ["npred", "tgt", "unm", "hb_mb", "n_mb", "spb_sc", "n_sc", "c25_tp", "c25_gt"]}
    e1_npz = {k: np.stack([np.load(NPZ_DIR / f"Arm1e_ClassRandDrop_s{s}.npz")[k] for s in SEEDS], axis=0) for k in ["npred", "tgt", "unm", "hb_mb", "n_mb", "spb_sc", "n_sc", "c25_tp", "c25_gt"]}
    idx_mat = rng.integers(0, a2_npz["npred"].shape[1], size=(B, a2_npz["npred"].shape[1]))
    for metric_name, num_k, den_k in [
        ("r_tgt_pct", "tgt", "npred"),
        ("r_unm_pct", "unm", "npred"),
        ("HB_to_MB_pct", "hb_mb", "n_mb"),
        ("SP_BMFO_to_SC_pct", "spb_sc", "n_sc"),
        ("Rec_c025_pct", "c25_tp", "c25_gt"),
    ]:
        diffs = np.zeros(B, dtype=np.float64)
        obs = 0.0
        a2_m = 0.0
        e1_m = 0.0
        for si in range(3):
            a2_num = a2_npz[num_k][si][idx_mat].sum(axis=1)
            a2_den = np.maximum(a2_npz[den_k][si][idx_mat].sum(axis=1), 1)
            e1_num = e1_npz[num_k][si][idx_mat].sum(axis=1)
            e1_den = np.maximum(e1_npz[den_k][si][idx_mat].sum(axis=1), 1)
            diffs += (100.0 * a2_num / a2_den - 100.0 * e1_num / e1_den) / 3.0
            r2 = 100.0 * a2_npz[num_k][si].sum() / max(a2_npz[den_k][si].sum(), 1)
            r1 = 100.0 * e1_npz[num_k][si].sum() / max(e1_npz[den_k][si].sum(), 1)
            a2_m += r2 / 3.0
            e1_m += r1 / 3.0
            obs += (r2 - r1) / 3.0
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p_two = min(float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())), 1.0)
        stat_rows.append({
            "test_type": "bootstrap_10k",
            "metric": metric_name,
            "arm2_mean": round(float(a2_m), 2),
            "arm1e_mean": round(float(e1_m), 2),
            "diff_arm2_minus_arm1e": round(float(obs), 2),
            "ci95_lo": round(float(lo), 2),
            "ci95_hi": round(float(hi), 2),
            "t_stat": np.nan,
            "p_value": round(p_two, 4),
        })

    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(stats_csv, index=False)
    print("\n=== Arm2 vs Arm1e Statistical Tests ===", flush=True)
    print(df_stats.to_string(index=False), flush=True)
    print(f"[{now_ts()}] STAGE eval finished in {fmt_dur(time.time() - t_stage)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prep", "train", "eval", "all"], default="all")
    args = parser.parse_args()
    t0 = time.time()
    if args.stage in ("prep", "all"):
        stage_prep()
    if args.stage in ("train", "all"):
        stage_train()
    if args.stage in ("eval", "all"):
        stage_eval()
    print(f"\n[{now_ts()}] ALL REQUESTED STAGES FINISHED in {fmt_dur(time.time() - t0)}", flush=True)


if __name__ == "__main__":
    main()
