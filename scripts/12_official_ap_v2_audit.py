r"""
Plan-A v2 Official-AP (Ultralytics 8.4.202 Parity) Pure-Inference Audit Script
(GTX 1650 4GB + Windows Safe)
NO retraining! Runs resumable streaming inference (conf=0.001, NMS iou=0.60, workers=0, batch=4)
across ALL existing checkpoints under the official Ultralytics 8.4.202 compute_ap evaluator
(vertical drop-to-zero sentinel [recall[-1], 0.0] + greedy unmatched GT matching):

  --stage main_subgroups : 27 YOLO11n checkpoints (9 arms x 3 seeds) on target_confirm_SEALED (2,000 imgs)
                           + Paired two-sided t-tests (df=2) + D5 IoA vs IoU deviation stats
                           + D4 Ultralytics 8.4.202 ap_per_class cross-check on 9 core models
                           + 4 Board-Family Subgroups (S, Y, NO_PREFIX, E) on 9 core models
  --stage cross          : 18 cross-detector/scale checkpoints (YOLOv8n + YOLO11s x 3 seeds)
  --stage fewshot        : 8 Few-Shot checkpoints (K=16,32 x 3 seeds; K=100,500 x s42)
  --stage reverse        : 7 Reverse checkpoints (Rev_Arm0 s42; Rev_Arm1/Rev_Arm2 x 3 seeds) on PCB-IND test (458 imgs)
  --stage all            : Run all 4 stages sequentially.
"""
import os
import gc
import time
import argparse
from pathlib import Path
from collections import Counter

ROOT = Path(os.environ.get("PPGST_ROOT", "."))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "RouteK_B_PlanA_Audit" / "_yolo_cfg"))

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

ABL_DATA_ROOT = ROOT / "RouteK_B_Ablation" / "data"
SEALED_IMG_DIR = ABL_DATA_ROOT / "dspcb_target_confirm_SEALED" / "images"
SEALED_LBL_DIR = ABL_DATA_ROOT / "dspcb_target_confirm_SEALED" / "labels"

PCB_TEST_IMG_DIR = ROOT / "RouteK_V2" / "data" / "pcb_ind_batch_disjoint" / "images" / "test"
PCB_TEST_LBL_DIR = ROOT / "RouteK_V2" / "data" / "pcb_ind_batch_disjoint" / "labels" / "test"

OUT_DIR = ROOT / "RouteK_B_PlanA_Audit" / "metrics_v2_official_ap"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CORE4_DS_TO_PCB = {0: 6, 2: 3, 3: 7, 4: 0}
CORE4_PCB_IDS = sorted(CORE4_DS_TO_PCB.values())  # [0:MB, 3:SC, 6:SH, 7:OP]
CORE4_DS_IDS = sorted(CORE4_DS_TO_PCB.keys())     # [0:SH, 2:SC, 3:OP, 4:MB]

SEEDS = [42, 1024, 2026]
PRED_BATCH = 4
IMGSZ = 640
NMS_IOU = 0.60
CONF_EVAL = 0.001


def now_ts() -> str:
    return time.strftime("%H:%M:%S")


def fmt_dur(sec: float) -> str:
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h > 0 else f"{m}m{s:02d}s"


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


def box_iou_and_ioa_matrix(pred_xyxy: np.ndarray, gt_xyxy: np.ndarray):
    """Returns (IoU_matrix, IoA_matrix) where IoA = |pred ∩ gt| / |pred|."""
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
    """Exact Ultralytics 8.4.202 compute_ap with vertical drop-to-zero sentinel."""
    mrec = np.concatenate(([0.0], recalls, [recalls[-1] if len(recalls) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def get_prefix_group(stem: str) -> str:
    """Exact prefix grouping rule matching k_B_narrow1_capped_train_and_confirm.py."""
    if "_" in stem:
        p = stem.split("_")[0]
        return p if p in ("S", "Y", "E") else "OTHER_PREFIX"
    return "NO_PREFIX"


def load_dataset_gt(img_dir: Path, lbl_dir: Path, cls_map: dict):
    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    stems = [p.stem for p in imgs]
    gts_c4, gts_unm = [], []
    for p in imgs:
        im = cv2.imread(str(p))
        H, W = im.shape[:2]
        gm, gu = [], []
        for c, cx, cy, w, h in read_yolo_labels(lbl_dir / f"{p.stem}.txt"):
            x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
            if c in cls_map:
                gm.append([cls_map[c], x1, y1, x2, y2])
            else:
                gu.append([c, x1, y1, x2, y2])
        gts_c4.append(np.asarray(gm, dtype=np.float32) if gm else np.zeros((0, 5), dtype=np.float32))
        gts_unm.append(np.asarray(gu, dtype=np.float32) if gu else np.zeros((0, 5), dtype=np.float32))
    return stems, gts_c4, gts_unm


def predict_dir_streaming(weight_path: Path, img_dir: Path, stems: list, tag: str):
    """Single directory-string streaming inference (Windows/GTX-1650 safe)."""
    model = YOLO(str(weight_path))
    pred_map = {}
    t0 = time.time()
    n_done = 0
    total_n = max(len(stems), 1)
    for r in model.predict(
        source=str(img_dir),
        imgsz=IMGSZ,
        conf=CONF_EVAL,
        iou=NMS_IOU,
        batch=PRED_BATCH,
        device=0 if torch.cuda.is_available() else "cpu",
        half=False,
        workers=0,
        stream=True,
        verbose=False,
    ):
        st = Path(r.path).stem
        if r.boxes is not None and len(r.boxes) > 0:
            cls_ = r.boxes.cls.detach().cpu().numpy().astype(np.float32)
            conf_ = r.boxes.conf.detach().cpu().numpy().astype(np.float32)
            xyxy = r.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            pred_map[st] = np.column_stack([cls_, conf_, xyxy]).astype(np.float32)
        else:
            pred_map[st] = np.zeros((0, 6), dtype=np.float32)
        n_done += 1
        if n_done % 1000 == 0:
            gc.collect()
    dt = max(time.time() - t0, 1e-6)
    fps = round(len(stems) / dt, 1)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    preds_all = [pred_map.get(st, np.zeros((0, 6), dtype=np.float32)) for st in stems]
    print(f"  [{now_ts()}] {tag}: inferred {len(stems)}/{total_n} imgs in {dt:.1f}s ({fps} FPS)", flush=True)
    return preds_all, fps


def verify_ultralytics_parity(gts_c4, preds_all, v2_p1_map50: float):
    """Cross-checks v2 P1 mAP50 directly against Ultralytics 8.4.202 ap_per_class."""
    u_tp_list, u_conf_list, u_pcls_list, u_tcls_list = [], [], [], []
    iouv = np.linspace(0.5, 0.95, 10, dtype=np.float32)
    for gm, pr_all in zip(gts_c4, preds_all):
        pr_c4 = pr_all[np.isin(pr_all[:, 0], CORE4_PCB_IDS)] if len(pr_all) > 0 else np.zeros((0, 6), dtype=np.float32)
        if len(gm) > 0:
            u_tcls_list.append(gm[:, 0].astype(np.int64))
        if len(pr_c4) > 0:
            ord_u = np.argsort(-pr_c4[:, 1])
            pr_u = pr_c4[ord_u]
            pcls_u = pr_u[:, 0].astype(np.int64)
            conf_u = pr_u[:, 1].astype(np.float32)
            correct = np.zeros((len(pr_u), len(iouv)), dtype=bool)
            if len(gm) > 0:
                iou_mat, _ = box_iou_and_ioa_matrix(pr_u[:, 2:6], gm[:, 1:5])
                iou_lg = iou_mat.T
                correct_class = (gm[:, 0].astype(np.int64)[:, None] == pcls_u[None, :])
                iou_lg = iou_lg * correct_class
                matched_u = np.zeros((iou_lg.shape[0], len(iouv)), dtype=bool)
                for j in np.flatnonzero((iou_lg >= iouv.min()).any(0)):
                    available = np.where(matched_u, 0.0, iou_lg[:, j, None])
                    k = available.argmax(0)
                    correct[j] = available[k, range(len(iouv))] >= iouv
                    matched_u[k, range(len(iouv))] |= correct[j]
            u_tp_list.append(correct)
            u_conf_list.append(conf_u)
            u_pcls_list.append(pcls_u)
    tp_all = np.concatenate(u_tp_list, axis=0) if u_tp_list else np.zeros((0, 10), dtype=bool)
    conf_all = np.concatenate(u_conf_list, axis=0) if u_conf_list else np.zeros((0,), dtype=np.float32)
    pcls_all = np.concatenate(u_pcls_list, axis=0) if u_pcls_list else np.zeros((0,), dtype=np.int64)
    tcls_all = np.concatenate(u_tcls_list, axis=0) if u_tcls_list else np.zeros((0,), dtype=np.int64)
    _, _, _, _, _, ap_mat, u_classes, *_ = ap_per_class(tp_all, conf_all, pcls_all, tcls_all, plot=False)
    ult_aps = {c: 0.0 for c in CORE4_PCB_IDS}
    for idx_c, c_val in enumerate(u_classes):
        if int(c_val) in ult_aps:
            ult_aps[int(c_val)] = float(ap_mat[idx_c, 0])
    ult_map = float(np.mean(list(ult_aps.values()))) * 100.0
    return round(ult_map, 4), round(abs(v2_p1_map50 - ult_map), 4)


def evaluate_unified_v2(gts_c4, gts_unm, preds_all, cls_ids, is_reverse=False):
    """
    Official-AP Plan-A evaluator (Ultralytics 8.4.202 compute_ap parity + skip-matched GT)
    supporting both forward (CORE4_PCB_IDS=[0,3,6,7]) and reverse (CORE4_DS_IDS=[0,2,3,4]).
    """
    p1_sc = {c: [] for c in cls_ids}
    p1_tp = {c: [] for c in cls_ids}
    p2u_sc = {c: [] for c in cls_ids}
    p2u_tp = {c: [] for c in cls_ids}
    p2a_sc = {c: [] for c in cls_ids}
    p2a_tp = {c: [] for c in cls_ids}
    cls_ngt = {c: 0 for c in cls_ids}

    fp_c25, c50 = Counter(), Counter()
    n_ign_u_c50 = 0
    c50_empty_fp = 0

    for gm, gu, pr_all in zip(gts_c4, gts_unm, preds_all):
        pr_c4 = pr_all[np.isin(pr_all[:, 0], cls_ids)] if len(pr_all) > 0 else np.zeros((0, 6), dtype=np.float32)
        if is_reverse and len(gm) == 0 and len(gu) == 0 and len(pr_c4) > 0:
            c50_empty_fp += int(np.sum(pr_c4[:, 1] >= 0.50))

        for c in cls_ids:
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
            mg = np.zeros(len(gm), dtype=bool)
            im_, _ = box_iou_and_ioa_matrix(pc[:, 2:6], gm[:, 1:5]) if len(gm) > 0 else (np.zeros((len(pc), 0)), np.zeros((len(pc), 0)))
            iu_, _ = box_iou_and_ioa_matrix(pc[:, 2:6], gu[:, 1:5]) if len(gu) > 0 else (np.zeros((len(pc), 0)), np.zeros((len(pc), 0)))
            for i in range(len(pc)):
                pcls = int(pc[i, 0])
                cnt["n_pred"] += 1
                if thr == 0.50 and not is_reverse:
                    if pcls == 3:
                        cnt["n_sc"] += 1
                    elif pcls == 0:
                        cnt["n_mb"] += 1
                best_s, best_j = -1.0, -1
                if len(gm) > 0:
                    sidx = np.where((gm[:, 0] == pcls) & (~mg))[0]
                    if len(sidx) > 0:
                        bj = sidx[int(np.argmax(im_[i, sidx]))]
                        best_s, best_j = float(im_[i, bj]), int(bj)
                if best_s >= 0.50:
                    mg[best_j] = True
                    cnt["TP"] += 1
                elif thr == 0.50:
                    max_m = float(im_[i].max()) if im_.shape[1] > 0 else 0.0
                    max_u = float(iu_[i].max()) if iu_.shape[1] > 0 else 0.0
                    if max_u >= 0.10 and max_u >= max_m:
                        cnt["FP_unm"] += 1
                        if not is_reverse:
                            u_cls = int(gu[int(np.argmax(iu_[i])), 0])
                            if pcls == 3 and u_cls in (1, 8):
                                cnt["SP_BMFO_to_SC"] += 1
                            elif pcls == 0 and u_cls == 5:
                                cnt["HB_to_MB"] += 1
                    elif max_m < 0.10 and max_u < 0.10:
                        cnt["FP_pure_bkg"] += 1

    def calc_map(sc_map, tp_map):
        aps = {}
        for c in cls_ids:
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

    p1_raw = float(np.mean(list(p1_aps.values()))) * 100.0
    p2u_raw = float(np.mean(list(p2u_aps.values()))) * 100.0
    p2a_raw = float(np.mean(list(p2a_aps.values()))) * 100.0
    n50 = max(c50["n_pred"], 1)

    if not is_reverse:
        tgt_n = c50["SP_BMFO_to_SC"] + c50["HB_to_MB"]
        return {
            "P1_mAP50_raw": p1_raw,
            "P1_mAP50": round(p1_raw, 2),
            "P2_unified_mAP50": round(p2u_raw, 2),
            "P2_ioa50_mAP50": round(p2a_raw, 2),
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
    else:
        return {
            "P1_mAP50": round(p1_raw, 2),
            "P2_unified_mAP50": round(p2u_raw, 2),
            "P2_ioa50_mAP50": round(p2a_raw, 2),
            "AP50_SH": round(p1_aps[0] * 100.0, 2),
            "AP50_SC": round(p1_aps[2] * 100.0, 2),
            "AP50_OP": round(p1_aps[3] * 100.0, 2),
            "AP50_MB": round(p1_aps[4] * 100.0, 2),
            "Rec_c025": round(fp_c25["TP"] / max(sum(cls_ngt.values()), 1) * 100.0, 2),
            "c50_n_pred": c50["n_pred"],
            "c50_TP_prec_pct": round(100.0 * c50["TP"] / n50, 2),
            "c50_r_unm_pct": round(100.0 * c50["FP_unm"] / n50, 2),
            "c50_pure_bkg_pct": round(100.0 * c50["FP_pure_bkg"] / n50, 2),
            "c50_FP_unm_n": c50["FP_unm"],
            "c50_empty_fp": c50_empty_fp,
        }


def summarize_by_group(df: pd.DataFrame, group_cols: list, metric_cols: list):
    rows = []
    for key, sub in df.groupby(group_cols, sort=False):
        rec = {c: v for c, v in zip(group_cols, key if isinstance(key, tuple) else (key,))}
        rec["n_seeds"] = len(sub)
        for col in metric_cols:
            rec[f"{col}_mean"] = round(float(sub[col].mean()), 2)
            rec[f"{col}_sd"] = round(float(sub[col].std(ddof=1)), 2) if len(sub) > 1 else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def stage_main_subgroups():
    print(f"\n[{now_ts()}] === STAGE 1: Main 27 YOLO11n Checkpoints + D4 Cross-Check + D3 Subgroups ===", flush=True)
    main_csv = OUT_DIR / "v2_main_per_seed.csv"
    main_sum_csv = OUT_DIR / "v2_main_summary.csv"
    ttest_csv = OUT_DIR / "v2_main_paired_ttests.csv"
    d4_csv = OUT_DIR / "v2_d4_ultralytics_verify.csv"
    sub_csv = OUT_DIR / "v2_subgroup_per_seed.csv"
    sub_sum_csv = OUT_DIR / "v2_subgroup_summary.csv"

    stems, gts_c4, gts_unm = load_dataset_gt(SEALED_IMG_DIR, SEALED_LBL_DIR, CORE4_DS_TO_PCB)
    prefix_groups = [get_prefix_group(st) for st in stems]
    target_groups = ["S", "Y", "NO_PREFIX", "E"]
    group_indices = {g: [i for i, pg in enumerate(prefix_groups) if pg == g] for g in target_groups}

    models = []
    for s in SEEDS:
        models.extend([
            ("Arm0_Source", s, ROOT / f"RouteK_V2/runs/bd_b100_full_s{s}/weights/best.pt"),
            ("Arm1_ConfST", s, ROOT / f"RouteK_B_Ablation/runs/narrow1_Arm1_matched_conf_ST_s{s}/weights/best.pt"),
            ("Arm1b_TTA", s, ROOT / f"RouteK_B_Baselines/runs/narrow1_Arm1b_TTA_consistency_ST_s{s}/weights/best.pt"),
            ("Arm1c_CBST", s, ROOT / f"RouteK_B_Baselines/runs/narrow1_Arm1c_CBST_balanced_ST_s{s}/weights/best.pt"),
            ("Arm1d_DropMBSC", s, ROOT / f"RouteK_B_Step2_Controls/runs/Arm1d_drop_MB_SC_s{s}/weights/best.pt"),
            ("Arm2a_HoleOnly", s, ROOT / f"RouteK_B_Ablation/runs/narrow1_Arm2a_hole_only_ST_s{s}/weights/best.pt"),
            ("Arm2b_SCOnly", s, ROOT / f"RouteK_B_Ablation/runs/narrow1_Arm2b_sc_only_ST_s{s}/weights/best.pt"),
            ("Arm2_PPG_ST", s, ROOT / f"RouteK_B_Ablation/runs/narrow1_Arm2_physics_gate_ST_s{s}/weights/best.pt"),
            ("Arm2_SrcCal", s, ROOT / f"RouteK_B_BlindHardening/runs/Arm2_srcCal_s{s}/weights/best.pt"),
        ])

    existing_main = pd.read_csv(main_csv) if main_csv.exists() else pd.DataFrame()
    done_main = set(zip(existing_main["arm"], existing_main["seed"])) if len(existing_main) > 0 else set()
    main_rows = existing_main.to_dict("records") if len(existing_main) > 0 else []

    existing_d4 = pd.read_csv(d4_csv) if d4_csv.exists() else pd.DataFrame()
    done_d4 = set(zip(existing_d4["arm"], existing_d4["seed"])) if len(existing_d4) > 0 else set()
    d4_rows = existing_d4.to_dict("records") if len(existing_d4) > 0 else []

    existing_sub = pd.read_csv(sub_csv) if sub_csv.exists() else pd.DataFrame()
    done_sub = set(zip(existing_sub["prefix_group"], existing_sub["arm"], existing_sub["seed"])) if len(existing_sub) > 0 else set()
    sub_rows = existing_sub.to_dict("records") if len(existing_sub) > 0 else []

    core_arms = {"Arm0_Source", "Arm1_ConfST", "Arm2_PPG_ST"}
    t_stage = time.time()
    n_total = len(models)

    for idx, (arm, seed, wpath) in enumerate(models, 1):
        need_main = (arm, seed) not in done_main
        need_d4 = (arm in core_arms) and ((arm, seed) not in done_d4)
        need_sub = (arm in core_arms) and any((g, arm, seed) not in done_sub for g in target_groups)
        if not (need_main or need_d4 or need_sub):
            print(f"  [{idx}/{n_total}] SKIP cached: {arm} s{seed}", flush=True)
            continue
        assert wpath.exists(), f"Missing weight: {wpath}"
        preds_all, fps = predict_dir_streaming(wpath, SEALED_IMG_DIR, stems, f"[{idx}/{n_total}] {arm}_s{seed}")
        m = evaluate_unified_v2(gts_c4, gts_unm, preds_all, CORE4_PCB_IDS, is_reverse=False)
        p1_raw = m.pop("P1_mAP50_raw")

        if need_main:
            main_rows.append({"arm": arm, "seed": seed, **m, "P1_mAP50_raw": round(p1_raw, 4), "fps_2000": fps})
            pd.DataFrame(main_rows).to_csv(main_csv, index=False)

        if need_d4:
            ult_map, abs_diff = verify_ultralytics_parity(gts_c4, preds_all, p1_raw)
            d4_rows.append({"arm": arm, "seed": seed, "v2_P1_mAP50": round(p1_raw, 4), "ultralytics_ap_per_class_P1": ult_map, "abs_diff_pp": abs_diff})
            pd.DataFrame(d4_rows).to_csv(d4_csv, index=False)
            print(f"    [D4 Ultralytics Verify] v2={p1_raw:.4f}% vs official={ult_map:.4f}% (diff={abs_diff:.4f} pp)", flush=True)

        if need_sub:
            for g in target_groups:
                if (g, arm, seed) in done_sub:
                    continue
                idxs = group_indices[g]
                sm = evaluate_unified_v2([gts_c4[i] for i in idxs], [gts_unm[i] for i in idxs], [preds_all[i] for i in idxs], CORE4_PCB_IDS, is_reverse=False)
                sm.pop("P1_mAP50_raw", None)
                sub_rows.append({"prefix_group": g, "n_imgs": len(idxs), "arm": arm, "seed": seed, **sm})
            pd.DataFrame(sub_rows).to_csv(sub_csv, index=False)

        elapsed = time.time() - t_stage
        eta = elapsed / idx * (n_total - idx)
        print(
            f"    -> P1={m['P1_mAP50']:.2f}% | P2_u={m['P2_unified_mAP50']:.2f}% (ign@50={m['P2_u_n_ign_c50']}) "
            f"| P2_ioa={m['P2_ioa50_mAP50']:.2f}% | r_tgt={m['c50_r_tgt_pct']:.2f}% | elapsed={fmt_dur(elapsed)}, ETA={fmt_dur(eta)}",
            flush=True,
        )

    df_main = pd.DataFrame(main_rows)
    arm_order = ["Arm0_Source", "Arm1_ConfST", "Arm1b_TTA", "Arm1c_CBST", "Arm2a_HoleOnly", "Arm2b_SCOnly", "Arm2_PPG_ST", "Arm1d_DropMBSC", "Arm2_SrcCal"]
    df_main["arm_cat"] = pd.Categorical(df_main["arm"], categories=arm_order, ordered=True)
    df_main = df_main.sort_values(["arm_cat", "seed"]).drop(columns=["arm_cat"])
    metric_cols = ["P1_mAP50", "P2_unified_mAP50", "P2_ioa50_mAP50", "P2_u_n_ign_c50", "AP50_MB", "AP50_SC", "AP50_SH", "AP50_OP", "Rec_c025", "c50_n_pred", "c50_r_tgt_pct", "c50_r_unm_pct", "c50_pure_bkg_pct"]
    df_main_sum = summarize_by_group(df_main, ["arm"], metric_cols)
    df_main_sum.to_csv(main_sum_csv, index=False)

    # D5 check: |P2_u - P2_ioa|
    df_main["ioa_abs_diff"] = (df_main["P2_unified_mAP50"] - df_main["P2_ioa50_mAP50"]).abs()
    matched_k_arms = ["Arm1_ConfST", "Arm1b_TTA", "Arm1c_CBST", "Arm2_PPG_ST"]
    print("\n=== D5 IoA vs Unified P2 Deviation Check ===", flush=True)
    for arm in arm_order:
        sub = df_main[df_main["arm"] == arm]
        print(f"  {arm:15s}: |mean P2_u - mean P2_ioa| = {abs(sub['P2_unified_mAP50'].mean() - sub['P2_ioa50_mAP50'].mean()):.2f} pp | max single-seed = {sub['ioa_abs_diff'].max():.2f} pp", flush=True)
    print(f"  Max single-seed across all 27 runs: {df_main['ioa_abs_diff'].max():.2f} pp", flush=True)

    # Paired two-sided t-tests (df=2)
    tt_rows = []
    a2 = df_main[df_main["arm"] == "Arm2_PPG_ST"].sort_values("seed")
    for base_arm in ["Arm1_ConfST", "Arm0_Source", "Arm1b_TTA", "Arm1c_CBST"]:
        ab = df_main[df_main["arm"] == base_arm].sort_values("seed")
        for mcol in ["P1_mAP50", "P2_unified_mAP50", "P2_ioa50_mAP50", "Rec_c025"]:
            v2_arr = a2[mcol].to_numpy(dtype=float)
            vb_arr = ab[mcol].to_numpy(dtype=float)
            t_stat, p_val = ttest_rel(v2_arr, vb_arr)
            tt_rows.append({
                "comparison": f"Arm2_vs_{base_arm}",
                "metric": mcol,
                "arm2_mean": round(float(v2_arr.mean()), 2),
                "base_mean": round(float(vb_arr.mean()), 2),
                "diff_pp": round(float((v2_arr - vb_arr).mean()), 2),
                "t_stat": round(float(t_stat), 4),
                "df": 2,
                "p_two_sided": round(float(p_val), 4),
            })
    df_tt = pd.DataFrame(tt_rows)
    df_tt.to_csv(ttest_csv, index=False)

    df_d4 = pd.DataFrame(d4_rows)
    print(f"\n=== D4 Official Ultralytics 8.4.202 Parity (9 Core Models) ===\n  Max abs diff = {df_d4['abs_diff_pp'].max():.4f} pp", flush=True)
    print("\n=== Official-AP Main Table Summary (9 Arms) ===", flush=True)
    print(df_main_sum[["arm", "P1_mAP50_mean", "P1_mAP50_sd", "P2_unified_mAP50_mean", "P2_unified_mAP50_sd", "AP50_MB_mean", "AP50_SC_mean", "c50_r_tgt_pct_mean", "c50_r_unm_pct_mean"]].to_string(index=False), flush=True)
    print("\n=== Paired Two-Sided t-tests (df=2) ===", flush=True)
    print(df_tt.to_string(index=False), flush=True)

    # Subgroup summary
    df_sub = pd.DataFrame(sub_rows)
    df_sub["arm_cat"] = pd.Categorical(df_sub["arm"], categories=["Arm0_Source", "Arm1_ConfST", "Arm2_PPG_ST"], ordered=True)
    df_sub = df_sub.sort_values(["prefix_group", "arm_cat", "seed"]).drop(columns=["arm_cat"])
    df_sub_sum = summarize_by_group(df_sub, ["prefix_group", "n_imgs", "arm"], ["P1_mAP50", "P2_unified_mAP50", "c50_r_tgt_pct", "c50_r_unm_pct"])
    df_sub_sum.to_csv(sub_sum_csv, index=False)
    wins_p1 = wins_p2 = wins_rtgt = 0
    for g in target_groups:
        a1s = df_sub[(df_sub["prefix_group"] == g) & (df_sub["arm"] == "Arm1_ConfST")].sort_values("seed")
        a2s = df_sub[(df_sub["prefix_group"] == g) & (df_sub["arm"] == "Arm2_PPG_ST")].sort_values("seed")
        wins_p1 += int(np.sum(a2s["P1_mAP50"].to_numpy() > a1s["P1_mAP50"].to_numpy()))
        wins_p2 += int(np.sum(a2s["P2_unified_mAP50"].to_numpy() > a1s["P2_unified_mAP50"].to_numpy()))
        wins_rtgt += int(np.sum(a2s["c50_r_tgt_pct"].to_numpy() < a1s["c50_r_tgt_pct"].to_numpy()))
    print(f"\n=== Official-AP Subgroups (Arm2 vs Arm1 wins/12: P1={wins_p1}/12, P2_u={wins_p2}/12, r_tgt={wins_rtgt}/12) ===", flush=True)
    print(df_sub_sum.to_string(index=False), flush=True)


def stage_cross():
    print(f"\n[{now_ts()}] === STAGE 2: Cross-Detector (YOLOv8n) & Cross-Scale (YOLO11s) (18 Checkpoints) ===", flush=True)
    out_csv = OUT_DIR / "v2_cross_per_seed.csv"
    sum_csv = OUT_DIR / "v2_cross_summary.csv"
    stems, gts_c4, gts_unm = load_dataset_gt(SEALED_IMG_DIR, SEALED_LBL_DIR, CORE4_DS_TO_PCB)

    models = []
    for s in SEEDS:
        models.extend([
            ("v8n_Arm0_Source", s, ROOT / f"RouteK_B_CrossDetector/runs/v8n_source_pcb_s{s}/weights/best.pt"),
            ("v8n_Arm1_ConfST", s, ROOT / f"RouteK_B_CrossDetector/runs/v8n_Arm1_matched_conf_ST_s{s}/weights/best.pt"),
            ("v8n_Arm2_PPG_ST", s, ROOT / f"RouteK_B_CrossDetector/runs/v8n_Arm2_physics_gate_ST_s{s}/weights/best.pt"),
            ("v11s_Arm0_Source", s, ROOT / f"RouteK_B_CrossScale/runs/v11s_source_pcb_s{s}/weights/best.pt"),
            ("v11s_Arm1_ConfST", s, ROOT / f"RouteK_B_CrossScale/runs/v11s_Arm1_matched_conf_ST_s{s}/weights/best.pt"),
            ("v11s_Arm2_PPG_ST", s, ROOT / f"RouteK_B_CrossScale/runs/v11s_Arm2_physics_gate_ST_s{s}/weights/best.pt"),
        ])

    existing = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    done_keys = set(zip(existing["arm"], existing["seed"])) if len(existing) > 0 else set()
    rows = existing.to_dict("records") if len(existing) > 0 else []

    t_stage = time.time()
    for idx, (arm, seed, wpath) in enumerate(models, 1):
        if (arm, seed) in done_keys:
            print(f"  [{idx}/{len(models)}] SKIP cached: {arm} s{seed}", flush=True)
            continue
        assert wpath.exists(), f"Missing weight: {wpath}"
        preds_all, fps = predict_dir_streaming(wpath, SEALED_IMG_DIR, stems, f"[{idx}/{len(models)}] {arm}_s{seed}")
        m = evaluate_unified_v2(gts_c4, gts_unm, preds_all, CORE4_PCB_IDS, is_reverse=False)
        m.pop("P1_mAP50_raw", None)
        rows.append({"arm": arm, "seed": seed, **m, "fps_2000": fps})
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        elapsed = time.time() - t_stage
        eta = elapsed / idx * (len(models) - idx)
        print(f"    -> P1={m['P1_mAP50']:.2f}% | P2_u={m['P2_unified_mAP50']:.2f}% | r_tgt={m['c50_r_tgt_pct']:.2f}% | elapsed={fmt_dur(elapsed)}, ETA={fmt_dur(eta)}", flush=True)

    df = pd.DataFrame(rows)
    order = ["v8n_Arm0_Source", "v8n_Arm1_ConfST", "v8n_Arm2_PPG_ST", "v11s_Arm0_Source", "v11s_Arm1_ConfST", "v11s_Arm2_PPG_ST"]
    df["arm_cat"] = pd.Categorical(df["arm"], categories=order, ordered=True)
    df = df.sort_values(["arm_cat", "seed"]).drop(columns=["arm_cat"])
    df_sum = summarize_by_group(df, ["arm"], ["P1_mAP50", "P2_unified_mAP50", "AP50_MB", "AP50_SC", "AP50_SH", "AP50_OP", "c50_r_tgt_pct", "c50_r_unm_pct"])
    df_sum.to_csv(sum_csv, index=False)
    print("\n=== Official-AP Cross-Detector & Cross-Scale Summary ===", flush=True)
    print(df_sum.to_string(index=False), flush=True)


def stage_fewshot():
    print(f"\n[{now_ts()}] === STAGE 3: Few-Shot Unified Official-AP Audit (8 Checkpoints, NMS=0.60) ===", flush=True)
    out_csv = OUT_DIR / "v2_fewshot_per_seed.csv"
    sum_csv = OUT_DIR / "v2_fewshot_summary.csv"
    stems, gts_c4, gts_unm = load_dataset_gt(SEALED_IMG_DIR, SEALED_LBL_DIR, CORE4_DS_TO_PCB)

    models = [
        (16, 42, ROOT / "RouteK_B_Step2_Controls/runs/fewshot_k16_s42/weights/best.pt"),
        (16, 1024, ROOT / "RouteK_B_BlindHardening/runs/FewShot_K16_s1024/weights/best.pt"),
        (16, 2026, ROOT / "RouteK_B_BlindHardening/runs/FewShot_K16_s2026/weights/best.pt"),
        (32, 42, ROOT / "RouteK_B_Step2_Controls/runs/fewshot_k32_s42/weights/best.pt"),
        (32, 1024, ROOT / "RouteK_B_BlindHardening/runs/FewShot_K32_s1024/weights/best.pt"),
        (32, 2026, ROOT / "RouteK_B_BlindHardening/runs/FewShot_K32_s2026/weights/best.pt"),
        (100, 42, ROOT / "RouteK_B_Step2_Controls/runs/fewshot_k100_s42/weights/best.pt"),
        (500, 42, ROOT / "RouteK_B_Step2_Controls/runs/fewshot_k500_s42/weights/best.pt"),
    ]

    existing = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    done_keys = set(zip(existing["k_sup"], existing["seed"])) if len(existing) > 0 else set()
    rows = existing.to_dict("records") if len(existing) > 0 else []

    t_stage = time.time()
    for idx, (k_sup, seed, wpath) in enumerate(models, 1):
        if (k_sup, seed) in done_keys:
            print(f"  [{idx}/{len(models)}] SKIP cached: FewShot K={k_sup} s{seed}", flush=True)
            continue
        assert wpath.exists(), f"Missing weight: {wpath}"
        preds_all, fps = predict_dir_streaming(wpath, SEALED_IMG_DIR, stems, f"[{idx}/{len(models)}] FewShot_K{k_sup}_s{seed}")
        m = evaluate_unified_v2(gts_c4, gts_unm, preds_all, CORE4_PCB_IDS, is_reverse=False)
        m.pop("P1_mAP50_raw", None)
        rows.append({"k_sup": k_sup, "seed": seed, **m, "fps_2000": fps})
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        elapsed = time.time() - t_stage
        eta = elapsed / idx * (len(models) - idx)
        print(f"    -> P1={m['P1_mAP50']:.2f}% | P2_u={m['P2_unified_mAP50']:.2f}% | r_tgt={m['c50_r_tgt_pct']:.2f}% | elapsed={fmt_dur(elapsed)}, ETA={fmt_dur(eta)}", flush=True)

    df = pd.DataFrame(rows).sort_values(["k_sup", "seed"])
    df_sum = summarize_by_group(df, ["k_sup"], ["P1_mAP50", "P2_unified_mAP50", "c50_r_tgt_pct"])
    df_sum.to_csv(sum_csv, index=False)
    print("\n=== Official-AP Few-Shot Summary (NMS=0.60) ===", flush=True)
    print(df_sum.to_string(index=False), flush=True)


def stage_reverse():
    print(f"\n[{now_ts()}] === STAGE 4: Reverse Cross-Factory Official-AP Audit (7 Checkpoints, NMS=0.60, Unified P2) ===", flush=True)
    out_csv = OUT_DIR / "v2_reverse_per_seed.csv"
    sum_csv = OUT_DIR / "v2_reverse_summary.csv"
    pcb_to_ds = {6: 0, 3: 2, 7: 3, 0: 4}
    stems, gts_c4, gts_unm = load_dataset_gt(PCB_TEST_IMG_DIR, PCB_TEST_LBL_DIR, pcb_to_ds)

    models = [
        ("Rev_Arm0_Source", 42, ROOT / "RouteK_B_Reverse/runs/rev_source_dspcb_9cls_s42/weights/best.pt"),
        ("Rev_Arm1_ConfST", 42, ROOT / "RouteK_B_Reverse/runs/Rev_Arm1_matched_conf_ST_s42/weights/best.pt"),
        ("Rev_Arm1_ConfST", 1024, ROOT / "RouteK_B_BlindHardening/runs/Rev_Arm1_matched_conf_ST_s1024/weights/best.pt"),
        ("Rev_Arm1_ConfST", 2026, ROOT / "RouteK_B_BlindHardening/runs/Rev_Arm1_matched_conf_ST_s2026/weights/best.pt"),
        ("Rev_Arm2_PPG_ST", 42, ROOT / "RouteK_B_Reverse/runs/Rev_Arm2_physics_gate_ST_s42/weights/best.pt"),
        ("Rev_Arm2_PPG_ST", 1024, ROOT / "RouteK_B_BlindHardening/runs/Rev_Arm2_physics_gate_ST_s1024/weights/best.pt"),
        ("Rev_Arm2_PPG_ST", 2026, ROOT / "RouteK_B_BlindHardening/runs/Rev_Arm2_physics_gate_ST_s2026/weights/best.pt"),
    ]

    existing = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    done_keys = set(zip(existing["arm"], existing["seed"])) if len(existing) > 0 else set()
    rows = existing.to_dict("records") if len(existing) > 0 else []

    t_stage = time.time()
    for idx, (arm, seed, wpath) in enumerate(models, 1):
        if (arm, seed) in done_keys:
            print(f"  [{idx}/{len(models)}] SKIP cached: {arm} s{seed}", flush=True)
            continue
        assert wpath.exists(), f"Missing weight: {wpath}"
        preds_all, fps = predict_dir_streaming(wpath, PCB_TEST_IMG_DIR, stems, f"[{idx}/{len(models)}] {arm}_s{seed}")
        m = evaluate_unified_v2(gts_c4, gts_unm, preds_all, CORE4_DS_IDS, is_reverse=True)
        rows.append({"arm": arm, "seed": seed, **m, "fps_458": fps})
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        elapsed = time.time() - t_stage
        eta = elapsed / idx * (len(models) - idx)
        print(
            f"    -> P1={m['P1_mAP50']:.2f}% | P2_u={m['P2_unified_mAP50']:.2f}% | Prec={m['c50_TP_prec_pct']:.2f}% "
            f"| r_unm={m['c50_r_unm_pct']:.2f}% | bkg={m['c50_pure_bkg_pct']:.2f}% | empty_fp={m['c50_empty_fp']} | "
            f"elapsed={fmt_dur(elapsed)}, ETA={fmt_dur(eta)}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df["arm_cat"] = pd.Categorical(df["arm"], categories=["Rev_Arm0_Source", "Rev_Arm1_ConfST", "Rev_Arm2_PPG_ST"], ordered=True)
    df = df.sort_values(["arm_cat", "seed"]).drop(columns=["arm_cat"])
    df_sum = summarize_by_group(df, ["arm"], ["P1_mAP50", "P2_unified_mAP50", "P2_ioa50_mAP50", "AP50_SH", "AP50_SC", "AP50_OP", "AP50_MB", "c50_TP_prec_pct", "c50_r_unm_pct", "c50_pure_bkg_pct", "c50_empty_fp"])
    df_sum.to_csv(sum_csv, index=False)
    print("\n=== Official-AP Reverse Cross-Factory Summary ===", flush=True)
    print(df_sum.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["main_subgroups", "cross", "fewshot", "reverse", "all"], default="all")
    args = parser.parse_args()
    t0 = time.time()
    if args.stage in ("main_subgroups", "all"):
        stage_main_subgroups()
    if args.stage in ("cross", "all"):
        stage_cross()
    if args.stage in ("fewshot", "all"):
        stage_fewshot()
    if args.stage in ("reverse", "all"):
        stage_reverse()
    print(f"\n[{now_ts()}] ALL OFFICIAL-AP STAGES FINISHED in {fmt_dur(time.time() - t0)}", flush=True)


if __name__ == "__main__":
    main()
