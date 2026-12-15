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
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

ROOT = Path(os.environ.get("PPGST_ROOT", "."))
FRCNN_ROOT = ROOT / "RouteK_B_FasterRCNN"
DATA_ROOT = FRCNN_ROOT / "data"
RUNS_ROOT = FRCNN_ROOT / "runs"
OUT_DIR = FRCNN_ROOT / "metrics" / "frcnn_generalization"
for d in [DATA_ROOT, RUNS_ROOT, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Exact same source & deduplicated target datasets used in YOLO11n / YOLOv8n / YOLO11s
PCB_FOLD1_ROOT = ROOT / "RouteK_V2" / "data" / "pcb_ind_batch_disjoint"
ABL_DATA_ROOT = ROOT / "RouteK_B_Ablation" / "data"
DSPCB_ORIG_LBL_TRAIN = ROOT / "DataSets-ABK" / "DsPCBSD+" / "Data_YOLO" / "labels" / "train"

PCB_CLASSES = [
    "mouse_bite", "missing_copper", "scratch", "spurious_copper",
    "copper_burr", "stain", "short", "open"
]
NUM_CLASSES = len(PCB_CLASSES) + 1  # 0=background, 1..8=PCB_CLASSES
CORE4_DS_TO_PCB = {0: 6, 2: 3, 3: 7, 4: 0}
CORE4_PCB_IDS = sorted(CORE4_DS_TO_PCB.values())  # [0, 3, 6, 7]

# Exact frozen Narrow Path 1 physics thresholds (ZERO retuning!)
CANDIDATE_CONF_THR = 0.50
FROZEN_MB_NEAR_HOLE_THR = 0.55
FROZEN_SC_ATTACH_LOG_THR = 4.50
FROZEN_SC_DE_AB_THR = 22.0

# Training params (GTX 1650 4GB + VS Code safe: FP32 peak ~1.88 GB, workers=0)
SRC_EPOCHS = 12
SRC_BATCH = 4
SRC_LR = 2e-4
ST_EPOCHS = 6
ST_BATCH = 4
ST_LR = 5e-5
PRED_BATCH = 4
IMGSZ = 640
REPLAY_SEED = 20261128
ST_ARMS = ["frcnn_Arm1_matched_conf_ST", "frcnn_Arm2_physics_gate_ST"]


def now_ts() -> str:
    return time.strftime("%H:%M:%S")


def fmt_dur(sec: float) -> str:
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h > 0 else f"{m}m{s:02d}s"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    """Exact same 1500 PCB-IND source replay stems (1000 Core4-pos + 500 non-Core4) used in YOLO11n/v8n/11s."""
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


def completed_epochs(run_dir: Path) -> int:
    res = run_dir / "results.csv"
    if not res.exists():
        return 0
    lines = [l for l in res.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    return max(0, len(lines) - 1)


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


# ---------------- EXACT FROZEN PHYSICS MAPS (BIT-FOR-BIT IDENTICAL TO YOLO11n) ----------------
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


# ---------------- FASTER R-CNN MODEL & DATASET ----------------
def build_frcnn_model(pretrained_coco: bool = False):
    if pretrained_coco:
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
            min_size=IMGSZ,
            max_size=IMGSZ,
            box_score_thresh=0.001,
            box_detections_per_img=300,
        )
    else:
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=None,
            weights_backbone=None,
            min_size=IMGSZ,
            max_size=IMGSZ,
            box_score_thresh=0.001,
            box_detections_per_img=300,
        )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    return model


class YoloDetDataset(Dataset):
    def __init__(self, img_dir: Path, lbl_dir: Path = None, hflip_prob: float = 0.0):
        self.imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        self.lbl_dir = lbl_dir
        self.hflip_prob = hflip_prob

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img_p = self.imgs[idx]
        im_bgr = cv2.imread(str(img_p))
        if im_bgr is None:
            raise RuntimeError(f"Failed to read image: {img_p}")
        H, W = im_bgr.shape[:2]
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)

        boxes = []
        labels = []
        if self.lbl_dir is not None:
            for c, cx, cy, w, h in read_yolo_labels(self.lbl_dir / f"{img_p.stem}.txt"):
                x1 = max(0.0, min(float(W), (cx - w / 2.0) * W))
                y1 = max(0.0, min(float(H), (cy - h / 2.0) * H))
                x2 = max(0.0, min(float(W), (cx + w / 2.0) * W))
                y2 = max(0.0, min(float(H), (cy + h / 2.0) * H))
                if (x2 - x1) >= 1.0 and (y2 - y1) >= 1.0:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(c + 1)  # 0=background, 1..8=PCB_CLASSES

        if self.hflip_prob > 0.0 and random.random() < self.hflip_prob:
            im_rgb = np.ascontiguousarray(im_rgb[:, ::-1, :])
            for b in boxes:
                old_x1, old_x2 = b[0], b[2]
                b[0] = float(W) - old_x2
                b[2] = float(W) - old_x1

        img_t = torch.from_numpy(im_rgb).permute(2, 0, 1).float().div_(255.0)
        if len(boxes) > 0:
            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "labels": torch.tensor(labels, dtype=torch.int64),
                "stem": img_p.stem,
            }
        else:
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "stem": img_p.stem,
            }
        return img_t, target


def collate_fn(batch):
    return tuple(zip(*batch))


@torch.no_grad()
def predict_dir_frcnn(model: torch.nn.Module, img_dir: Path, expected_stems: list, conf: float = 0.001, batch: int = 4, tag: str = "Infer"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    ds = YoloDetDataset(img_dir, lbl_dir=None, hflip_prob=0.0)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0, collate_fn=collate_fn)
    by_stem = {}
    total_n = max(len(ds), 1)
    done = 0
    t_start = time.time()
    t_last = t_start

    for imgs, targets in loader:
        imgs_dev = [im.to(device) for im in imgs]
        outputs = model(imgs_dev)
        for out, tgt in zip(outputs, targets):
            st = tgt["stem"]
            scores = out["scores"].detach().cpu().numpy()
            keep = scores >= conf
            if not np.any(keep):
                by_stem[st] = np.zeros((0, 6), dtype=np.float32)
            else:
                cls = (out["labels"].detach().cpu().numpy()[keep] - 1).reshape(-1, 1)
                cf = scores[keep].reshape(-1, 1)
                xyxy = out["boxes"].detach().cpu().numpy()[keep]
                by_stem[st] = np.hstack([cls, cf, xyxy]).astype(np.float32)
            done += 1

        now = time.time()
        if done % 500 == 0 or (now - t_last) >= 60.0 or done == total_n:
            el = now - t_start
            eta = el * (total_n - done) / max(done, 1)
            print(f"  [TIME {now_ts()}] {tag} {done}/{total_n} ({100.0 * done / total_n:.1f}%) | elapsed={fmt_dur(el)} | ETA={fmt_dur(eta)}", flush=True)
            t_last = now
        if done % 1000 == 0:
            gc.collect()

    return [by_stem.get(st, np.zeros((0, 6), dtype=np.float32)) for st in expected_stems]


def evaluate_pcb_val_core4(model: torch.nn.Module) -> float:
    """Quick Core-4 mAP50 on PCB-IND val (462 imgs) for checkpoint selection."""
    val_img_dir = PCB_FOLD1_ROOT / "images" / "val"
    val_lbl_dir = PCB_FOLD1_ROOT / "labels" / "val"
    imgs = sorted([p for p in val_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    stems = [p.stem for p in imgs]
    gts = []
    for p in imgs:
        im = cv2.imread(str(p))
        H, W = im.shape[:2]
        rows = []
        for c, cx, cy, w, h in read_yolo_labels(val_lbl_dir / f"{p.stem}.txt"):
            if c in CORE4_PCB_IDS:
                rows.append([c, (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
        gts.append(np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32))

    preds = predict_dir_frcnn(model, val_img_dir, stems, conf=0.001, batch=PRED_BATCH, tag="Val")
    sc_map = {c: [] for c in CORE4_PCB_IDS}
    tp_map = {c: [] for c in CORE4_PCB_IDS}
    ngt = {c: 0 for c in CORE4_PCB_IDS}
    for gm, pr in zip(gts, preds):
        for c in CORE4_PCB_IDS:
            gc_b = gm[gm[:, 0] == c]
            pc = pr[pr[:, 0] == c] if len(pr) > 0 else np.zeros((0, 6), dtype=np.float32)
            ngt[c] += len(gc_b)
            if len(pc) == 0:
                continue
            pc = pc[np.argsort(-pc[:, 1])]
            matched = np.zeros(len(gc_b), dtype=bool)
            ig = box_iou_matrix(pc[:, 2:6], gc_b[:, 1:5]) if len(gc_b) > 0 else np.zeros((len(pc), 0))
            for i in range(len(pc)):
                hit = False
                if len(gc_b) > 0:
                    j = int(np.argmax(ig[i]))
                    if ig[i, j] >= 0.50 and not matched[j]:
                        matched[j] = True
                        hit = True
                sc_map[c].append(float(pc[i, 1]))
                tp_map[c].append(1 if hit else 0)

    aps = []
    for c in CORE4_PCB_IDS:
        ng = ngt[c]
        if ng == 0 or len(sc_map[c]) == 0:
            aps.append(0.0)
            continue
        ord_ = np.argsort(-np.asarray(sc_map[c]))
        tp_a = np.asarray(tp_map[c])[ord_]
        fp_a = 1 - tp_a
        ct, cf = np.cumsum(tp_a), np.cumsum(fp_a)
        aps.append(compute_ap_voc(ct / max(ng, 1), ct / np.maximum(ct + cf, 1e-9)))
    return float(np.mean(aps))


def run_training_loop(
    run_name: str,
    train_img_dir: Path,
    train_lbl_dir: Path,
    total_epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    init_weight: Path = None,
    pretrained_coco: bool = False,
):
    run_dir = RUNS_ROOT / run_name
    w_dir = run_dir / "weights"
    w_dir.mkdir(parents=True, exist_ok=True)
    best_pt = w_dir / "best.pt"
    last_pt = w_dir / "last.pt"
    res_csv = run_dir / "results.csv"

    done_ep = completed_epochs(run_dir)
    if best_pt.exists() and done_ep >= total_epochs:
        print(f"[TRAIN] {run_name} already completed ({done_ep}/{total_epochs} epochs) at {best_pt}. Skipping.")
        return

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if last_pt.exists() and 0 < done_ep < total_epochs:
        print(f"[TRAIN] Resuming {run_name} from {last_pt} (completed={done_ep}/{total_epochs})", flush=True)
        model = build_frcnn_model(pretrained_coco=False).to(device)
        ckpt = torch.load(last_pt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=lr * 0.05)
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_map50 = float(ckpt.get("best_map50", -1.0))
    else:
        print(f"[TRAIN] Starting {run_name} (epochs={total_epochs}, batch={batch_size}, lr={lr}, workers=0, FP32)", flush=True)
        model = build_frcnn_model(pretrained_coco=pretrained_coco).to(device)
        if init_weight is not None:
            ckpt = torch.load(init_weight, map_location=device, weights_only=False)
            state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            model.load_state_dict(state)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=lr * 0.05)
        start_epoch = 1
        best_map50 = -1.0
        res_csv.write_text("epoch,train_loss,val_core4_mAP50,epoch_sec\n", encoding="utf-8")

    ds = YoloDetDataset(train_img_dir, train_lbl_dir, hflip_prob=0.5)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
    n_batches = max(len(loader), 1)
    warmup_steps = min(200, n_batches) if (init_weight is None and start_epoch == 1) else 0
    global_step = (start_epoch - 1) * n_batches

    t_all = time.time()
    for ep in range(start_epoch, total_epochs + 1):
        t_ep = time.time()
        t_last = t_ep
        model.train()
        loss_sum = 0.0
        valid_steps = 0

        for b_idx, (imgs, targets) in enumerate(loader, start=1):
            global_step += 1
            if warmup_steps > 0 and global_step <= warmup_steps:
                scale = float(global_step) / float(warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * scale

            imgs_dev = [im.to(device) for im in imgs]
            tgts_dev = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in targets]

            optimizer.zero_grad(set_to_none=True)
            loss_dict = model(imgs_dev, tgts_dev)
            loss = sum(loss_dict.values())
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()
                loss_sum += float(loss.item())
                valid_steps += 1
            else:
                print(f"  [WARN] Non-finite loss at ep={ep} batch={b_idx}, skipping step.", flush=True)

            now = time.time()
            if b_idx % 200 == 0 or (now - t_last) >= 60.0 or b_idx == n_batches:
                el_ep = now - t_ep
                eta_ep = el_ep * (n_batches - b_idx) / max(b_idx, 1)
                avg_l = loss_sum / max(valid_steps, 1)
                print(f"  [TIME {now_ts()}] {run_name} Ep {ep}/{total_epochs} batch {b_idx}/{n_batches} ({100.0*b_idx/n_batches:.1f}%) | loss={avg_l:.4f} | ep_el={fmt_dur(el_ep)} | ep_ETA={fmt_dur(eta_ep)}", flush=True)
                t_last = now
            if b_idx % 200 == 0:
                gc.collect()

        scheduler.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

        val_map = evaluate_pcb_val_core4(model)
        avg_loss = loss_sum / max(valid_steps, 1)
        ep_sec = time.time() - t_ep
        total_el = time.time() - t_all
        done_now = ep - start_epoch + 1
        rem_ep = total_epochs - ep
        eta_all = (total_el / max(done_now, 1)) * rem_ep

        is_best = val_map >= best_map50
        if is_best:
            best_map50 = val_map
            torch.save({"epoch": ep, "model": model.state_dict(), "val_map50": val_map}, best_pt)
        torch.save(
            {
                "epoch": ep,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_map50": best_map50,
            },
            last_pt,
        )
        with res_csv.open("a", encoding="utf-8") as f:
            f.write(f"{ep},{avg_loss:.5f},{val_map:.4f},{ep_sec:.1f}\n")

        print(
            f"  [TIME {now_ts()}] {run_name} Epoch {ep}/{total_epochs} DONE | loss={avg_loss:.4f} | "
            f"val_c4_mAP50={val_map:.4f} (best={best_map50:.4f}) | ep={fmt_dur(ep_sec)} | "
            f"elapsed={fmt_dur(total_el)} | ETA={fmt_dur(eta_all)}",
            flush=True,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

    del model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------- STAGES ----------------
def stage_train_source(seed: int):
    run_training_loop(
        run_name=f"frcnn_source_pcb_s{seed}",
        train_img_dir=PCB_FOLD1_ROOT / "images" / "train_pool",
        train_lbl_dir=PCB_FOLD1_ROOT / "labels" / "train_pool",
        total_epochs=SRC_EPOCHS,
        batch_size=SRC_BATCH,
        lr=SRC_LR,
        seed=seed,
        init_weight=None,
        pretrained_coco=True,
    )


def build_st_dataset(arm_name: str, seed: int, kept_by_stem: dict, target_img_map: dict, replay_stems: set):
    ds_root = DATA_ROOT / f"st_{arm_name}_s{seed}"
    tr_img = ds_root / "images" / "train"
    tr_lbl = ds_root / "labels" / "train"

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

    print(f"[PREP] {arm_name}_s{seed}: src_replay={n_src}, tgt_imgs={n_tgt_imgs}, tgt_boxes={n_tgt_boxes}", flush=True)


def audit_pseudo_list(seed: int, set_name: str, clist: list, target_img_map: dict, total_target_imgs: int, base_tp_n: int = None):
    by_stem = {}
    for _, st, pcls, x1, y1, x2, y2, _ in clist:
        by_stem.setdefault(st, []).append((pcls, x1, y1, x2, y2))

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
        pb = np.asarray([[b[1], b[2], b[3], b[4]] for b in boxes], dtype=np.float32)
        im_ = box_iou_matrix(pb, gm[:, 1:5]) if len(gm) > 0 else np.zeros((len(pb), 0))
        iu_ = box_iou_matrix(pb, gu[:, 1:5]) if len(gu) > 0 else np.zeros((len(pb), 0))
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
    denom_tp = base_tp_n if base_tp_n is not None else tp_n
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
    src_weight = RUNS_ROOT / f"frcnn_source_pcb_s{seed}" / "weights" / "best.pt"
    if not src_weight.exists():
        raise FileNotFoundError(f"Missing Faster R-CNN source weight: {src_weight}")

    audit_csv = OUT_DIR / f"frcnn_pseudo_audit_s{seed}.csv"
    if audit_csv.exists() and all((DATA_ROOT / f"st_{arm}_s{seed}" / "images" / "train").exists() for arm in ST_ARMS):
        print(f"[PREP_ST] Faster R-CNN ST datasets & audit for seed={seed} already exist. Skipping.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_frcnn_model(pretrained_coco=False).to(device)
    ckpt = torch.load(src_weight, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)

    tgt_img_dir = ABL_DATA_ROOT / "dspcb_target_adapt_unlabeled" / "images"
    tgt_imgs = sorted([p for p in tgt_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    tgt_stems = [p.stem for p in tgt_imgs]
    tgt_img_map = {p.stem: p for p in tgt_imgs}

    print(f"[PREP_ST] Faster R-CNN inference on DsPCBSD+ target_adapt ({len(tgt_imgs)} imgs) ...", flush=True)
    preds = predict_dir_frcnn(model, tgt_img_dir, tgt_stems, conf=CANDIDATE_CONF_THR, batch=PRED_BATCH, tag=f"FRCNN_s{seed}_Adapt")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    all_cands = []
    t_phys = time.time()
    t_phys_last = t_phys
    n_tot_tgt = max(len(tgt_stems), 1)
    for idx, (st, pr) in enumerate(zip(tgt_stems, preds)):
        done = idx + 1
        now = time.time()
        if done % 1000 == 0 or (now - t_phys_last) >= 60.0 or done == n_tot_tgt:
            el = now - t_phys
            eta = el * (n_tot_tgt - done) / max(done, 1)
            print(f"  [TIME {now_ts()}] PhysicsGate {done}/{n_tot_tgt} ({100.0 * done / n_tot_tgt:.1f}%) | elapsed={fmt_dur(el)} | ETA={fmt_dur(eta)}", flush=True)
            t_phys_last = now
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
        if (idx + 1) % 500 == 0:
            gc.collect()

    arm2_list = [c for c in all_cands if not c[7]]
    k_budget = len(arm2_list)
    arm1_list = sorted(all_cands, key=lambda x: -x[0])[:k_budget]

    r0 = audit_pseudo_list(seed, "0_base_c050", all_cands, tgt_img_map, len(tgt_imgs))
    r1 = audit_pseudo_list(seed, "1_matched_conf", arm1_list, tgt_img_map, len(tgt_imgs), base_tp_n=r0["pseudo_TP_n"])
    r2 = audit_pseudo_list(seed, "2_physics_gate", arm2_list, tgt_img_map, len(tgt_imgs), base_tp_n=r0["pseudo_TP_n"])
    pd.DataFrame([r0, r1, r2]).to_csv(audit_csv, index=False)
    print(
        f"[AUDIT] FRCNN s{seed} K={k_budget} | matched_conf contam={r1['target_contam_rate_pct']}% TP_prec={r1['pseudo_TP_prec_pct']}% | "
        f"physics_gate contam={r2['target_contam_rate_pct']}% TP_prec={r2['pseudo_TP_prec_pct']}%",
        flush=True,
    )

    def group_by_stem(clist):
        d = {}
        for _, st, pcls, x1, y1, x2, y2, _ in clist:
            d.setdefault(st, []).append((pcls, x1, y1, x2, y2))
        return d

    replay_stems = get_deterministic_source_replay_stems()
    build_st_dataset("frcnn_Arm1_matched_conf_ST", seed, group_by_stem(arm1_list), tgt_img_map, replay_stems)
    build_st_dataset("frcnn_Arm2_physics_gate_ST", seed, group_by_stem(arm2_list), tgt_img_map, replay_stems)


def stage_train_st(seed: int, arm: str):
    src_weight = RUNS_ROOT / f"frcnn_source_pcb_s{seed}" / "weights" / "best.pt"
    ds_root = DATA_ROOT / f"st_{arm}_s{seed}"
    if not src_weight.exists() or not (ds_root / "images" / "train").exists():
        raise FileNotFoundError(f"Missing weight or dataset: {src_weight}, {ds_root}")
    run_training_loop(
        run_name=f"{arm}_s{seed}",
        train_img_dir=ds_root / "images" / "train",
        train_lbl_dir=ds_root / "labels" / "train",
        total_epochs=ST_EPOCHS,
        batch_size=ST_BATCH,
        lr=ST_LR,
        seed=seed,
        init_weight=src_weight,
        pretrained_coco=False,
    )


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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = [
        ("dev_diag", ABL_DATA_ROOT / "dspcb_dev_diag"),
        ("target_confirm_SEALED", ABL_DATA_ROOT / "dspcb_target_confirm_SEALED"),
    ]
    rows = []
    for split_name, split_dir in splits:
        img_dir, stems, gts_c4, gts_unm = load_dspcb_eval_set(split_dir)
        for seed in seeds:
            arm_weights = [
                ("frcnn_Arm0_source_only", RUNS_ROOT / f"frcnn_source_pcb_s{seed}" / "weights" / "best.pt"),
                ("frcnn_Arm1_matched_conf_ST", RUNS_ROOT / f"frcnn_Arm1_matched_conf_ST_s{seed}" / "weights" / "best.pt"),
                ("frcnn_Arm2_physics_gate_ST", RUNS_ROOT / f"frcnn_Arm2_physics_gate_ST_s{seed}" / "weights" / "best.pt"),
            ]
            for arm_name, wpath in arm_weights:
                if not wpath.exists():
                    raise FileNotFoundError(f"Missing weight: {wpath}")
                print(f"[EVAL] {split_name} | {arm_name} | s{seed} ...", flush=True)
                model = build_frcnn_model(pretrained_coco=False).to(device)
                ckpt = torch.load(wpath, map_location=device, weights_only=False)
                model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
                preds = predict_dir_frcnn(model, img_dir, stems, conf=0.001, batch=PRED_BATCH, tag=f"{split_name}_{arm_name}_s{seed}")
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                res = evaluate_core4_dspcb(gts_c4, gts_unm, preds)
                rows.append({"split": split_name, "arm": arm_name, "seed": seed, **res})
                print(
                    f"  P1={res['P1_mAP50']} P2={res['P2_mAP50']} MB={res['AP50_mouse_bite']} "
                    f"SC={res['AP50_spurious_copper']} contam@0.50={res['c50_target_contam_rate_pct']}%",
                    flush=True,
                )

    df_all = pd.DataFrame(rows)
    df_all.to_csv(OUT_DIR / "frcnn_results_per_seed.csv", index=False)

    df_seal = df_all[df_all["split"] == "target_confirm_SEALED"]
    num_cols = [
        "P1_mAP50", "P2_mAP50", "AP50_mouse_bite", "AP50_spurious_copper",
        "AP50_short", "AP50_open", "Rec_c025", "c50_TP_prec_pct",
        "c50_SP_BMFO_to_SC_rate_pct", "c50_HB_to_MB_rate_pct", "c50_target_contam_rate_pct",
    ]
    arm_order = ["frcnn_Arm0_source_only", "frcnn_Arm1_matched_conf_ST", "frcnn_Arm2_physics_gate_ST"]
    df_sum = df_seal.groupby("arm", as_index=False)[num_cols].mean()
    df_sum["arm"] = pd.Categorical(df_sum["arm"], categories=arm_order, ordered=True)
    df_sum = df_sum.sort_values("arm").round(4)
    df_sum.to_csv(OUT_DIR / "frcnn_results_summary.csv", index=False)
    print(f"\n[EVAL] Saved Faster R-CNN results (seeds={seeds}) to {OUT_DIR}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["train_source", "prep_st", "train_st", "eval"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--arm", type=str, default="frcnn_Arm1_matched_conf_ST")
    args = parser.parse_args()

    t_stage = time.time()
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
    print(f"[STAGE END   {now_ts()}] stage={args.stage} total_elapsed={fmt_dur(time.time() - t_stage)}", flush=True)


if __name__ == "__main__":
    main()
