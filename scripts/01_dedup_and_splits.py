import os
import json
import time
import shutil
import random
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("PPGST_ROOT", "."))
EXP_ROOT = ROOT / "RouteK_B_CrossFactory"
DATA_ROOT = EXP_ROOT / "data"
CFG_ROOT = EXP_ROOT / "configs"
NOTE_ROOT = EXP_ROOT / "notes"
METRIC_ROOT = EXP_ROOT / "metrics"
for d in [DATA_ROOT, CFG_ROOT, NOTE_ROOT, METRIC_ROOT]:
    d.mkdir(parents=True, exist_ok=True)

MANIFEST_CSV = ROOT / "RouteK_V2" / "notes" / "dspcbsd_audit" / "dspcbsd_image_manifest_v2.csv"
DSPCB_ROOT = ROOT / "DataSets-ABK" / "DsPCBSD+" / "Data_YOLO"
PCB_FOLD1_ROOT = ROOT / "RouteK_V2" / "data" / "pcb_ind_batch_disjoint"

# Frozen Core-4 canonical IDs (0..3):
#   0: mouse_bite       (PCB-IND 0, DsPCBSD+ 4:MB)
#   1: spurious_copper  (PCB-IND 3, DsPCBSD+ 2:SC)
#   2: short            (PCB-IND 6, DsPCBSD+ 0:SH)
#   3: open             (PCB-IND 7, DsPCBSD+ 3:OP)
CORE4_NAMES = ["mouse_bite", "spurious_copper", "short", "open"]
PCB8_TO_CORE4 = {0: 0, 3: 1, 6: 2, 7: 3}
DSPCB9_TO_CORE4 = {4: 0, 2: 1, 0: 2, 3: 3}

DHASH_HAMMING_THR = 4
SPLIT_SEED = 20261128
CONFIRM_TARGET_N = 2000


def safe_hardlink(src: Path, dst: Path):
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
            out.append((int(float(parts[0])), parts[1], parts[2], parts[3], parts[4]))
    return out


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def build_dhash_components(hex_list, max_hamming=4):
    """Exact connected components for 64-bit dHash with Hamming distance <= max_hamming."""
    n = len(hex_list)
    arr = np.array([int(h, 16) for h in hex_list], dtype=np.uint64)
    # Precompute byte popcount lookup table
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    uf = UnionFind(n)
    n_edges = 0

    # Blockwise vectorized XOR + popcount (fast for n=10259, ~2s)
    block = 512
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        a_blk = arr[i0:i1, None]  # (B, 1)
        xors = np.bitwise_xor(a_blk, arr[None, i0:])  # (B, n - i0)
        # View uint64 as 8 uint8 bytes and sum popcounts
        x_bytes = xors.view(np.uint8).reshape(i1 - i0, n - i0, 8)
        dists = pop_lut[x_bytes].sum(axis=2)
        bi, bj = np.where(dists <= max_hamming)
        for u_loc, v_loc in zip(bi, bj):
            u = i0 + int(u_loc)
            v = i0 + int(v_loc)
            if v > u:
                uf.union(u, v)
                n_edges += 1

    comps = defaultdict(list)
    for i in range(n):
        comps[uf.find(i)].append(i)
    return list(comps.values()), n_edges


def build_dspcb_dedup_splits():
    print("=== Step 1A: Building deduplicated DsPCBSD+ splits (dHash <= 4 connected components) ===")
    df = pd.read_csv(MANIFEST_CSV)
    print(f"Loaded manifest: {len(df)} images (train={(df['split']=='train').sum()}, val={(df['split']=='val').sum()})")

    t0 = time.time()
    comps, n_edges = build_dhash_components(df["dhash_hex"].tolist(), max_hamming=DHASH_HAMMING_THR)
    print(f"Built {len(comps)} connected components ({n_edges} near-dup edges <= {DHASH_HAMMING_THR}) in {time.time() - t0:.2f}s")

    # Classify each component
    dev_idxs = []
    excluded_train_near_dev = []
    clean_train_comps = []

    splits_arr = df["split"].to_numpy()
    for comp in comps:
        has_val = any(splits_arr[i] == "val" for i in comp)
        if has_val:
            for i in comp:
                if splits_arr[i] == "val":
                    dev_idxs.append(i)
                else:
                    excluded_train_near_dev.append(i)
        else:
            clean_train_comps.append(comp)

    print(f"  dev_diag_set (DsPCBSD+ val): {len(dev_idxs)} imgs")
    print(f"  excluded train imgs (dHash<=4 near-dup with dev_diag): {len(excluded_train_near_dev)} imgs")
    print(f"  clean train components: {len(clean_train_comps)} comps ({sum(len(c) for c in clean_train_comps)} imgs)")

    # Count Core-4 presence per clean train component for balanced stratification
    stems = df["stem"].tolist()
    comp_core4_counts = []
    for comp in clean_train_comps:
        cnt = Counter()
        for i in comp:
            lbl_p = DSPCB_ROOT / "labels" / "train" / f"{stems[i]}.txt"
            for c, *_ in read_yolo_labels(lbl_p):
                if c in DSPCB9_TO_CORE4:
                    cnt[DSPCB9_TO_CORE4[c]] += 1
        comp_core4_counts.append(cnt)

    # Shuffle clean train components deterministically and pick ~CONFIRM_TARGET_N images for SEALED target_confirm_test
    rng = random.Random(SPLIT_SEED)
    order = list(range(len(clean_train_comps)))
    rng.shuffle(order)

    confirm_idxs = []
    adapt_idxs = []
    for ci in order:
        if len(confirm_idxs) < CONFIRM_TARGET_N:
            confirm_idxs.extend(clean_train_comps[ci])
        else:
            adapt_idxs.extend(clean_train_comps[ci])

    # Verify ZERO dHash<=4 overlap across dev_diag, target_adapt, target_confirm_SEALED
    arr = np.array([int(h, 16) for h in df["dhash_hex"].tolist()], dtype=np.uint64)
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def check_zero_overlap(idxs_a, idxs_b, label):
        a = arr[idxs_a]
        b = arr[idxs_b]
        n_bad = 0
        for i0 in range(0, len(a), 256):
            x = np.bitwise_xor(a[i0:i0 + 256, None], b[None, :])
            d = pop_lut[x.view(np.uint8).reshape(x.shape[0], x.shape[1], 8)].sum(axis=2)
            n_bad += int((d <= DHASH_HAMMING_THR).sum())
        assert n_bad == 0, f"Leakage detected in {label}: {n_bad} pairs!"
        print(f"  [VERIFIED] {label}: 0 near-duplicate pairs (dHash <= {DHASH_HAMMING_THR})")

    check_zero_overlap(dev_idxs, adapt_idxs, "dev_diag vs target_adapt")
    check_zero_overlap(dev_idxs, confirm_idxs, "dev_diag vs target_confirm_SEALED")
    check_zero_overlap(adapt_idxs, confirm_idxs, "target_adapt vs target_confirm_SEALED")

    # Assign roles and save manifest
    role_map = {}
    for i in dev_idxs:
        role_map[i] = "dev_diag"
    for i in excluded_train_near_dev:
        role_map[i] = "excluded_near_dup_with_dev"
    for i in adapt_idxs:
        role_map[i] = "target_adapt_unlabeled"
    for i in confirm_idxs:
        role_map[i] = "target_confirm_SEALED"

    df["routeK_B_role"] = [role_map[i] for i in range(len(df))]
    df.to_csv(NOTE_ROOT / "dspcb_dedup_split_manifest.csv", index=False)

    # Create hard-linked directories (target_adapt gets images ONLY so labels are never touched)
    role_stats = {}
    for role, idxs, copy_labels in [
        ("dev_diag", dev_idxs, True),
        ("target_adapt_unlabeled", adapt_idxs, False),
        ("target_confirm_SEALED", confirm_idxs, True),
    ]:
        out_img_dir = DATA_ROOT / f"dspcb_{role}" / "images"
        out_lbl_dir = DATA_ROOT / f"dspcb_{role}" / "labels"
        cls_cnt = Counter()
        for i in idxs:
            st = stems[i]
            orig_sp = splits_arr[i]
            src_im = DSPCB_ROOT / "images" / orig_sp / f"{st}.jpg"
            if not src_im.exists():
                src_im = DSPCB_ROOT / "images" / orig_sp / f"{st}.png"
            safe_hardlink(src_im, out_img_dir / src_im.name)
            src_lb = DSPCB_ROOT / "labels" / orig_sp / f"{st}.txt"
            lbls = read_yolo_labels(src_lb)
            for c, *_ in lbls:
                cls_cnt[c] += 1
            if copy_labels and src_lb.exists():
                safe_hardlink(src_lb, out_lbl_dir / src_lb.name)
        role_stats[role] = {
            "n_images": len(idxs),
            "total_boxes": sum(cls_cnt.values()),
            "core4_boxes": {CORE4_NAMES[DSPCB9_TO_CORE4[k]]: cls_cnt[k] for k in sorted(DSPCB9_TO_CORE4.keys())},
            "unmapped_boxes": sum(v for k, v in cls_cnt.items() if k not in DSPCB9_TO_CORE4),
        }
        print(f"  Built dspcb_{role}: {role_stats[role]}")

    return role_stats, len(excluded_train_near_dev)


def build_pcb_ind_core4_source():
    print("\n=== Step 1B: Building PCB-IND Core-4 source dataset (Fold 1 p1-disjoint) ===")
    out_root = DATA_ROOT / "pcb_ind_core4"
    stats = {}
    for sp in ["train_pool", "val", "test"]:
        src_img_dir = PCB_FOLD1_ROOT / "images" / sp
        src_lbl_dir = PCB_FOLD1_ROOT / "labels" / sp
        dst_img_dir = out_root / "images" / sp
        dst_lbl_dir = out_root / "labels" / sp
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        n_imgs = 0
        n_pos_imgs = 0
        cls_cnt = Counter()
        for p in sorted(src_img_dir.iterdir()):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            n_imgs += 1
            safe_hardlink(p, dst_img_dir / p.name)
            lbls = read_yolo_labels(src_lbl_dir / f"{p.stem}.txt")
            new_lines = []
            for c, cx, cy, w, h in lbls:
                if c in PCB8_TO_CORE4:
                    nc = PCB8_TO_CORE4[c]
                    cls_cnt[nc] += 1
                    new_lines.append(f"{nc} {cx} {cy} {w} {h}")
            if new_lines:
                n_pos_imgs += 1
            (dst_lbl_dir / f"{p.stem}.txt").write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")

        stats[sp] = {
            "n_images": n_imgs,
            "core4_pos_images": n_pos_imgs,
            "hard_neg_or_non_core4_images": n_imgs - n_pos_imgs,
            "core4_boxes": {CORE4_NAMES[k]: cls_cnt[k] for k in range(4)},
        }
        print(f"  PCB-IND Core-4 {sp}: {stats[sp]}")

    # Write YOLO data.yaml for Core-4 source training
    yaml_text = (
        f"path: {out_root.as_posix()}\n"
        f"train: images/train_pool\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"nc: 4\n"
        f"names:\n"
        f"  0: mouse_bite\n"
        f"  1: spurious_copper\n"
        f"  2: short\n"
        f"  3: open\n"
    )
    (CFG_ROOT / "pcb_ind_core4.yaml").write_text(yaml_text, encoding="utf-8")
    return stats


def main():
    dspcb_stats, n_excl = build_dspcb_dedup_splits()
    pcb_stats = build_pcb_ind_core4_source()

    protocol = {
        "created_date": "2026-11-28",
        "scope": "Cross-Factory Partial-Overlap PCB Defect Detection (Shared Core-4 Detection & Unmapped-Defect Misidentification Control)",
        "frozen_core4_mapping": {
            "0_mouse_bite": {"pcb_ind_id": 0, "dspcbsd_id": 4, "dspcbsd_code": "MB"},
            "1_spurious_copper": {"pcb_ind_id": 3, "dspcbsd_id": 2, "dspcbsd_code": "SC"},
            "2_short": {"pcb_ind_id": 6, "dspcbsd_id": 0, "dspcbsd_code": "SH"},
            "3_open": {"pcb_ind_id": 7, "dspcbsd_id": 3, "dspcbsd_code": "OP"},
        },
        "excluded_classes": {
            "pcb_ind": ["1:missing_copper", "2:scratch", "4:copper_burr", "5:stain"],
            "dspcbsd": ["1:SP_Spur", "5:HB_HoleBreakout", "6:CS_ConductorScratch", "7:CFO", "8:BMFO"],
        },
        "dedup_rule": f"dHash 64-bit Hamming distance <= {DHASH_HAMMING_THR} connected components strictly disjoint across dev_diag, target_adapt_unlabeled, and target_confirm_SEALED",
        "excluded_train_near_dup_with_dev_n": n_excl,
        "dspcb_splits": dspcb_stats,
        "pcb_ind_core4_splits": pcb_stats,
        "confirm_seal_policy": "target_confirm_SEALED MUST NOT be evaluated during development or hyperparameter selection; evaluate ONCE after all baselines and proposed methods are frozen.",
    }
    (NOTE_ROOT / "routeK_B_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved protocol to {NOTE_ROOT / 'routeK_B_protocol.json'}")


if __name__ == "__main__":
    main()
