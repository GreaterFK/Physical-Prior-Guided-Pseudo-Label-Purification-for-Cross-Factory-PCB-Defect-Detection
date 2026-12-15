"""Re-evaluate existing Faster R-CNN checkpoints with the shared Plan-A v2 evaluator.
No training. All metrics are percentages, except counts and parity differences (pp).
"""
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
ROOT = Path(os.environ.get("PPGST_ROOT", "."))
OUT = ROOT / "RouteK_B_FasterRCNN/metrics/frcnn_v2_official_ap"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    import numpy as np
    import pandas as pd
    import torch
    import torchvision
    import ultralytics
    if ultralytics.__version__ != "8.4.202":
        raise RuntimeError(f"Expected ultralytics 8.4.202, found {ultralytics.__version__}")
    fr_path = ROOT / "routeK_B_fasterrcnn_scripts/k_B_fasterrcnn_generalization.py"
    v2_path = ROOT / "routeK_B_step3_scripts/k_B_planA_v2_official_ap_audit.py"
    fr = load_module("frcnn_existing", fr_path)
    v2 = load_module("shared_v2", v2_path)
    arms = ["frcnn_Arm0_source_only", "frcnn_Arm1_matched_conf_ST", "frcnn_Arm2_physics_gate_ST"]
    jobs = []
    for seed in args.seeds:
        for arm in arms:
            run = f"frcnn_source_pcb_s{seed}" if arm == arms[0] else f"{arm}_s{seed}"
            weight = fr.RUNS_ROOT / run / "weights/best.pt"
            if not weight.is_file():
                raise FileNotFoundError(weight)
            jobs.append((seed, arm, weight))
    stems, gt, unm = v2.load_dataset_gt(v2.SEALED_IMG_DIR, v2.SEALED_LBL_DIR, v2.CORE4_DS_TO_PCB)
    if len(stems) != 2000 or len(set(stems)) != len(stems):
        raise RuntimeError(f"Expected 2000 unique sealed images, found {len(stems)}")
    # Bind caches to weights, evaluator, inference code and the exact input files.
    data_hash = hashlib.sha256()
    for stem in stems:
        label = v2.SEALED_LBL_DIR / f"{stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(label)
        data_hash.update(stem.encode())
        data_hash.update(label.read_bytes())
    for image in sorted(v2.SEALED_IMG_DIR.iterdir()):
        if image.stem in set(stems):
            data_hash.update(digest(image).encode())
    base = dict(protocol="frcnn_v2_nms060_conf0001", images=len(stems),
                data_sha256=data_hash.hexdigest(), frcnn_script_sha256=digest(fr_path),
                evaluator_sha256=digest(v2_path), torch=torch.__version__,
                torchvision=torchvision.__version__, ultralytics=ultralytics.__version__,
                conf=0.001, roi_box_nms=0.60, detections_per_image=300, image_size=640)
    print(json.dumps(base, indent=2), flush=True)
    print(f"Preflight OK: {len(jobs)} checkpoints; CUDA={torch.cuda.is_available()}", flush=True)
    if args.check_only:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    parity_rows = []
    for seed, arm, weight in jobs:
        signature = dict(base, weight_sha256=digest(weight), arm=arm, seed=seed)
        key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
        cache = OUT / f"pred_{arm}_s{seed}_{key}.npz"
        print(f"\n[{arm} s{seed}]", flush=True)
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as z:
                if z["stems"].tolist() != stems:
                    raise RuntimeError("Cached image order differs")
                packed, offsets = z["predictions"], z["offsets"]
                preds = [packed[offsets[i]:offsets[i + 1]] for i in range(len(stems))]
            print(f"Loaded cache: {cache.name}", flush=True)
        else:
            model = fr.build_frcnn_model(pretrained_coco=False).to(device)
            model.roi_heads.score_thresh = 0.001
            model.roi_heads.nms_thresh = 0.60
            model.roi_heads.detections_per_img = 300
            ckpt = torch.load(weight, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
            preds = fr.predict_dir_frcnn(model, v2.SEALED_IMG_DIR, stems,
                                        conf=0.001, batch=args.batch, tag=f"v2_{arm}_s{seed}")
            del ckpt, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            offsets = np.concatenate(([0], np.cumsum([len(p) for p in preds])))
            packed = np.concatenate(preds, axis=0)
            temp = cache.with_suffix(".tmp.npz")
            np.savez_compressed(temp, predictions=packed, offsets=offsets, stems=np.asarray(stems))
            temp.replace(cache)
            cache.with_suffix(".json").write_text(json.dumps(signature, indent=2), encoding="utf-8")
        metrics = v2.evaluate_unified_v2(gt, unm, preds, v2.CORE4_PCB_IDS)
        official, difference = v2.verify_ultralytics_parity(gt, preds, metrics["P1_mAP50_raw"])
        if difference > 0.0001:
            raise RuntimeError(f"AP parity failed: {difference} pp")
        rows.append(dict(arm=arm, seed=seed, **metrics))
        parity_rows.append(dict(arm=arm, seed=seed, official_P1=official, abs_diff_pp=difference))
        pd.DataFrame(rows).to_csv(OUT / "v2_frcnn_per_seed.csv", index=False)
        pd.DataFrame(parity_rows).to_csv(OUT / "v2_frcnn_ap_parity.csv", index=False)
        print(json.dumps(metrics, indent=2), flush=True)
    df = pd.DataFrame(rows)
    df.groupby("arm", sort=False).mean(numeric_only=True).drop(columns="seed").to_csv(OUT / "v2_frcnn_summary.csv")
    delta = df[df.arm == arms[2]].set_index("seed").select_dtypes("number") - df[df.arm == arms[1]].set_index("seed").select_dtypes("number")
    delta.to_csv(OUT / "v2_frcnn_arm2_minus_arm1.csv")
    (OUT / "protocol.json").write_text(json.dumps(base, indent=2), encoding="utf-8")
    print(f"\nDONE. Results: {OUT}", flush=True)


if __name__ == "__main__":
    main()
