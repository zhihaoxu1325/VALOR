"""Prepare a separate run directory using the existing rank files."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "no-finetune"
MODELS = {
    "ResNet-50": ("res", Path("."), ["resnet50.pth"]),
    "MobileNetV2": ("mob", Path("extra/mobile"), ["mobile.pth"]),
    "ArcFace": ("arc", Path("extra/face"), ["arc.onnx"]),
    "YOLOv4": ("yolo", Path("extra/yolo"), ["yolov4.cfg", "yolov4.weights"]),
}
METHODS = ["SVD", "ALDS-1g", "BSR-beam", "LCNN-C", "VALOR"]
ETAS = [4, 8, 16, 32, 64, 128, 256]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plans(out):
    """Group identical ranks within each model and method across vector lengths."""
    cfg = out / "config"
    rows = table(PILOT / "extra/all_models.csv")
    index = {(r["model"], r["method"], int(r["eta"])): r for r in rows}
    if len(rows) != 140 or len(index) != len(rows):
        raise ValueError("Expected 140 distinct pilot profiles")
    profiles, groups = [], {}
    for model, (key, subdir, _) in MODELS.items():
        for rel in ["data/manifest.csv", "config.json", "results/shapes.json"]:
            shutil.copyfile(PILOT / subdir / rel, cfg / (key + "_" + Path(rel).name))
        for method in METHODS:
            for eta in ETAS:
                row = index[model, method, eta]
                tag = method if method != "VALOR" else f"VALOR-{eta}"
                ranks = subdir / "results" / f"{tag}.ranks.json"
                onnx = subdir / "models" / f"{tag}.onnx"
                counts = subdir / "results/counts"
                h = digest(PILOT / ranks)
                if h != row["ranks_hash"] or row["artifact"] != tag:
                    raise ValueError(f"Unexpected pilot rank file {ranks}")
                identity = (model, method, h)
                if identity not in groups:
                    g = f"FT{len(groups) + 1:02d}"
                    groups[identity] = dict(group=g, model=model, method=method, etas=[],
                                            rank_file=str(ranks), reference_onnx=str(onnx),
                                            ranks_sha256=h)
                    shutil.copyfile(PILOT / ranks, cfg / f"{g}.json")
                entry = groups[identity]
                entry["etas"].append(str(eta))
                profiles.append(dict(
                    group=entry["group"], model=model, method=method, eta=eta,
                    search_seed=row["seed"], ranks=str(ranks), onnx=str(onnx),
                    counts=str(counts / f"{tag}_eta{eta}.csv"),
                    original_counts=str(counts / f"original_eta{eta}.csv"),
                    no_ft_metric=row["metric"], no_ft_n=row["n"],
                    no_ft_loss_pp=row["accuracy_loss_pp"],
                    no_ft_flop_reduction_pct=row["flop_reduction_pct"],
                    no_ft_kernel_instruction_reduction_pct=row["instruction_reduction_pct"],
                    no_ft_kernel_rvv_reduction_pct=row["rvv_reduction_pct"]))
    if len(groups) != 31:
        raise ValueError("Expected 31 rank assignments")
    for item in groups.values():
        item["etas"] = " | ".join(item["etas"])
    write_csv(cfg / "training_groups.csv", list(groups.values()))
    write_csv(cfg / "profile_map.csv", profiles)
    print(f"Verified {len(profiles)} profiles across {len(groups)} rank assignments.", flush=True)


def stage_assets(out):
    """Use the pilot's exported models and prepared splits as references."""
    import numpy as np
    root = Path(os.environ["VALOR_HOME"]).resolve()
    cfg = out / "config"
    base_hashes = json.loads((cfg / "bases.json").read_text())
    for key, subdir, files in MODELS.values():
        base = root / subdir
        if table(base / "data/manifest.csv") != table(cfg / f"{key}_manifest.csv"):
            raise ValueError(f"Unexpected split in {base}")
        for name in files:
            src = base / "models" / name
            if digest(src) != base_hashes[name]:
                raise ValueError(f"Unexpected weight or configuration {name}")
            shutil.copyfile(src, out / "original" / name)
        if key not in ("arc", "yolo"):
            continue
        x = np.load(base / "data/x.npy", mmap_mode="r")
        y = np.load(base / "data/y.npy")
        rows = table(cfg / f"{key}_manifest.csv")
        expected = [int(r["id" if key == "yolo" else "label"]) for r in rows]
        if not np.array_equal(y, expected):
            raise ValueError(f"Unexpected labels for {key}")
        images = np.empty(x.shape, dtype="uint8")
        scale, offset = (127.5, 127.5) if key == "arc" else (255.0, 0.0)
        for i in range(0, len(x), 32):
            v = x[i:i+32]
            images[i:i+32] = np.rint(v * scale + offset)
            restored = (images[i:i+32].astype("f") - offset) / scale
            if np.max(np.abs(restored - v)) >= 1e-6:
                raise ValueError(f"Unexpected pixels for {key}")
        np.savez_compressed(out / "datasets" / f"{key}_eval.npz", x=images, y=y)
        if key == "yolo":
            doc = json.loads((base / "data/instances_val2017.json").read_text())
            ids = set(expected)
            doc["images"] = [r for r in doc["images"] if r["id"] in ids]
            doc["annotations"] = [r for r in doc["annotations"] if r["image_id"] in ids]
            (cfg / "coco_eval.json").write_text(json.dumps(doc, separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New, separate run directory")
    parser.add_argument("--plans-only", action="store_true", help="Validate ranks without model assets")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.is_relative_to(HERE.parents[1]):
        parser.error("Choose a run directory outside the source checkout")
    if not args.plans_only:
        for key in ["VALOR_HOME", "FTCACHE", "CACHE_ROOT"]:
            if not os.environ.get(key) or not Path(os.environ[key]).is_absolute():
                parser.error(f"Set {key} to an absolute path")
        for name, env in [("im4.parquet", "FTCACHE"), ("coco.parquet", "FTCACHE"),
                          ("di.zip", "FTCACHE"), ("val.parquet", "CACHE_ROOT"),
                          ("annotations_trainval2017.zip", "CACHE_ROOT")]:
            src = Path(os.environ[env]) / "downloads" / name
            h = json.loads((HERE / "config/inputs.json").read_text())[name]["sha256"]
            if not src.is_file() or digest(src) != h:
                parser.error(f"Missing or mismatched input {src}")
    out.mkdir(parents=True, exist_ok=False)
    for subdir in ["datasets", "checks", "original", "results", "logs"]:
        (out / subdir).mkdir()
    for subdir in ["config", "code"]:
        shutil.copytree(HERE / subdir, out / subdir, ignore=shutil.ignore_patterns("__pycache__"))
    plans(out)
    if args.plans_only:
        return
    stage_assets(out)
    for script, *arguments in [("samples", "cls", "arc", "det"), ("val",), ("make_checks",)]:
        subprocess.run([sys.executable, "-B", f"code/{script}.py", *arguments], cwd=out, check=True)


if __name__ == "__main__":
    main()
