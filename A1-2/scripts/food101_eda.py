"""Profile a reproducible, stratified sample of Food-101 images."""

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from validate_manifest import valid_image_path


SPLITS = ("train", "validation", "test")


def select_sample(manifest, per_group, seed):
    groups = defaultdict(list)
    seen = set()
    with manifest.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not {"image_path", "class_name", "split"} <= set(reader.fieldnames or []):
            raise ValueError("Manifest must contain image_path, class_name and split")
        for row in reader:
            path, name, split = row["image_path"], row["class_name"], row["split"]
            if split not in SPLITS or not valid_image_path(path, name) or path in seen:
                raise ValueError(f"Invalid or duplicate manifest row: {row}")
            seen.add(path)
            groups[(split, name)].append(path)
    if not groups:
        raise ValueError("Manifest is empty")
    classes = {name for _, name in groups}
    if any((split, name) not in groups for split in SPLITS for name in classes):
        raise ValueError("Every class must occur in every split")
    rng = random.Random(seed)
    return [
        (split, name, path)
        for split, name in sorted(groups)
        for path in rng.sample(sorted(groups[(split, name)]), min(per_group, len(groups[(split, name)])))
    ], groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=10, help="Images per class and split (default: 10)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.per_group <= 0:
        parser.error("--per-group must be positive")
    if not (args.dataset_root / "images").is_dir():
        parser.error("--dataset-root must contain an images directory")

    sample, groups = select_sample(args.manifest, args.per_group, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    records = []
    for split, name, path in sample:
        record = {"split": split, "class_name": name, "image_path": path}
        try:
            with Image.open(args.dataset_root / path) as image:
                image.load()
                record.update(width=image.width, height=image.height, mode=image.mode, error="")
        except (OSError, UnidentifiedImageError) as error:
            record.update(width="", height="", mode="", error=f"{type(error).__name__}: {error}")
        records.append(record)

    with (args.output_dir / "image_sample.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("split", "class_name", "image_path", "width", "height", "mode", "error"))
        writer.writeheader()
        writer.writerows(records)

    valid = [row for row in records if not row["error"]]
    failures = [row for row in records if row["error"]]
    dimensions = {}
    if valid:
        for key in ("width", "height"):
            values = [row[key] for row in valid]
            dimensions[key] = dict(zip(("min", "p25", "median", "p75", "max"), map(float, np.percentile(values, [0, 25, 50, 75, 100]))))
    summary = {
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "sampling": {"method": "random sample within each class and split", "seed": args.seed, "per_group": args.per_group},
        "manifest_counts": {split: sum(len(paths) for (s, _), paths in groups.items() if s == split) for split in SPLITS},
        "classes": len({name for _, name in groups}),
        "sample_counts": dict(Counter(row["split"] for row in records)),
        "decoded": len(valid),
        "failed": len(failures),
        "dimensions_pixels": dimensions,
        "modes": dict(Counter(row["mode"] for row in valid)),
        "orientation": {
            "landscape": sum(row["width"] > row["height"] for row in valid),
            "portrait": sum(row["width"] < row["height"] for row in valid),
            "square": sum(row["width"] == row["height"] for row in valid),
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if valid:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].hist([row["width"] for row in valid], bins=30, alpha=0.65, label="Width")
        axes[0].hist([row["height"] for row in valid], bins=30, alpha=0.65, label="Height")
        axes[0].set(xlabel="Pixels", ylabel="Images", title="Original image dimensions")
        axes[0].legend()
        axes[1].hist([row["width"] / row["height"] for row in valid], bins=30)
        axes[1].set(xlabel="Width / height", ylabel="Images", title="Aspect ratio")
        axes[2].bar(summary["orientation"].keys(), summary["orientation"].values())
        axes[2].set(ylabel="Images", title="Orientation")
        fig.suptitle(f"Food-101 stratified sample: {len(valid)} decoded images (seed {args.seed})")
        fig.tight_layout()
        fig.savefig(args.output_dir / "image_dimensions.png", dpi=150)
        plt.close(fig)

        examples = {}
        for row in valid:
            if row["split"] == "train" and row["class_name"] not in examples:
                examples[row["class_name"]] = row["image_path"]
        if examples:
            fig, axes = plt.subplots(3, 4, figsize=(12, 9))
            for axis, (name, path) in zip(axes.flat, sorted(examples.items())[:12]):
                with Image.open(args.dataset_root / path) as image:
                    axis.imshow(image.convert("RGB"))
                axis.set_title(name)
                axis.axis("off")
            for axis in list(axes.flat)[min(len(examples), 12):]:
                axis.axis("off")
            fig.suptitle("Train examples (one per class; first 12 classes)")
            fig.tight_layout()
            fig.savefig(args.output_dir / "train_examples.png", dpi=150)
            plt.close(fig)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if failures:
        print(f"ERROR: {len(failures)} sampled images could not be decoded; see image_sample.csv", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
