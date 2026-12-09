"""Create a stratified Rice train/validation split from Paddy Doctor files."""
import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path
import random
import shutil


def load_labeled_images(csv_path: Path, source: Path) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"image_id", "label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("train.csv must contain image_id and label columns.")
        for line_number, row in enumerate(reader, start=2):
            filename = (row.get("image_id") or "").strip()
            label = (row.get("label") or "").strip()
            if not filename or not label or Path(filename).name != filename or Path(label).name != label:
                raise ValueError(f"Invalid image_id or label on train.csv line {line_number}.")
            image_path = source / label / filename
            if not image_path.is_file():
                raise FileNotFoundError(f"Image referenced by train.csv is missing: {image_path}")
            grouped[label].append(image_path)
    if not grouped:
        raise ValueError("train.csv contains no labeled images.")
    if any(len(images) < 2 for images in grouped.values()):
        raise ValueError("Each Rice class needs at least two images for a train/validation split.")
    return grouped


def prepare_split(
    grouped: dict[str, list[Path]],
    output: Path,
    validation_fraction: float,
    seed: int,
    copy_files: bool,
) -> tuple[int, bool]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    labels = {
        source_label: "healthy" if source_label.lower() == "normal" else source_label
        for source_label in grouped
    }
    if len(set(labels.values())) != len(labels):
        raise ValueError("Multiple source labels map to the same output class.")

    rice_classes = [f"Rice___{label}" for label in labels.values()]
    existing = [
        output / split / class_name
        for split in ("train", "validation")
        for class_name in rice_classes
        if (output / split / class_name).exists()
    ]
    if existing:
        raise FileExistsError(
            "Rice output folders already exist; refusing to overwrite or mix splits. "
            f"First existing folder: {existing[0]}"
        )

    rng = random.Random(seed)
    split_entries: dict[str, list[tuple[str, Path]]] = {"train": [], "validation": []}
    for source_label, images in sorted(grouped.items()):
        shuffled = images.copy()
        rng.shuffle(shuffled)
        validation_count = min(
            len(shuffled) - 1,
            max(1, round(len(shuffled) * validation_fraction)),
        )
        class_name = f"Rice___{labels[source_label]}"
        split_entries["validation"].extend(
            (class_name, image) for image in shuffled[:validation_count]
        )
        split_entries["train"].extend(
            (class_name, image) for image in shuffled[validation_count:]
        )

    used_copy_fallback = False
    for split_name, entries in split_entries.items():
        for class_name, image in entries:
            destination = output / split_name / class_name / image.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if copy_files or used_copy_fallback:
                shutil.copy2(image, destination)
                continue
            try:
                os.link(image, destination)
            except OSError:
                used_copy_fallback = True
                shutil.copy2(image, destination)

    return sum(map(len, split_entries.values())), used_copy_fallback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="ml/datasets/paddy-raw")
    parser.add_argument("--csv", default="ml/datasets/paddy-raw/train.csv")
    parser.add_argument("--output", default="ml/datasets/disease")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy", action="store_true", help="Copy files instead of hard-linking them.")
    args = parser.parse_args()

    grouped = load_labeled_images(Path(args.csv), Path(args.source))
    count, used_copy_fallback = prepare_split(
        grouped, Path(args.output), args.validation_fraction, args.seed, args.copy,
    )
    if used_copy_fallback:
        print("Hard links were unavailable; files were copied and require additional disk space.")
    print(f"Prepared {count} Rice images across {len(grouped)} classes.")
    print(f"Rice `normal` images are labeled as `healthy`. Output: {Path(args.output).resolve()}")
    print(f"Validation fraction: {args.validation_fraction:.0%}; random seed: {args.seed}.")


if __name__ == "__main__":
    main()
