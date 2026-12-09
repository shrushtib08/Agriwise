"""Export PlantVillage tomato, potato and pepper images using its official splits."""
import argparse
from pathlib import Path, PurePosixPath
import shutil
from zipfile import ZipFile

from huggingface_hub import hf_hub_download


DATASET_ID = "mohanty/PlantVillage"
TARGET_CROPS = {"tomato", "potato", "pepper,_bell"}


def selected_entries(split_file: Path) -> list[tuple[str, str, str]]:
    entries = []
    with split_file.open(encoding="utf-8") as file:
        for line in file:
            relative_path = line.strip()
            if not relative_path:
                continue
            parts = PurePosixPath(relative_path).parts
            if len(parts) != 4 or parts[:2] != ("raw", "color"):
                continue
            class_name = parts[2]
            crop_name = class_name.partition("___")[0].lower()
            if crop_name in TARGET_CROPS:
                entries.append((relative_path, class_name, parts[3]))
    return entries


def export_dataset(archive_path: Path, train_list: Path, test_list: Path, output: Path) -> int:
    splits = {
        "train": selected_entries(train_list),
        "validation": selected_entries(test_list),
    }
    if not splits["train"] or not splits["validation"]:
        raise RuntimeError("PlantVillage color split lists contained no target-crop images.")

    train_classes = {class_name for _, class_name, _ in splits["train"]}
    validation_classes = {class_name for _, class_name, _ in splits["validation"]}
    if train_classes != validation_classes:
        raise RuntimeError("PlantVillage train and test splits have different target classes.")

    exported = 0
    with ZipFile(archive_path) as archive:
        archive_names = set(archive.namelist())
        selected = [entry for entries in splits.values() for entry in entries]
        missing = [path for path, _, _ in selected if path not in archive_names]
        if missing:
            raise RuntimeError(
                f"PlantVillage archive is missing {len(missing)} selected files; "
                f"first missing path: {missing[0]}"
            )

        for split_name, entries in splits.items():
            for relative_path, class_name, filename in entries:
                destination = output / split_name / class_name / filename
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(relative_path) as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target)
                exported += 1
            print(f"Exported PlantVillage {split_name} split.")
    return exported


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="ml/datasets/disease")
    args = parser.parse_args()

    archive_path = Path(hf_hub_download(
        repo_id=DATASET_ID, filename="data.zip", repo_type="dataset",
    ))
    train_list = Path(hf_hub_download(
        repo_id=DATASET_ID, filename="splits/color_train.txt", repo_type="dataset",
    ))
    test_list = Path(hf_hub_download(
        repo_id=DATASET_ID, filename="splits/color_test.txt", repo_type="dataset",
    ))
    exported = export_dataset(archive_path, train_list, test_list, Path(args.output))
    print(f"Export complete: {exported} images at {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
