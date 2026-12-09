"""Evaluate a disease model on an independent, expert-labeled image set."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
OUT_OF_SCOPE_LABEL = "__out_of_scope__"
IMAGE_SIZE = 224


def collect_labeled_images(data_dir: Path, class_names: list[str]) -> tuple[list[Path], list[int]]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Evaluation dataset directory not found: {data_dir}")
    if len(class_names) != len(set(class_names)):
        raise ValueError("Model class names must be unique.")
    if OUT_OF_SCOPE_LABEL in class_names:
        raise ValueError(f"{OUT_OF_SCOPE_LABEL} is reserved for labels outside the model classes.")

    class_to_index = {name: index for index, name in enumerate(class_names)}
    class_dirs = sorted(path for path in data_dir.iterdir() if path.is_dir())
    allowed_labels = set(class_names) | {OUT_OF_SCOPE_LABEL}
    unknown_dirs = [path.name for path in class_dirs if path.name not in allowed_labels]
    if unknown_dirs:
        raise ValueError(
            "Unknown label folder(s): "
            + ", ".join(unknown_dirs)
            + ". Folder names must exactly match class_names.json or "
            + f"{OUT_OF_SCOPE_LABEL}."
        )

    image_paths: list[Path] = []
    true_labels: list[int] = []
    out_of_scope_index = len(class_names)
    for class_dir in class_dirs:
        label = (
            out_of_scope_index
            if class_dir.name == OUT_OF_SCOPE_LABEL
            else class_to_index[class_dir.name]
        )
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                image_paths.append(path)
                true_labels.append(label)

    if not image_paths:
        raise ValueError(f"No supported images found in labeled folders under {data_dir}.")
    return image_paths, true_labels


def prepare_image(
    path: Path,
    preprocessing: str,
    mobilenet_preprocess,
) -> np.ndarray:
    encoded = np.fromfile(path, dtype=np.uint8)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError(f"Unable to decode evaluation image: {path}")

    resized = cv2.resize(decoded, (IMAGE_SIZE, IMAGE_SIZE))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    if preprocessing == "mobilenet_v2":
        return mobilenet_preprocess(rgb)
    if preprocessing == "rescale_0_1":
        return rgb / 255.0
    raise ValueError(f"Unsupported model preprocessing mode: {preprocessing}")


def predict_images(
    model,
    image_paths: list[Path],
    class_count: int,
    preprocessing: str,
    mobilenet_preprocess,
    batch_size: int,
) -> np.ndarray:
    batches = []
    for start in range(0, len(image_paths), batch_size):
        image_batch = [
            prepare_image(path, preprocessing, mobilenet_preprocess)
            for path in image_paths[start:start + batch_size]
        ]
        scores = np.asarray(model.predict(np.stack(image_batch), verbose=0))
        if scores.shape != (len(image_batch), class_count):
            raise ValueError(
                f"Model returned score shape {scores.shape}; expected "
                f"({len(image_batch)}, {class_count})."
            )
        if not np.isfinite(scores).all():
            raise ValueError("Model returned non-finite prediction scores.")
        batches.append(scores)
    return np.concatenate(batches, axis=0)


def summarize_predictions(
    class_names: list[str],
    true_labels: list[int],
    scores: np.ndarray,
    confidence_threshold: float,
) -> tuple[dict, list[dict], np.ndarray]:
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1.")

    model_class_count = len(class_names)
    label_names = [*class_names, OUT_OF_SCOPE_LABEL]
    y_true = np.asarray(true_labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if y_true.ndim != 1 or y_true.size == 0:
        raise ValueError("Evaluation labels must be a non-empty one-dimensional sequence.")
    if scores.shape != (len(y_true), model_class_count):
        raise ValueError(
            f"Prediction score shape {scores.shape} does not match "
            f"{len(y_true)} images and {model_class_count} model classes."
        )
    if not np.isfinite(scores).all():
        raise ValueError("Prediction scores contain non-finite values.")
    if np.any(y_true < 0) or np.any(y_true > model_class_count):
        raise ValueError("Evaluation labels contain an index outside the model classes.")

    predicted = np.argmax(scores, axis=1)
    confidence = np.max(scores, axis=1)
    accepted = confidence >= confidence_threshold
    labels = list(range(model_class_count + 1))
    report = classification_report(
        y_true,
        predicted,
        labels=labels,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, predicted, labels=labels)

    class_rows = [
        {
            "class_name": name,
            "support": int(report[name]["support"]),
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1_score": float(report[name]["f1-score"]),
        }
        for name in label_names
    ]
    present_known_indices = sorted(
        set(int(index) for index in y_true if index < model_class_count)
    )
    known_mask = y_true < model_class_count
    out_of_scope_mask = y_true == model_class_count
    known_accepted = known_mask & accepted
    accepted_count = int(np.count_nonzero(accepted))
    known_count = int(np.count_nonzero(known_mask))
    out_of_scope_count = int(np.count_nonzero(out_of_scope_mask))

    def known_macro(metric: str) -> float | None:
        if not present_known_indices:
            return None
        return float(np.mean([
            report[class_names[index]][metric]
            for index in present_known_indices
        ]))

    summary = {
        "sample_count": int(len(y_true)),
        "known_classes_present": len(present_known_indices),
        "known_class_count": model_class_count,
        "out_of_scope_sample_count": out_of_scope_count,
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy_present_labels": float(balanced_accuracy_score(y_true, predicted)),
        "macro_precision_known_classes_present": known_macro("precision"),
        "macro_recall_known_classes_present": known_macro("recall"),
        "macro_f1_known_classes_present": known_macro("f1-score"),
        "confidence_threshold": confidence_threshold,
        "accepted_prediction_coverage": accepted_count / len(y_true),
        "accepted_prediction_accuracy": (
            float(np.mean(predicted[accepted] == y_true[accepted]))
            if accepted_count else None
        ),
        "known_class_coverage": (
            int(np.count_nonzero(known_accepted)) / known_count
            if known_count else None
        ),
        "known_class_accuracy_when_accepted": (
            float(np.mean(predicted[known_accepted] == y_true[known_accepted]))
            if np.any(known_accepted) else None
        ),
        "out_of_scope_acceptance_rate": (
            float(np.mean(accepted[out_of_scope_mask]))
            if out_of_scope_count else None
        ),
    }
    return summary, class_rows, matrix


def write_report(
    output_dir: Path,
    summary: dict,
    class_rows: list[dict],
    matrix: np.ndarray,
    label_names: list[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary["per_class_metrics"] = class_rows
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    with (output_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["class_name", "support", "precision", "recall", "f1_score"],
        )
        writer.writeheader()
        writer.writerows(class_rows)

    with (output_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true_class\\predicted_class", *label_names])
        for label, row in zip(label_names, matrix):
            writer.writerow([label, *row.tolist()])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the disease model on a separate expert-labeled image set."
    )
    parser.add_argument("--data", type=Path, required=True, help="Root containing one folder per label.")
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "backend" / "models" / "crop_disease_mobilenet.h5",
    )
    parser.add_argument(
        "--class-names",
        type=Path,
        default=PROJECT_ROOT / "backend" / "models" / "class_names.json",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=PROJECT_ROOT / "backend" / "models" / "disease_model_metadata.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "ml" / "reports" / "field-validation",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--confidence-threshold", type=float, default=0.60)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if not 0 <= args.confidence_threshold <= 1:
        parser.error("--confidence-threshold must be between 0 and 1.")
    if not args.model.is_file():
        parser.error(f"Model file not found: {args.model}")
    if not args.class_names.is_file():
        parser.error(f"Class names file not found: {args.class_names}")
    if not args.metadata.is_file():
        parser.error(f"Model metadata file not found: {args.metadata}")

    class_names = json.loads(args.class_names.read_text(encoding="utf-8"))
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    if not isinstance(class_names, list) or not class_names or not all(
        isinstance(name, str) and name for name in class_names
    ):
        parser.error("class_names.json must contain a non-empty list of class names.")
    if not isinstance(metadata, dict):
        parser.error("Disease model metadata must contain a JSON object.")
    if metadata.get("classes") not in (None, class_names):
        parser.error("Model metadata classes do not match class_names.json.")
    preprocessing = metadata.get("preprocessing", "rescale_0_1")
    if preprocessing not in {"mobilenet_v2", "rescale_0_1"}:
        parser.error(f"Unsupported preprocessing mode in metadata: {preprocessing}")

    benchmark_dirs = {
        (PROJECT_ROOT / "ml" / "datasets" / "disease" / "train").resolve(),
        (PROJECT_ROOT / "ml" / "datasets" / "disease" / "validation").resolve(),
    }
    if args.data.resolve() in benchmark_dirs:
        parser.error(
            "Use a separate, expert-labeled field set; the curated benchmark split "
            "cannot be used as field validation."
        )
    try:
        image_paths, true_labels = collect_labeled_images(args.data, class_names)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    import tensorflow as tf

    model = tf.keras.models.load_model(args.model)
    if tuple(model.input_shape[1:3]) != (IMAGE_SIZE, IMAGE_SIZE):
        parser.error(f"Model input must be {IMAGE_SIZE}x{IMAGE_SIZE} to match API inference.")
    if model.output_shape[-1] != len(class_names):
        parser.error(
            f"Model output has {model.output_shape[-1]} classes but "
            f"class_names.json has {len(class_names)}."
        )
    mobilenet_preprocess = (
        tf.keras.applications.mobilenet_v2.preprocess_input
        if preprocessing == "mobilenet_v2"
        else None
    )
    try:
        scores = predict_images(
            model,
            image_paths,
            len(class_names),
            preprocessing,
            mobilenet_preprocess,
            args.batch_size,
        )
    except ValueError as error:
        parser.error(str(error))

    summary, class_rows, matrix = summarize_predictions(
        class_names,
        true_labels,
        scores,
        args.confidence_threshold,
    )
    summary.update({
        "evaluation_type": "independent_labeled_images",
        "dataset_name": args.data.name,
        "model_file": args.model.name,
        "preprocessing": preprocessing,
        "image_size": IMAGE_SIZE,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Treat results as field evidence only when the images are independently "
            "collected and labels are confirmed by a qualified agricultural expert."
        ),
    })
    label_names = [*class_names, OUT_OF_SCOPE_LABEL]
    write_report(args.output, summary, class_rows, matrix, label_names)
    print(f"Evaluated {len(image_paths)} images across {summary['known_classes_present']} known classes.")
    print(f"Accuracy: {summary['accuracy']:.3f}")
    print(f"Balanced accuracy: {summary['balanced_accuracy_present_labels']:.3f}")
    print(f"Report written to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
