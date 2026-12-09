import numpy as np
import pytest
import cv2

from ml.evaluation.evaluate_disease_model import (
    OUT_OF_SCOPE_LABEL,
    collect_labeled_images,
    predict_images,
    summarize_predictions,
)


def test_collect_labeled_images_maps_exact_folder_names_and_out_of_scope(tmp_path):
    class_dir = tmp_path / "Rice___blast"
    class_dir.mkdir()
    (class_dir / "leaf.JPG").write_bytes(b"image")
    (class_dir / "notes.txt").write_text("not an image", encoding="utf-8")
    out_of_scope_dir = tmp_path / OUT_OF_SCOPE_LABEL
    out_of_scope_dir.mkdir()
    (out_of_scope_dir / "other.png").write_bytes(b"image")

    paths, labels = collect_labeled_images(tmp_path, ["Rice___blast", "Rice___healthy"])

    assert [(path.parent.name, path.name, label) for path, label in zip(paths, labels)] == [
        (OUT_OF_SCOPE_LABEL, "other.png", 2),
        ("Rice___blast", "leaf.JPG", 0),
    ]


def test_collect_labeled_images_rejects_unknown_label_folders(tmp_path):
    (tmp_path / "Rice___blst").mkdir()

    with pytest.raises(ValueError, match="Unknown label folder"):
        collect_labeled_images(tmp_path, ["Rice___blast"])


def test_predict_images_uses_api_sized_rgb_batches(tmp_path):
    success, encoded = cv2.imencode(".png", np.zeros((8, 12, 3), dtype=np.uint8))
    assert success
    image_path = tmp_path / "leaf.png"
    image_path.write_bytes(encoded.tobytes())

    class FixedModel:
        def predict(self, images, verbose):
            assert images.shape == (1, 224, 224, 3)
            assert np.all(images == 0)
            return np.array([[0.75, 0.25]])

    scores = predict_images(
        FixedModel(), [image_path], 2, "rescale_0_1", None, batch_size=1
    )

    assert scores.tolist() == [[0.75, 0.25]]


def test_summarize_predictions_reports_class_metrics_and_threshold_coverage():
    class_names = ["Tomato___healthy", "Tomato___Early_blight"]
    true_labels = [0, 0, 1, 2]
    scores = np.array([
        [0.80, 0.20],
        [0.40, 0.60],
        [0.20, 0.80],
        [0.95, 0.05],
    ])

    summary, class_rows, matrix = summarize_predictions(
        class_names, true_labels, scores, confidence_threshold=0.70
    )

    assert summary["sample_count"] == 4
    assert summary["accuracy"] == 0.5
    assert summary["known_classes_present"] == 2
    assert summary["known_class_coverage"] == pytest.approx(2 / 3)
    assert summary["known_class_accuracy_when_accepted"] == 1
    assert summary["out_of_scope_sample_count"] == 1
    assert summary["out_of_scope_acceptance_rate"] == 1
    assert class_rows[-1]["class_name"] == OUT_OF_SCOPE_LABEL
    assert class_rows[-1]["support"] == 1
    assert matrix.shape == (3, 3)
    assert matrix[2, 0] == 1
