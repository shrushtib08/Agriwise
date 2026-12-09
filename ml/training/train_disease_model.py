"""Train a MobileNetV2 disease classifier from class folders.

Prefer separate train/ and validation/ folders created from a group-aware split.
"""
from pathlib import Path
import json
import argparse
import random
import shutil
import tempfile
import warnings
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="ml/datasets/disease")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Train a small prototype on up to 80 images per class and skip fine-tuning.",
    )
    args = parser.parse_args()
    data_dir = Path(args.data)
    if not data_dir.exists():
        raise SystemExit(f"Dataset directory not found: {data_dir}")

    quick_dir = None
    if args.quick:
        train_dir = data_dir / "train"
        validation_dir = data_dir / "validation"
        if not train_dir.is_dir() or not validation_dir.is_dir():
            raise SystemExit("--quick requires separate train and validation folders.")
        quick_dir = tempfile.TemporaryDirectory(prefix="agriwise_quick_train_")
        sampled_root = Path(quick_dir.name)
        rng = random.Random(42)
        for split_name, source_root in (("train", train_dir), ("validation", validation_dir)):
            for class_dir in sorted(source_root.iterdir()):
                if not class_dir.is_dir():
                    continue
                images = sorted(path for path in class_dir.iterdir() if path.is_file())
                selected = rng.sample(images, min(80, len(images)))
                if not selected:
                    quick_dir.cleanup()
                    raise SystemExit(f"No images found for class {class_dir.name} in {split_name}.")
                for image in selected:
                    destination = sampled_root / split_name / class_dir.name / image.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        destination.hardlink_to(image)
                    except OSError:
                        shutil.copy2(image, destination)
        data_dir = sampled_root

    image_size = (args.image_size, args.image_size)
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.15,
    )
    train_dir = data_dir / "train"
    validation_dir = data_dir / "validation"
    if train_dir.is_dir() and validation_dir.is_dir():
        validation_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            preprocessing_function=preprocess_input,
        )
        train = train_datagen.flow_from_directory(
            train_dir, target_size=image_size, batch_size=args.batch_size,
            class_mode="categorical", seed=42,
        )
        validation = validation_datagen.flow_from_directory(
            validation_dir, target_size=image_size, batch_size=args.batch_size,
            class_mode="categorical", classes=list(train.class_indices.keys()),
            shuffle=False,
        )
        if train.class_indices != validation.class_indices:
            raise SystemExit("Training and validation folders must contain matching class directories.")
    else:
        warnings.warn(
            "Using a random image-level validation split. If the dataset contains multiple images "
            "of the same physical leaf, provide pre-separated train/ and validation/ folders by leaf ID.",
            RuntimeWarning,
        )
        split_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            preprocessing_function=preprocess_input,
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.15,
            validation_split=0.2,
        )
        train = split_datagen.flow_from_directory(
            data_dir, target_size=image_size, batch_size=args.batch_size,
            class_mode="categorical", subset="training", seed=42,
        )
        validation_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            preprocessing_function=preprocess_input, validation_split=0.2,
        )
        validation = validation_datagen.flow_from_directory(
            data_dir, target_size=image_size, batch_size=args.batch_size,
            class_mode="categorical", subset="validation", seed=42, shuffle=False,
        )

    base = MobileNetV2(include_top=False, weights="imagenet", input_shape=(*image_size, 3))
    base.trainable = False
    inputs = tf.keras.Input(shape=(*image_size, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(train.num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    output = Path("backend/models")
    output.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=1 if args.quick else 4, restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint("backend/models/crop_disease_mobilenet.h5",
                                           monitor="val_accuracy", save_best_only=True),
    ]
    try:
        model.fit(
            train, validation_data=validation,
            epochs=min(args.epochs, 2) if args.quick else args.epochs,
            callbacks=callbacks,
        )

        if not args.quick:
            base.trainable = True
            for layer in base.layers[:-20]:
                layer.trainable = False
            model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                          loss="categorical_crossentropy", metrics=["accuracy"])
            model.fit(train, validation_data=validation, epochs=max(3, args.epochs // 3),
                      callbacks=callbacks)

        predictions = model.predict(validation, verbose=0)
        y_true = validation.classes
        y_pred = np.argmax(predictions, axis=1)
        labels = list(validation.class_indices.keys())
        print(classification_report(y_true, y_pred, target_names=labels, zero_division=0))
        print("Confusion matrix:")
        print(confusion_matrix(y_true, y_pred))

        model.save(output / "crop_disease_mobilenet.h5")
        (output / "class_names.json").write_text(json.dumps(labels), encoding="utf-8")
        (output / "disease_model_metadata.json").write_text(json.dumps({
            "training_mode": "quick_prototype" if args.quick else "full",
            "preprocessing": "mobilenet_v2",
            "warning": (
                "Small-sample prototype; predictions are not reliable for real crop diagnosis."
                if args.quick else None
            ),
            "classes": labels,
            "image_size": args.image_size,
        }, indent=2), encoding="utf-8")
    finally:
        if quick_dir is not None:
            quick_dir.cleanup()


if __name__ == "__main__":
    main()
