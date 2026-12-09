"""Train a Random Forest crop recommendation model when a public-labelled CSV is available."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="ml/datasets/crop_recommendation.csv")
    args = parser.parse_args()
    path = Path(args.csv)
    if not path.exists():
        raise SystemExit(f"Dataset CSV not found: {path}")
    frame = pd.read_csv(path)
    required = {"N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")
    X = frame[list(("N", "P", "K", "temperature", "humidity", "ph", "rainfall"))]
    y = frame["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    print(classification_report(y_test, model.predict(X_test)))
    output = Path("backend/models")
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "crop_recommendation.joblib")


if __name__ == "__main__":
    main()
