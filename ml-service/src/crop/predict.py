import joblib
import pandas as pd
from pathlib import Path

from validation import validate_inputs

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "crop_rf_v1.joblib"

_bundle = joblib.load(MODEL_PATH)
_model = _bundle["model"]
_features = _bundle["features"]


def recommend(inputs: dict, top_k: int = 3, min_prob: float = 0.05):
    errors = validate_inputs(inputs)
    if errors:
        raise ValueError("; ".join(errors))

    row = pd.DataFrame([inputs], columns=_features)
    probs = _model.predict_proba(row)[0]
    top_idx = probs.argsort()[::-1][:top_k]
    return [
        {"crop": _model.classes_[i], "probability": round(float(probs[i]), 3)}
        for i in top_idx
        if probs[i] >= min_prob
    ]


if __name__ == "__main__":
    # Valid input
    sample = {
        "Nitrogen": 90, "Phosphorus": 42, "Potassium": 43,
        "Temperature": 35, "Humidity": 80,
        "pH_Value": 6.5, "Rainfall": 30,
    }
    print("Valid input:")
    for r in recommend(sample):
        print(r)

    # Invalid input (should be rejected)
    print("\nInvalid input:")
    try:
        recommend({
            "Nitrogen": -5, "Phosphorus": 42, "Potassium": 43,
            "Temperature": 25, "Humidity": 80,
            "pH_Value": 20, "Rainfall": 200,
        })
    except ValueError as e:
        print("Rejected:", e)