import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from preprocess import load_data, FEATURES

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "crop_rf_v1.joblib"

X, y = load_data()

model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X, y)

joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
print("Saved:", MODEL_PATH)