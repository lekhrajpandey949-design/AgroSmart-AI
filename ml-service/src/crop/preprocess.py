import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BASE_DIR / "datasets" / "Crop_recommendation.csv"

FEATURES = ["Nitrogen", "Phosphorus", "Potassium",
            "Temperature", "Humidity", "pH_Value", "Rainfall"]
TARGET = "Crop"


def load_data():
    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURES]
    y = df[TARGET]
    return X, y


def get_splits(test_size=0.2, random_state=42):
    X, y = load_data()
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_splits()
    print("Train:", X_train.shape, "Test:", X_test.shape)
    print("\nTest crops per class:")
    print(y_test.value_counts().head())