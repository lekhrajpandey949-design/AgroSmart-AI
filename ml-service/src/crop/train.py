from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
from preprocess import load_data

X, y = load_data()

# XGBoost needs numeric labels (0..21), not crop names
le = LabelEncoder()
y_enc = le.fit_transform(y)

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=42, n_jobs=-1
    ),
    "SVM (scaled)": make_pipeline(StandardScaler(), SVC()),
    "XGBoost": XGBClassifier(
        n_estimators=200, learning_rate=0.1,
        eval_metric="mlogloss", random_state=42, n_jobs=-1
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print(f"{'Model':<16}{'Mean acc':>10}{'Std':>8}")
for name, model in models.items():
    target = y_enc if name == "XGBoost" else y
    scores = cross_val_score(model, X, target, cv=cv, scoring="accuracy")
    print(f"{name:<16}{scores.mean():>10.4f}{scores.std():>8.4f}")