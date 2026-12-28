from pathlib import Path
import re
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "raw" / "final_cbc_diagnoses_dataset_with_labels.csv"

# Change this to ANY column in your CSV: e.g. "MCV", "RDW", "expire_flag", "short_title", "long_title"
TARGET_COL = "long_title"

# Columns that leak labels, IDs, dates, or duplicate measurements
LEAKAGE_AND_ID_COLS = {
    "subject_id",
    "gender",
    "dob",
    "dod",
    "dod_hosp",
    "dod_ssn",
    "expire_flag",
    "short_title",
    "long_title",
}

def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_").lower()

df = pd.read_csv(CSV_PATH)
if TARGET_COL not in df.columns:
    raise ValueError(f"TARGET_COL '{TARGET_COL}' not found. Available: {list(df.columns)}")

df = df.dropna(subset=[TARGET_COL]).copy()
y = df[TARGET_COL]

# Auto-detect task: non-numeric or low-cardinality integer labels -> classification
is_classification = (not pd.api.types.is_numeric_dtype(y)) or (
    pd.api.types.is_integer_dtype(y) and y.nunique() <= 15
)
task = "classification" if is_classification else "regression"

# Keep numeric features only, excluding target and leakage/ID columns
drop_cols = (LEAKAGE_AND_ID_COLS - {TARGET_COL}) | {TARGET_COL}
feature_cols = [
    c for c in df.columns
    if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])
]

X = df[feature_cols]

if "subject_id" in df.columns and TARGET_COL != "subject_id":
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=df["subject_id"]))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
else:
    stratify = y if (task == "classification" and y.value_counts().min() >= 2) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

estimator = (
    RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    if task == "classification"
    else RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
)

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", estimator),
])

pipeline.fit(X_train, y_train)
preds = pipeline.predict(X_test)

print(f"Target: {TARGET_COL} | Task: {task} | Features ({len(feature_cols)}): {feature_cols}")
if task == "classification":
    print("Accuracy:", round(accuracy_score(y_test, preds), 4))
    print(classification_report(y_test, preds, zero_division=0))
else:
    print("R2 score:", round(r2_score(y_test, preds), 4))
    print("MAE:", round(mean_absolute_error(y_test, preds), 4))

models_dir = BASE_DIR / "models"
models_dir.mkdir(parents=True, exist_ok=True)

artifact = {
    "pipeline": pipeline,
    "columns": feature_cols,
    "target": TARGET_COL,
    "task": task,
}

target_model_path = models_dir / f"model_{slugify(TARGET_COL)}.joblib"
latest_model_path = models_dir / "model.joblib"

joblib.dump(artifact, target_model_path)
joblib.dump(artifact, latest_model_path)
print("Saved target model to:", target_model_path)
print("Updated latest model at:", latest_model_path)