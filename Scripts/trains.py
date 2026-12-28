from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "raw" / "final_cbc_diagnoses_dataset_with_labels.csv"
TARGET_COL = "MCV"

# Drop IDs, dates, diagnosis labels, and any duplicate MCV column so it cannot leak
DROP_COLS = [
    "subject_id",
    "gender",
    "dob",
    "dod",
    "dod_hosp",
    "dod_ssn",
    "expire_flag",
    "short_title",
    "long_title",
    "MCV.1",
]

df = pd.read_csv(CSV_PATH)
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print(df.head(3))

# Target cannot be missing or leaked via duplicate columns
df = df.dropna(subset=[TARGET_COL]).copy()
y = df[TARGET_COL]

cols_to_drop = [c for c in DROP_COLS + [TARGET_COL] if c in df.columns]
X_raw = df.drop(columns=cols_to_drop)

# Keep numeric lab features only (avoids high-cardinality text blowup in get_dummies)
feature_cols = [c for c in X_raw.columns if pd.api.types.is_numeric_dtype(X_raw[c])]
X = X_raw[feature_cols]

if "subject_id" in df.columns:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=df["subject_id"]))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
else:
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
])

pipeline.fit(X_train, y_train)
preds = pipeline.predict(X_test)

print("R2 score:", round(r2_score(y_test, preds), 4))
print("MAE:", round(mean_absolute_error(y_test, preds), 4))

artifact = {
    "pipeline": pipeline,
    "columns": feature_cols,
    "target": TARGET_COL,
    "task": "regression",
}

out_path = BASE_DIR / "models" / "model.joblib"
joblib.dump(artifact, out_path)
print("Saved to:", out_path)