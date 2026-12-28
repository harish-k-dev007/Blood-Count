from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

# Switch to e.g. "model_mcv.joblib" or "model_long_title.joblib" if you want a specific run
MODEL_FILE = "model.joblib"

# Put whatever values you want here (exact column names from your CSV)
MY_INPUT = {
    "Hemoglobin": 13.2,
    "MCV": 88.0,
    "RDW": 14.1,
    "Hematocrit": 39.5,
    "Red Blood Cells": 4.5,
    "White Blood Cells": 7.8,
}

# Set True if you want to print all expected feature names and exit
LIST_COLUMNS_ONLY = False

artifact = joblib.load(MODELS_DIR / MODEL_FILE)
pipeline = artifact["pipeline"]
columns = artifact["columns"]
target = artifact["target"]
task = artifact["task"]

if LIST_COLUMNS_ONLY:
    print(f"Model target: {target} ({task})")
    print("Expected columns:", columns)
    raise SystemExit(0)

row = {col: float("nan") for col in columns}
unknown = []
for col, val in MY_INPUT.items():
    if col in row:
        row[col] = val
    else:
        unknown.append(col)

if unknown:
    print("Ignored unknown/excluded columns:", unknown)

X_new = pd.DataFrame([row], columns=columns)
pred = pipeline.predict(X_new)[0]

print(f"Loaded: {MODEL_FILE} | Target: {target} | Task: {task}")
if task == "classification":
    print("Predicted label:", pred)
    model = pipeline.named_steps["model"]
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_new)[0]
        top_idx = probs.argsort()[::-1][:3]
        print("Top 3 probabilities:")
        for i in top_idx:
            print(f"  {model.classes_[i]}: {probs[i]:.3f}")
else:
    print(f"Predicted {target}: {float(pred):.4f}")