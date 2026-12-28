from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "model.joblib"

artifact = joblib.load(MODEL_PATH)
pipeline = artifact["pipeline"]
columns = artifact["columns"]

# 1. Start with a blank row containing every training feature column
row = {col: float("nan") for col in columns}

# 2. Put your values here (use exact column names from artifact["columns"])
my_values = {
    "Hematocrit": 30.14,
    "Lymphocytes": 19.82,
    # add any other lab values you have
}

for k, v in my_values.items():
    if k in row:
        row[k] = v
    else:
        print(f"Skipping unknown column: {k}")

X_new = pd.DataFrame([row], columns=columns)
pred_mcv = pipeline.predict(X_new)[0]
print(f"Predicted {artifact['target']}: {pred_mcv:.2f}")