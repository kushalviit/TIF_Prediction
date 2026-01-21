import os
import pickle
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

# -----------------------------
# READ-ONLY INPUT DIRECTORY
# -----------------------------
INPUT_DIR = "/home/project/cellularity/code/results/b_cell_znorm_s1"

# -----------------------------
# SAFE OUTPUT DIRECTORY
# -----------------------------
OUTPUT_DIR = "/home/project/cellularity/result/pearson_10fold_b_cell_znorm"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(OUTPUT_DIR, "pearson_10fold_summary.csv")

results = []

# -----------------------------
# PROCESS EACH FOLD
# -----------------------------
for fold in range(10):
    pkl_path = os.path.join(INPUT_DIR, f"split_{fold}_results.pkl")

    if not os.path.exists(pkl_path):
        print(f"[WARNING] Missing file: {pkl_path}")
        results.append({"fold": fold, "pearson_r": np.nan})
        continue

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    y_true = []
    y_pred = []

    for sample_id, sample_data in data.items():
        try:
            label = float(sample_data["label"][0])
            pred = float(sample_data["prob"][0])
            y_true.append(label)
            y_pred.append(pred)
        except Exception:
            continue

    if len(y_true) < 2:
        pearson_val = np.nan
    else:
        pearson_val, _ = pearsonr(y_true, y_pred)

    results.append({
        "fold": fold,
        "pearson_r": pearson_val
    })

    print(f"Fold {fold}: Pearson r = {pearson_val:.4f}")

# -----------------------------
# SAVE RESULTS SAFELY
# -----------------------------
df = pd.DataFrame(results)

mean_pearson = df["pearson_r"].mean()
df.loc[len(df)] = {"fold": "mean", "pearson_r": mean_pearson}

df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved Pearson results to:")
print(OUTPUT_FILE)

