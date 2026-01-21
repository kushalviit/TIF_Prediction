import pandas as pd
import os

# ---------------- Configuration ----------------
input_dir = "/home/project/cellularity/results/qnorm/mapped_qnorm/"
output_dir = "/home/project/cellularity/results/qnorm/mapped_qnorm_renamed/"
txt_file_path = "/home/project/cellularity/results/files_cleaned.txt"

os.makedirs(output_dir, exist_ok=True)

# ---------------- Load valid slide IDs ----------------
with open(txt_file_path, "r") as f:
    valid_ids = set(line.strip() for line in f)

print(f"Loaded {len(valid_ids)} valid slide IDs\n")

# ---------------- Process all CSV files ----------------
for fname in os.listdir(input_dir):
    if not fname.endswith(".csv"):
        continue

    input_path = os.path.join(input_dir, fname)
    df = pd.read_csv(input_path)

    # Check slide_id
    if "slide_id" not in df.columns:
        print(f"Skipping (missing slide_id): {fname}")
        continue

    # Auto-detect feature column
    feature_cols = [c for c in df.columns if c != "slide_id"]
    if len(feature_cols) != 1:
        print(f"Skipping (expected 1 feature column): {fname}")
        continue

    feature_col = feature_cols[0]

    # Remove .svs suffix if present
    df["slide_id"] = (
        df["slide_id"]
        .astype(str)
        .str.replace(r"\.svs$", "", regex=True)
    )

    # Filter slides not present in tiled WSIs
    df = df[df["slide_id"].isin(valid_ids)]

    # Rename for CLAM
    df = df.rename(columns={feature_col: "score"})

    # Keep only CLAM-required columns
    df = df[["slide_id", "score"]].dropna()

    output_path = os.path.join(output_dir, fname)
    df.to_csv(output_path, index=False)

    print(f"Processed: {fname} | Feature: {feature_col} | Rows kept: {len(df)}")

print("\nAll files processed. CLAM-ready labels created.")

