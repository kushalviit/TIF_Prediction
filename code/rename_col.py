import pandas as pd
import os

# ---------------- Configuration ----------------
input_dir = "/home/project/cellularity/results/mapped/"
output_dir = "/home/project/cellularity/results/mapped_raw_renamed/"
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

    # Required columns check
    if "slide_id" not in df.columns or "raw_value" not in df.columns:
        print(f"Skipping (missing columns): {fname}")
        continue

    # Remove .svs suffix (only at end)
    df["slide_id"] = (
        df["slide_id"]
        .astype(str)
        .str.replace(r"\.svs$", "", regex=True)
    )

    # Filter slides not present in tiled WSIs
    df = df[df["slide_id"].isin(valid_ids)]

    # Rename column for CLAM
    df = df.rename(columns={"raw_value": "score"})

    # Keep only CLAM-required columns and drop NaNs
    df = df[["slide_id", "score"]].dropna()

    output_path = os.path.join(output_dir, fname)
    df.to_csv(output_path, index=False)

    print(f"Processed: {fname} | Rows kept: {len(df)}")

print("\nAll files processed. CLAM-ready labels created.")

