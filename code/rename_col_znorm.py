import pandas as pd
import os

input_dir = "/home/project/cellularity/results/mapped/"
output_dir = "/data/kushal/cellularity/results/mapped_renamed_znorm/"
txt_file_path = "/home/project/cellularity/results/files_cleaned.txt"

os.makedirs(output_dir, exist_ok=True)

# Load valid slide IDs
with open(txt_file_path, "r") as f:
    valid_ids = set(line.strip() for line in f)

print(f"Loaded {len(valid_ids)} valid slide IDs\n")
print("="*60)

files_written = 0

for fname in sorted(os.listdir(input_dir)):
    if not fname.endswith(".csv"):
        continue

    input_path = os.path.join(input_dir, fname)
    df = pd.read_csv(input_path)
    print(f"\nChecking file: {fname} | total rows: {len(df)} | columns: {list(df.columns)}")

    # Check required columns
    if "slide_id" not in df.columns or "standardized_value" not in df.columns:
        print(f"[SKIP] Missing required columns")
        continue

    # Clean slide_id
    df["slide_id"] = df["slide_id"].astype(str).str.replace(r"\.svs$", "", regex=True)

    # Count matching valid_ids
    matched_rows = df["slide_id"].isin(valid_ids).sum()
    print(f"Rows matching valid_ids: {matched_rows}")
    if matched_rows == 0:
        print(f"[SKIP] No valid slide_ids found in this file")
        continue

    df = df[df["slide_id"].isin(valid_ids)]
    df = df.rename(columns={"standardized_value": "score"})
    df = df[["slide_id", "score"]].dropna()

    if df.empty:
        print(f"[SKIP] Dataframe empty after dropping NaNs")
        continue

    output_path = os.path.join(output_dir, fname)
    df.to_csv(output_path, index=False)
    print(f"[OK] Written {fname} | rows kept: {len(df)}")
    files_written += 1

print("\nFinished processing.")
print(f"Total files written: {files_written}")
print(f"Files in output folder: {len(os.listdir(output_dir))}")
print(f"Output path: {output_dir}")

