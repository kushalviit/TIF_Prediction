#!/bin/bash

CSV_DIR="/home/project/cellularity/results/mapped_renamed/"
SCRIPT="create_splits_seq_UR.py"

for csv in ${CSV_DIR}/*.csv
do
    echo "Processing: $csv"
    python3 $SCRIPT \
        --task task_3_regression \
        --seed 1 \
        --k 10 \
        --csv_file "$csv"
done

