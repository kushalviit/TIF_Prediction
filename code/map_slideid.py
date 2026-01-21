import os
import pandas as pd
import argparse

# slide id in Tumor immune annotation csv file is a substring of the actual slide id in process list_autogent.csv
# create a new function that has slid id from process list_autogent.csv and mapped raw and standardized values from tumor immune annotation csv fille
def map_slideid_assign_values(svs_files_list_csv, tumor_immune_annotation_csv, output_csv):
    delete_cols = ['process','status','seg_level','sthresh','mthresh','close','use_otsu','keep_ids','exclude_ids','a_t','a_h','max_n_holes','vis_level','line_thickness','use_padding','contour_fn']
    # Read the CSV files
    svs_df = pd.read_csv(svs_files_list_csv)
    tumor_immune_df = pd.read_csv(tumor_immune_annotation_csv)

    # Create a mapping dictionary from tumor immune annotation dataframe
    mapping_dict = {}
    for _, row in tumor_immune_df.iterrows():
        slide_id_substring = row['slide_id']
        raw_value = row['raw_value']
        standardized_value = row['standardized_value']
        mapping_dict[slide_id_substring] = (raw_value, standardized_value)

    # Initialize new columns in svs_df
    svs_df['raw_value'] = None
    svs_df['standardized_value'] = None

    # Map the values based on substring matching
    for idx, svs_row in svs_df.iterrows():
        svs_slide_id = svs_row['slide_id']
        for substring, (raw_val, std_val) in mapping_dict.items():
            if substring in svs_slide_id:
                svs_df.at[idx, 'raw_value'] = raw_val
                svs_df.at[idx, 'standardized_value'] = std_val
                break  # Stop after the first match

    # Save the updated dataframe to a new CSV file
    svs_df.drop(columns=delete_cols, inplace=True)
    #svs_df dropna for raw_value and standardized_value
    svs_df.dropna(subset=['raw_value', 'standardized_value'], inplace=True)
    svs_df.to_csv(output_csv, index=False)


def main(args):
    map_slideid_assign_values(
        svs_files_list_csv=args.svs_files_list_csv,
        tumor_immune_annotation_csv=args.tumor_immune_annotation_csv,
        output_csv=args.output_csv
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Map slide IDs and assign values")
    parser.add_argument("--svs_files_list_csv", required=True, help="Path to the SVS files list CSV")
    parser.add_argument("--tumor_immune_annotation_csv", required=True, help="Path to the tumor immune annotation CSV")
    parser.add_argument("--output_csv", required=True, help="Path to the output CSV file")
    args = parser.parse_args()
    main(args)