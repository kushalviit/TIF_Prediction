import pandas as pd
import argparse

def map_slideid_assign_values(svs_files_list_csv, tumor_immune_annotation_csv, output_csv):

    delete_cols = [
        'process','status','seg_level','sthresh','mthresh','close',
        'use_otsu','keep_ids','exclude_ids','a_t','a_h',
        'max_n_holes','vis_level','line_thickness',
        'use_padding','contour_fn'
    ]

    # Read CSVs
    svs_df = pd.read_csv(svs_files_list_csv)
    tumor_immune_df = pd.read_csv(tumor_immune_annotation_csv)

    # Identify feature column automatically
    feature_cols = [c for c in tumor_immune_df.columns if c != 'slide_id']
    if len(feature_cols) != 1:
        raise ValueError(
            f"Expected exactly one feature column, found {feature_cols}"
        )

    feature_col = feature_cols[0]

    # Build mapping dictionary
    mapping_dict = {
        row['slide_id']: row[feature_col]
        for _, row in tumor_immune_df.iterrows()
    }

    # Initialize feature column
    svs_df[feature_col] = None

    # Substring-based mapping
    for idx, svs_row in svs_df.iterrows():
        svs_slide_id = svs_row['slide_id']
        for substring, value in mapping_dict.items():
            if substring in svs_slide_id:
                svs_df.at[idx, feature_col] = value
                break

    # Cleanup
    svs_df.drop(columns=[c for c in delete_cols if c in svs_df.columns],
                inplace=True)
    svs_df.dropna(subset=[feature_col], inplace=True)

    # Save
    svs_df.to_csv(output_csv, index=False)


def main(args):
    map_slideid_assign_values(
        svs_files_list_csv=args.svs_files_list_csv,
        tumor_immune_annotation_csv=args.tumor_immune_annotation_csv,
        output_csv=args.output_csv
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Map slide IDs and assign immune feature values"
    )
    parser.add_argument("--svs_files_list_csv", required=True)
    parser.add_argument("--tumor_immune_annotation_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    args = parser.parse_args()
    main(args)

