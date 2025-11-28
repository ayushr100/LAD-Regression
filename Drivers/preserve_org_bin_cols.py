import pandas as pd
import sys
import os

# Load the datasets
heart_train = pd.read_csv(os.path.join(sys.argv[1], "Train_Test", "Boston_Housing_train.csv"))

# Get the path to the Support_Set folder
support_set_path = os.path.join(sys.argv[1], "Support_Set")
preserved_bins_path = os.path.join(sys.argv[1], "Preserved_Bins")

# Create the Preserved_Bins folder if it doesn't exist
os.makedirs(preserved_bins_path, exist_ok=True)

# Iterate over all files in the Support_Set folder
for file_name in os.listdir(support_set_path):
    # Load the current support set file
    heart_train_ss = pd.read_csv(os.path.join(support_set_path, file_name))

    # Get the columns from both datasets
    ss_columns = set(heart_train_ss.columns)
    # Filter only binary columns from the original dataset
    binary_columns = {col for col in heart_train.columns if heart_train[col].dropna().isin([0, 1]).all()}

    # Extract the base column names from ss_columns (e.g., "col" from "col={some_num}")
    ss_base_columns = {col.split('=')[0] for col in ss_columns}

    # Find the removed columns
    removed_columns = binary_columns - ss_base_columns

    # Add the removed columns to heart_train_ss with renamed columns
    for col in removed_columns:
        heart_train_ss[f"{col}cp=0.5"] = heart_train[col]

    # Move the 'label' column to the end
    result_col = heart_train_ss.pop('label')
    heart_train_ss['label'] = result_col

    # Save the modified file to the Preserved_Bins folder
    output_file_path = os.path.join(preserved_bins_path, file_name)
    heart_train_ss.to_csv(output_file_path, index=False)
    print(f"New CSV with renamed removed columns added has been created: {output_file_path}")