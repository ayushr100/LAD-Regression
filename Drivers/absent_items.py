import pandas as pd
import sys
import os
import shutil

def double_columns_except_result(df):
    new_df = df.copy()
    result_data = new_df['label']
    new_df.drop(columns=['label'], inplace=True)
    for col in new_df.columns:
            new_col = f"!{col}"
            new_df[new_col] = 1 - new_df[col]
    new_df['label'] = result_data
    return new_df

folder_path = sys.argv[1]
preserved_bins_path = os.path.join(folder_path, "Preserved_Bins")

# Ensure the Complemented folder exists
complemented_path = os.path.join(folder_path, "Complemented")
os.makedirs(complemented_path, exist_ok=True)

# Iterate through all files in the Preserved_Bins folder
for file_name in os.listdir(preserved_bins_path):
    full_file_name = os.path.join(preserved_bins_path, file_name)
    if os.path.isfile(full_file_name) and file_name.endswith(".csv"):
        # Read the CSV file
        df = pd.read_csv(full_file_name)
        # Apply the function to double columns
        df = double_columns_except_result(df)
        # Save the modified file in the Complemented folder
        complemented_file_path = os.path.join(complemented_path, file_name)
        df.to_csv(complemented_file_path, index=False)
        print(f"New CSV with doubled columns has been created: {file_name}")