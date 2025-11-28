from fpgrowth import main
from clean import clean_rules
import pandas as pd
import os
import sys
import glob
import shutil

def count_rules(file_path):
    """Count the number of rules in a CSV file."""
    if os.path.exists(file_path):
        return len(pd.read_csv(file_path))
    return 0

def binary_search_min_support(train_df, path, class_label, top_n_higher):
    """Finds the optimal min_support using binary search."""
    low, high = 0.0, 1.0
    best_support = high  # Start with the highest support

    while high - low > 0.01:  # Stop when precision is small enough
        mid = (low + high) / 2

        # Run FP-Growth with current support for the given class
        # print(f"Running FP-Growth with min_support: {mid}")
        main(train_df, mid, class_label, path)

        # Clean rules
        file_prefix = "_pos" if class_label == 1 else "_neg"
        folder_name = os.path.basename(os.path.normpath(path))
        new_path = os.path.join(path, folder_name)
        clean_rules(f"{new_path}{file_prefix}_rules.csv",
                    f"{new_path}{file_prefix}_clean_rules.csv")

        # Count cleaned rules
        rule_count = count_rules(f"{new_path}{file_prefix}_clean_rules.csv")
        # print(f"Found {rule_count} rules.",top_n_higher)

        if rule_count >= top_n_higher:
            # print(f"Found FP-Growth with min_support: {mid}")
            best_support = mid  # Update best found support
            low = mid  # Try a higher min_support (reduce rules)
            break
        else:
            high = mid  # Try a lower min_support (increase rules)

    return best_support


# def lad_fp(train_df, test_df, top_n_lower, top_n_higher, path):
def lad_fp(train_df, top_n_higher, path):

    """Runs the LAD-FP pipeline using binary search to find the optimal min_support."""

    # Find best min_support separately for positive (1) and negative (0) rules
    # print("POS BINARY SEARCH.....")
    pos_min_support = binary_search_min_support(
        train_df, path, 1, top_n_higher)
    # print("NEG BINARY SEARCH.....")
    neg_min_support = binary_search_min_support(
        train_df, path, 0, top_n_higher)

    # print(f"Optimal pos_min_support: {pos_min_support}, neg_min_support: {neg_min_support}")

    # Grid Search, Normalization, and Testing
    # normalize_and_testing(f"{path}pos_clean_rules.csv", f"{path}neg_clean_rules.csv",top_n_lower, top_n_higher, test_df, path)

    print("Pipeline completed successfully!")


# # Define input parameters
# data_file = f"../Dataset/{sys.argv[1]}/Complemented/{sys.argv[1]}_train.csv"
# test_file = f"../Dataset/{sys.argv[1]}/Train_Test/{sys.argv[1]}_test.csv"

# ds = f"{sys.argv[1]}"  # Give dataset name to make a folder

# top_n_lower = 10
# top_n_higher = 100

# dataset = ds if ds else os.path.basename(data_file).split('.')[0]

# os.makedirs(f"../Rules/{sys.argv[1]}/Original", exist_ok=True)
# path = f"../Rules/{sys.argv[1]}/Original/"

# train_df = pd.read_csv(data_file)
# test_df = pd.read_csv(test_file)

# # Run the pipeline
# lad_fp(train_df, test_df,top_n_lower, top_n_higher, path)



# Get folder paths from command line arguments
input_folder = sys.argv[1]  # Path to the folder containing 'Complemented' files
output_folder = sys.argv[2]  # Path to the folder where results will be saved

# Ensure the output folder exists
os.makedirs(output_folder, exist_ok=True)

# Get all CSV files in the 'Complemented' folder
input_files = glob.glob(os.path.join(input_folder, "Complemented", "*.csv"))

# Process each file
top_n_higher = 100
for file_path in input_files:
    # Extract the base name of the file (without extension) to use in output paths
    file_name = os.path.basename(file_path).split('.')[0]

    # Create a subfolder for each file in the output folder
    file_output_path = os.path.join(output_folder, file_name)
    os.makedirs(file_output_path, exist_ok=True)

    # Read the training data
    train_df = pd.read_csv(file_path)

    # Run the LAD-FP pipeline
    lad_fp(train_df, top_n_higher, file_output_path)

    # Original folder path in Boston_Housing in Rules folder
    folder_path = output_folder
    parent_folder = os.path.dirname(folder_path.rstrip('/\\'))
    cleaned_rules_folder = os.path.join(parent_folder, "Cleaned_Rules")
    
    # Create the Cleaned_Rules folder if it doesn't exist
    if not os.path.exists(cleaned_rules_folder):
        os.makedirs(cleaned_rules_folder)
    
    # Iterate over the subfolder corresponding to the current file
    for subdir, _, files in os.walk(file_output_path):
        for file in files:
            if "clean" in file:
                source_file = os.path.join(subdir, file)
                destination_subfolder = os.path.join(cleaned_rules_folder, file_name)
                
                # Create a subfolder inside Cleaned_Rules for the current file
                os.makedirs(destination_subfolder, exist_ok=True)
                
                # Copy the file to the subfolder inside Cleaned_Rules
                destination_file = os.path.join(destination_subfolder, file)
                shutil.copy(source_file, destination_file)