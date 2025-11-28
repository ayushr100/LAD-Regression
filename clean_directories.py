import os
import sys
import shutil

# Clean the Datasets and Rules directories before running on different threshold value
if len(sys.argv) != 4:
    print("Usage: python clean_directories.py <directory_path_1> <directory_path_2> <directory_path_3>")
    sys.exit(1)

# First directory and folders to delete
base_dir = sys.argv[1]
folders_to_delete = ["Binarized", "Binarized_Response", "Complemented", "Preserved_Bins", "Support_Set", "Train_Discretized_Response", "Test_Discretized_Response", "Train_Test"]

for folder in folders_to_delete:
    folder_path = os.path.join(base_dir, folder)
    if os.path.exists(folder_path) and os.path.isdir(folder_path):
        shutil.rmtree(folder_path)
        print(f"Deleted folder: {folder_path}")
    else:
        print(f"Folder not found or already deleted: {folder_path}")

# Second directory and folders to delete
second_dir = sys.argv[2]
second_folders_to_delete = ["All_Weights", "Cleaned_Rules", "Combined_Rules", "Original"]

for folder in second_folders_to_delete:
    folder_path = os.path.join(second_dir, folder)
    if os.path.exists(folder_path) and os.path.isdir(folder_path):
        shutil.rmtree(folder_path)
        print(f"Deleted folder: {folder_path}")
    else:
        print(f"Folder not found or already deleted: {folder_path}")

# Create a new "Original" directory in the second directory
new_original_path = os.path.join(second_dir, "Original")
os.makedirs(new_original_path, exist_ok=True)
print(f"Created new directory: {new_original_path}")

# Third directory and delete all subfolders
third_dir = sys.argv[3]

if os.path.exists(third_dir) and os.path.isdir(third_dir):
    for subfolder in os.listdir(third_dir):
        subfolder_path = os.path.join(third_dir, subfolder)
        if os.path.isdir(subfolder_path):
            shutil.rmtree(subfolder_path)
            print(f"Deleted subfolder: {subfolder_path}")
        else:
            print(f"Skipped non-folder item: {subfolder_path}")
else:
    print(f"Third directory not found or is not a directory: {third_dir}")