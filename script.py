import os
import sys
import subprocess
import pandas as pd
from sklearn.model_selection import KFold
from lad_regression import lad_regressor
import contextlib
from plot_response import plot_sorted_y, plot_multiple_sorted_y

def run_command(command, output_file=None):
    try:
        print(f"Running: {command}")
        if output_file:
            with open(output_file, "a") as f:  # Open in append mode
                result = subprocess.run(command, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                f.write(result.stdout)  # Write the command output to the file
        else:
            subprocess.run(command, shell=True, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error occurred while running: {command}")
        print(e)
        exit(1)

# Define discretization methods and their respective parameters
discretization_methods = {
    "equal_width": [11],
    "kmeans": [5],
    "percentage_std": [0.05],
    "quantile": [0.3]

    # "equal_width": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
    # "kmeans": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
    # "percentage_std": [0.15, 0.1, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02],
    # "quantile": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
}


# Read the CSV file and perform 10-fold cross-validation
input_file_path = sys.argv[1]               # File path provided as a command-line argument
output_folder_path = sys.argv[2]            # Output folder path provided as a command-line argument

# Ensure the output folder exists
os.makedirs(output_folder_path, exist_ok=True)

# Read the dataset
data = pd.read_csv(input_file_path)

# Extract the target continuous values, sort them, and plot
target_values = data.iloc[:, -1].tolist()  # Assuming the target column is the last column
sorted_target_values = sorted(target_values)
plot_sorted_y(sorted_target_values)

# Take an additional command-line argument for the images output folder path
images_output_folder_path = sys.argv[3]  # Images output folder path provided as a command-line argument

# Ensure the images output folder exists
os.makedirs(images_output_folder_path, exist_ok=True)

# Perform 10-fold cross-validation
kf = KFold(n_splits=10, shuffle=True, random_state=42)
file_name = os.path.splitext(os.path.basename(input_file_path))[0]  # Extract file name without extension

top_k_rules = 40

for method, params in discretization_methods.items():
    for param in params:
        print(f"Processing discretization method: {method}, parameter: {param}")

        output_file = f"./final_ladr_ch_perThreshold_top{top_k_rules}rules_{method}.txt"

        fold_metrics = []

        y_sorted_lists = []  # List to store sorted y values for each fold


        # Split the dataset and save train/test splits
        for fold, (train_index, test_index) in enumerate(kf.split(data), start=1):

            # Step 1: Clean the directories
            run_command("python3 clean_directories.py ./Dataset/Boston_Housing/ ./Rules/Boston_Housing/ ./Outputs/Boston_Housing/")

            train_data = data.iloc[train_index]

            # Extract and sort the target values from the train dataset
            train_target_values = train_data.iloc[:, -1].tolist()  # Assuming the target column is the last column
            sorted_train_target_values = sorted(train_target_values)
            y_sorted_lists.append(sorted_train_target_values)

            test_data = data.iloc[test_index]

            # Create a subfolder named "Train_Test" inside the output folder
            train_test_folder = os.path.join(output_folder_path, "Train_Test")
            os.makedirs(train_test_folder, exist_ok=True)

            # Save train and test datasets
            train_file_path = os.path.join(train_test_folder, f"{file_name}_train.csv")
            test_file_path = os.path.join(train_test_folder, f"{file_name}_test.csv")

            train_data.to_csv(train_file_path, index=False)
            test_data.to_csv(test_file_path, index=False)

            print(f"Saved train dataset for fold {fold} to: {train_file_path}")
            print(f"Saved test dataset for fold {fold} to: {test_file_path}")
        
            # Step 2: Run binarization.py and discretisation.py

            run_command("python3 Drivers/binarization.py Dataset/Boston_Housing/Train_Test/Boston_Housing_train.csv Dataset/Boston_Housing/ Binarized")
            
            # Write the method and parameter to the output file
            with open(output_file, "a") as f:
                f.write(f"Method: {method}, Parameter: {param}, Fold : {fold}\n")
            
            run_command(f"python3 discretization.py ./Dataset/Boston_Housing/Binarized/Boston_Housing_train.csv ./Dataset/Boston_Housing/ Binarized_Response {method} {param}", output_file)

            run_command(f"python3 discretization.py ./Dataset/Boston_Housing/Train_Test/Boston_Housing_train.csv ./Dataset/Boston_Housing/ Train_Discretized_Response {method} {param}", output_file)
            run_command(f"python3 discretization.py ./Dataset/Boston_Housing/Train_Test/Boston_Housing_test.csv ./Dataset/Boston_Housing/ Test_Discretized_Response {method} {param}", output_file)

            # Step 3: Run sneha_support.py
            run_command("python3 ./Drivers/sneha_support.py ./Dataset/Boston_Housing/Binarized_Response/ ./Dataset/Boston_Housing/")

            # Step 4: Run preserved_org_bin_cols.py
            run_command("python3 ./Drivers/preserve_org_bin_cols.py ./Dataset/Boston_Housing/")

            # Step 5: Run absent_items.py
            run_command("python3 ./Drivers/absent_items.py ./Dataset/Boston_Housing/")

            # Step 6: Run main.py
            run_command("python3 ./Drivers/main.py ./Dataset/Boston_Housing/ ./Rules/Boston_Housing/Original/")

            # Step 7: Run weight_support_gen.py
            run_command("python3 ./Drivers/optimised_weight_support_gen.py ./Dataset/Boston_Housing/Train_Discretized_Response/ ./Rules/Boston_Housing/")

            top_rules = top_k_rules * (param - 1)

            # Step 8: Run testing_file_new.py with top_rules as the 3rd command-line argument
            run_command(f"python3 ./Drivers/optimised_testing_file_new.py ./Rules/Boston_Housing/All_Weights/ ./Outputs/Boston_Housing/ {top_rules}")

            # Step 7: Run lad_regression.py and save output to a file
            '''NOTE: There is a flaw here, we should have used Boston_Housing_train.csv instead of Boston_Housing.csv
                    to avoid using the test set for training (and because the rules have been generated on the train set only)
            '''
            # run_command(f"python3 lad_regression.py ./Dataset/Boston_Housing/Original/Boston_Housing.csv ./Rules/Boston_Housing/Original/", output_file)



            with open(output_file, "a") as f, contextlib.redirect_stdout(f):
                test_mse, test_mae, test_r2 = lad_regressor(
                    original_data_file_path="./Dataset/Boston_Housing/Train_Test/Boston_Housing_train.csv",
                    folder_path="./Outputs/Boston_Housing/",
                    target_value=top_rules,
                    test_file_path="./Dataset/Boston_Housing/Train_Test/Boston_Housing_test.csv"
                )
            # Append the metrics to the list
            fold_metrics.append((test_mse, test_mae, test_r2))

            print(f"Results for parameter {param} and fold {fold} appended to: {output_file}")
        
        # Append a separating dashed line and some blank lines to the output file
        with open(output_file, "a") as f:
            f.write("\n" + "-" * 50 + "\n\n")

        # Calculate and print the average metrics across all folds
        avg_mse = sum(metric[0] for metric in fold_metrics) / len(fold_metrics)
        avg_mae = sum(metric[1] for metric in fold_metrics) / len(fold_metrics)
        avg_r2 = sum(metric[2] for metric in fold_metrics) / len(fold_metrics)

        with open(output_file, "a") as f:
            f.write(f"Average MSE: {avg_mse}\n")
            f.write(f"Average MAE: {avg_mae}\n")
            f.write(f"Average R2: {avg_r2}\n")

        with open(output_file, "a") as f:
            f.write("\n" + "-" * 50 + "\n\n")

        
        # Plot the sorted y values for each fold
        plot_multiple_sorted_y(y_sorted_lists, output_file=os.path.join(images_output_folder_path, f"sorted_y_plots_{method}_{param}.png"))
        