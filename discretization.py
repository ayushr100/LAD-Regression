import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import os
import sys

def equal_width_discretization(y, n_intervals):
    sorted_y = np.sort(y)
    min_val = sorted_y.min()
    max_val = sorted_y.max()
    width = (max_val - min_val) / n_intervals
    thresholds = [min_val + i * width for i in range(1, n_intervals)]
    return np.round(thresholds, 2)

def kmeans_discretization(y, n_clusters):
    sorted_y = np.sort(y)
    X = sorted_y.reshape(-1, 1)
    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10).fit(X)
    labels = kmeans.labels_
    centers = kmeans.cluster_centers_.flatten()
    sorted_centers_indices = np.argsort(centers)
    new_labels = np.zeros_like(labels)
    for new_label, old_label in enumerate(sorted_centers_indices):
        new_labels[labels == old_label] = new_label
    thresholds = []
    for cluster in range(n_clusters - 1):
        cluster_indices = np.where(new_labels == cluster)[0]
        if len(cluster_indices) > 0:
            last_idx = cluster_indices[-1]
            thresholds.append(sorted_y[last_idx])
    return np.round(thresholds, 2)

def percentage_std_discretization(y, percentage):
    sorted_y = np.sort(y)
    std = np.std(sorted_y)
    r = percentage * std
    thresholds = []
    for i in range(1, len(sorted_y)):
        u = sorted_y[i-1]
        v = sorted_y[i]
        if (v - u) > r:
            thresholds.append((u + v) / 2)
    return np.round(thresholds, 2)

def quantile_discretization(y, step):
    quantiles = np.arange(step, 1.0, step)
    thresholds = np.quantile(y, quantiles)
    return np.round(thresholds, 2)

def discretize_target(y, discretization_method, param):
    if discretization_method == 'quantile':
        thresholds = quantile_discretization(y, param)
    elif discretization_method == 'equal_width':
        thresholds = equal_width_discretization(y, int(param))
    elif discretization_method == 'kmeans':
        thresholds = kmeans_discretization(y, int(param))
    elif discretization_method == 'percentage_std':
        thresholds = percentage_std_discretization(y, param)
    else:
        raise ValueError("Unknown discretization method")

    return thresholds

def discretize_response_variable(output_folder, discretization_method, param):
    """
    Discretize the response variable in the DataFrame based on the specified method and parameter.
    Returns the discretized DataFrame and the number of nominal columns created.
    """

    # Load the dataset from the 'Binarized' folder
    file_path = sys.argv[1]
    df = pd.read_csv(file_path)

    result_col = df.columns[-1]
    thresholds = discretize_target(df[result_col], discretization_method, param)

    print(f"Thresholds : {thresholds}")

    # Process each threshold to create a new dataset
    for i, value in enumerate(thresholds):
        # Create a copy of the original DataFrame without the continuous response variable
        binarized_df = df.drop(columns=[result_col]).copy()

        # Add the binary response variable
        binarized_df[result_col] = (df[result_col] < value).astype(int)

        # Save the new dataset to the output folder
        output_file = os.path.join(output_folder, f"Boston_Housing_threshold_{i+1}.csv")
        binarized_df.to_csv(output_file, index=False)

    return

# Discretize the response variable
# discretize_response_variable('equal_width', 11)
# discretize_response_variable('kmeans', 11)

if __name__ == "__main__":
    if len(sys.argv) < 5:
        raise ValueError("Please provide the file path, output folder path, output folder name, discretization method, and parameter as command-line arguments.")
    
    output_folder_path = sys.argv[2]
    output_folder_name = sys.argv[3]
    full_output_folder = os.path.join(output_folder_path, output_folder_name)

    # Create the output folder if it doesn't exist
    os.makedirs(full_output_folder, exist_ok=True)

    discretization_method = sys.argv[4]
    try:
        param = float(sys.argv[5]) if discretization_method != 'equal_width' else int(sys.argv[5])
    except ValueError:
        raise ValueError("Invalid parameter value. Ensure it is a number.")
    
    discretize_response_variable(full_output_folder, discretization_method, param)