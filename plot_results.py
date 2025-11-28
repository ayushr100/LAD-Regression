import os
import re
import sys
from matplotlib.transforms import Bbox
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.pyplot as plt

def extract_r2_scores(file_path):
    """
    Extracts parameter values, average R2 scores, and test set R2 scores from a given file.
    """
    parameter_values = []
    avg_r2_scores = []
    test_r2_scores = []

    with open(file_path, 'r') as file:
        content = file.read()
        # Extract parameter values
        parameter_matches = re.findall(r"Method: .*?, Parameter: (\d+\.\d+|\d+)", content)
        parameter_values = [float(param) if '.' in param else int(param) for param in parameter_matches]

        # Extract average R2 scores
        avg_r2_matches = re.findall(r"Average R²: ([\d\.\-e]+)", content)
        avg_r2_scores = [float(r2) for r2 in avg_r2_matches]

        # Extract test set R2 scores
        test_r2_matches = re.findall(r"Test Set Performance:\s+.*?R²: ([\d\.\-e]+)", content, re.DOTALL)
        test_r2_scores = [float(r2) for r2 in test_r2_matches]

    return parameter_values, avg_r2_scores, test_r2_scores

def plot_r2_scores(parameter_values, avg_r2_scores, test_r2_scores, output_path):
    """
    Plots the average R2 scores and test set R2 scores against parameter values with a broken Y-axis.
    """

    # Create the main figure and axis
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot the data
    ax.plot(parameter_values, avg_r2_scores, label='Average R² Score', marker='o')
    ax.plot(parameter_values, test_r2_scores, label='Test Set R² Score', marker='s')

    # Set labels and title
    ax.set_xlabel('Parameter Value')
    ax.set_ylabel('R² Score')
    ax.set_title('R² Scores vs Parameter Values')
    ax.legend()
    ax.grid(True)

    # Set the main Y-axis limits to focus on the range [0, 1]
    ax.set_ylim(0, 1)

    # Set the granularity of Y-axis ticks to 0.05
    ax.set_yticks([i * 0.05 for i in range(0, 21)])  # 0 to 1 with step 0.05

    # Determine if parameter values are integers or floating-point
    if all(isinstance(param, int) or param.is_integer() for param in parameter_values):
        # Set the X-axis ticks to the parameter values with padding of 1 integer point on both sides
        ax.set_xlim(min(parameter_values) - 1, max(parameter_values) + 1)
        ax.set_xticks(range(int(min(parameter_values)) - 1, int(max(parameter_values)) + 2))
    else:
        # Set the X-axis range with padding on both sides for floating-point values
        padding = (max(parameter_values) - min(parameter_values)) * 0.05  # 5% padding
        ax.set_xlim(min(parameter_values) - padding, max(parameter_values) + padding)
        ax.set_xticks(parameter_values)

    # Commenting out the inset plot for outliers as R² scores less than 0 are not significant (in terms of model performance)
    # Create an inset axis for the outliers
    # inset_ax = inset_axes(ax, width="30%", height="30%", loc="lower left", bbox_to_anchor=(0.1, 0.1, 1, 1), bbox_transform=ax.transAxes)
    # inset_ax.plot(parameter_values, avg_r2_scores, marker='o')
    # inset_ax.plot(parameter_values, test_r2_scores, marker='s')
    # inset_ax.set_ylim(min(min(avg_r2_scores), min(test_r2_scores)) - 1, -1)  # Focus on the outlier range
    # inset_ax.grid(True)
    # inset_ax.set_title("Outliers", fontsize=10)

    # Save the plot
    plt.savefig(output_path)
    plt.close()

def main():
    if len(sys.argv) != 2:
        print("Usage: python plot_results.py <folder_path>")
        sys.exit(1)

    folder_path = sys.argv[1]

    if not os.path.isdir(folder_path):
        print(f"Error: {folder_path} is not a valid directory.")
        sys.exit(1)

    for file_name in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file_name)
        if os.path.isfile(file_path) and file_name.endswith('.txt'):
            parameter_values, avg_r2_scores, test_r2_scores = extract_r2_scores(file_path)
            if parameter_values and avg_r2_scores and test_r2_scores:
                output_image_path = os.path.join(folder_path, f"{os.path.splitext(file_name)[0]}.png")
                plot_r2_scores(parameter_values, avg_r2_scores, test_r2_scores, output_image_path)
                print(f"Plot saved: {output_image_path}")

if __name__ == "__main__":
    main()