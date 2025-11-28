import matplotlib.pyplot as plt

def plot_sorted_y(y_sorted, output_file="sorted_y_plot.png"):
    """
    Plots a graph for the sorted continuous target variable 'y' and saves it to an image file.

    Parameters:
        y_sorted (list or array-like): A list containing 'y' values in sorted order.
        output_file (str): The name of the output image file to save the plot.
    """
    # Generate x-axis values as indices of the sorted 'y' values
    x = range(len(y_sorted))
    
    # Plot the graph
    plt.figure(figsize=(10, 6))
    plt.plot(x, y_sorted, marker='o', linestyle='-', color='b', label='y values')
    plt.title("Plot of Sorted 'y' Values")
    plt.xlabel("Index")
    plt.ylabel("y Value")
    plt.grid(True)
    plt.legend()
    
    # Save the plot to an image file
    plt.savefig(output_file)
    plt.close()

def plot_multiple_sorted_y(y_sorted_lists, output_file="multiple_plots.png"):
    """
    Plots multiple sorted 'y' lists on separate subplots in the same image.

    Parameters:
        y_sorted_lists (list of lists): A list where each element is a sorted 'y' list.
        output_file (str): The name of the output image file to save the plots.
    """
    num_plots = len(y_sorted_lists)
    cols = 2  # Number of columns for subplots
    rows = (num_plots + cols - 1) // cols  # Calculate rows needed for subplots

    # Create a figure with subplots
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 4))
    axes = axes.flatten()  # Flatten axes for easy iteration

    for i, y_sorted in enumerate(y_sorted_lists):
        x = range(len(y_sorted))
        axes[i].plot(x, y_sorted, marker='o', linestyle='-', label=f'Plot {i+1}')
        axes[i].set_title(f"Plot {i+1}")
        axes[i].set_xlabel("Index")
        axes[i].set_ylabel("y Value")
        axes[i].grid(True)
        axes[i].legend()

    # Hide any unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    # Adjust layout and save the figure
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()