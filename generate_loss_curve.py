import matplotlib.pyplot as plt

def calculate_moving_average(data, window_size):
    """Calculates the moving average of a list using a sliding window."""
    if window_size <= 1:
        return data
    
    moving_averages = []
    for i in range(len(data)):
        # Define the window bounds
        start_index = max(0, i - window_size + 1)
        window_chunk = data[start_index : i + 1]
        # Calculate the mean of the current window
        window_average = sum(window_chunk) / len(window_chunk)
        moving_averages.append(window_average)
        
    return moving_averages

def plot_loss_from_file(file_path, output_image='smooth_loss_curve.png', window_size=50):
    steps = []
    losses = []
    
    # Parse the log file
    try:
        with open(file_path, 'r') as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        steps.append(int(parts[0]))
                        losses.append(float(parts[2]))
                    except ValueError:
                        continue
    except FileNotFoundError:
        print(f"Error: File {file_path} not found.")
        return

    # Calculate the smoothed version of the losses
    smoothed_losses = calculate_moving_average(losses, window_size)

    # Plot raw data with low opacity (alpha)
    plt.plot(steps, losses, color='tab:blue', alpha=0.2, label='Raw Loss')
    
    # Plot smoothed data with a solid line
    plt.plot(steps, smoothed_losses, color='tab:red', linewidth=2, 
             label=f'Smoothed Loss (Window={window_size})')
    
    # Formatting
    plt.xlabel('Training Steps')
    plt.ylabel('Cross Entropy Loss')
    plt.title('Training Loss with Moving Average Smoothing')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Save the plot
    plt.savefig(output_image)
    plt.close()
    print(f"Plot successfully saved to: {output_image}")

# Example usage:
# plot_loss_from_file('training_log.txt', window_size=50)

if __name__ == '__main__':
    plot_loss_from_file('log\\log.txt')
