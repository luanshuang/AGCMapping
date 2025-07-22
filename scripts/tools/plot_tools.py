import matplotlib.pyplot as plt
import numpy as np

def plot2DArray(x, y):
    # x 1D [n]
    # y 2D [m, n]
    for i_, i in enumerate(y):
        plt.plot(x, i, label=f'Curve {i_}')

    # Add labels and title
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')
    plt.ylim(0, 20)
    plt.title('Multiple Curves')
    # Add a legend
    plt.legend()
    # Show the plot
    plt.show()


if __name__ == '__main__':
    # Create some data for the curves
    x = np.linspace(0, 10, 1000)  # x values for the curves
    y1 = np.sin(x)  # y values for the first curve
    y2 = np.cos(x)  # y values for the second curve

    # Plot the curves
    plt.plot(x, y1, label='Curve 1')
    plt.plot(x, y2, label='Curve 2')

    # Add labels and title
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')
    plt.title('Multiple Curves')

    # Add a legend
    plt.legend()

    # Show the plot
    plt.show()