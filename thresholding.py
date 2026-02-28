import subprocess
import sys

# List of packages to install
packages = ["numpy", "scikit-image", "matplotlib"]

# Install each package
for package in packages:
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])


import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color, img_as_float
from skimage.filters import threshold_otsu

# Parameters
files = 3
selectfile = 1
mode = 2  # 1: manual threshold, 2: Otsu

# Load image
J = io.imread("osteosarcoma-femur-4.jpg")
J = img_as_float(J)  # convert to 0-1 scale

# Convert to grayscale if needed
if J.ndim == 3:
    J = color.rgb2gray(J)

row, col = J.shape

# Binary thresholding
if mode == 1:
    # manual thresholding based on histogram
    values, bin_edges = np.histogram(J, bins=256)
    combo = np.column_stack((values, bin_edges[:-1]))
    combo = combo[combo[:, 0].argsort()[::-1]]  # sort descending by counts
    summed = np.cumsum(combo[:, 1])
    t = summed[1] / 2  # equivalent to MATLAB code

    Jth = np.zeros((row, col))
    Jth[J >= t] = 1

    # Display
    plt.subplot(2, 2, 1)
    plt.imshow(J, cmap='gray')
    plt.xlabel("Input image")
    plt.subplot(2, 2, (2, 4))
    plt.imshow(Jth, cmap='gray')
    plt.xlabel("Thresholded image")
    plt.show()

# Otsu thresholding
if mode == 2:
    t = threshold_otsu(J)
    Jth = np.zeros((row, col))
    Jth[(J < t) & (J > 0)] = 1  # replicate MATLAB logic

    # Display
    plt.subplot(2, 2, 1)
    plt.imshow(J, cmap='gray')
    plt.xlabel("Input image")
    plt.subplot(2, 2, (2, 4))
    plt.imshow(Jth, cmap='gray')
    plt.xlabel("Thresholded image")
    plt.show()
