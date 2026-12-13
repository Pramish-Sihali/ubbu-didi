"""Builds CNN_Week6.ipynb (clean, no outputs). Run: python3 build_notebook.py"""
import json
import os

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


# ---------------------------------------------------------------- 1. Title
md(r"""
# Week 6: Understanding Convolutional Neural Networks (CNNs)

**Objective.** This notebook explains how CNNs work and tests the ideas on the CIFAR-10 image dataset. It covers four things:

1. The building blocks of a CNN: convolution filters, padding, stride, translation equivariance, and pooling.
2. A small CNN written in PyTorch and trained on CIFAR-10.
3. Pictures of the learned filters and feature maps, with an explanation of what each layer learns.
4. Five small architecture changes and a comparison of how they perform.

**How to run.** Use Google Colab with a GPU: `Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`. The full run takes roughly 15 to 25 minutes on a T4 GPU.

## Table of contents

1. Title, objective, and table of contents
2. Setup: imports, device check, seed
3. Data: CIFAR-10, augmentation, and sample images
4. Convolution basics (filters, padding, stride, equivariance, pooling)
5. Baseline CNN
6. Training
7. Results
8. Visualization of filters and feature maps
9. Architecture experiments
10. Conclusions
11. Export figures and results
""")

# ---------------------------------------------------------------- 2. Setup
md(r"""
## 2. Setup

### 2.1 Check the GPU

This cell checks whether Colab gave us a GPU. Training on a GPU is many times faster than on a CPU.

**If it prints "No GPU found":** go to `Runtime > Change runtime type > T4 GPU`, then run this cell again.
""")
code(r"""
import torch  # PyTorch, the deep learning library used in this notebook

# torch.cuda.is_available() is True when a GPU can be used
gpu_available = torch.cuda.is_available()

# Choose the device: "cuda" means GPU, "cpu" means the normal processor
device = torch.device("cuda" if gpu_available else "cpu")

print("PyTorch version:", torch.__version__)
print("GPU available:", gpu_available)
if gpu_available:
    # Print the name of the GPU, for example "Tesla T4"
    print("Device name:", torch.cuda.get_device_name(0))
else:
    print("No GPU found. Go to Runtime > Change runtime type > T4 GPU.")
print("Using device:", device)
""")

md(r"""
### 2.2 Imports

This cell loads every library the notebook needs. All of them are already installed in Colab, so there is nothing to install.
""")
code(r"""
import os            # make folders and build file paths
import csv           # write the experiment table to a CSV file
import json          # write results to a JSON file
import time          # measure how long each epoch takes
import copy          # copy the best model weights
import random        # Python's random number generator (needs a seed too)
import shutil        # make the zip file at the end

import numpy as np                       # arrays and math
import matplotlib.pyplot as plt          # plots
import seaborn as sns                    # nicer confusion matrix heatmap

import torch.nn as nn                    # layers (Conv2d, Linear, ...)
import torch.nn.functional as F          # functions (conv2d, relu, pooling, ...)
from torch.utils.data import DataLoader, Subset   # batching and splitting data

import torchvision                       # image datasets and tools
import torchvision.transforms as T       # image preprocessing and augmentation
from torchvision.utils import make_grid  # put many small images into one grid

from sklearn.metrics import confusion_matrix   # confusion matrix for the results
""")

md(r"""
### 2.3 Settings, seed, folders, and plot style

This cell holds every setting in one place so it is easy to change. `EPOCHS` controls how long the baseline trains and `EXP_EPOCHS` controls how long each experiment trains. It also fixes the random seed to 42 so the results are repeatable, creates the output folders, and sets one clean plot style for all figures.
""")
code(r"""
# ----- Settings you can change -----
SEED = 42            # fixed random seed for reproducibility
EPOCHS = 15          # training epochs for the baseline model (section 6)
EXP_EPOCHS = 10      # training epochs for each experiment (section 9)
BATCH_SIZE = 128     # number of images per training step
LEARNING_RATE = 1e-3 # step size for the Adam optimizer
VAL_FRACTION = 0.1   # share of the training set kept aside for validation (5,000 images)

# ----- Folders -----
DATA_DIR = "data"            # CIFAR-10 is downloaded here
FIG_DIR = "figures"          # every figure is saved here as a PNG
RESULTS_DIR = "results"      # results.json and experiments.csv are saved here
CKPT_DIR = "checkpoints"     # best model weights are saved here
for folder in (DATA_DIR, FIG_DIR, RESULTS_DIR, CKPT_DIR):
    os.makedirs(folder, exist_ok=True)   # create the folder if it does not exist


def set_seed(seed=SEED):
    # Give the same seed to every random number generator we use
    random.seed(seed)                    # Python
    np.random.seed(seed)                 # NumPy
    torch.manual_seed(seed)              # PyTorch on CPU
    torch.cuda.manual_seed_all(seed)     # PyTorch on GPU
    # Ask cuDNN to pick the same algorithms every run (slightly slower, but repeatable)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)

# ----- Plot style: white background, readable fonts -----
plt.rcParams.update({
    "figure.facecolor": "white",   # white figure background
    "axes.facecolor": "white",     # white plot background
    "axes.grid": False,            # no grid unless a plot turns it on
    "font.size": 11,               # base font size
    "axes.titlesize": 13,          # title size
    "axes.labelsize": 11,          # axis label size
    "legend.fontsize": 10,         # legend text size
    "axes.spines.top": False,      # remove the top border line
    "axes.spines.right": False,    # remove the right border line
})


def save_fig(filename):
    # Save the current figure as a PNG at 200 dpi in the figures/ folder, then show it
    path = os.path.join(FIG_DIR, filename)
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print("Saved", path)
    plt.show()


print(f"Settings: EPOCHS={EPOCHS}, EXP_EPOCHS={EXP_EPOCHS}, BATCH_SIZE={BATCH_SIZE}, LR={LEARNING_RATE}, SEED={SEED}")
""")

# ---------------------------------------------------------------- 3. Data
md(r"""
## 3. Data: CIFAR-10

CIFAR-10 has 60,000 small color images (32 x 32 pixels) in 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck. There are 50,000 training images and 10,000 test images.

### 3.1 Load the data, normalize, augment, and split

This cell does four things:

- **Normalization:** subtracts the mean and divides by the standard deviation of each color channel, so the inputs are centered around zero. This helps training.
- **Light augmentation (training only):** a random crop (after padding by 4 pixels) and a random horizontal flip. The model sees slightly different images each epoch, which reduces overfitting.
- **Split:** 45,000 images for training, 5,000 for validation, and the 10,000 official test images for the final test.
- **Data loaders:** feed the images to the model in batches.

The validation images do **not** get augmentation, because we want to measure performance on unchanged images.
""")
code(r"""
# Mean and standard deviation of the CIFAR-10 training images, one value per color channel (R, G, B)
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

# Transform for training images: light augmentation, then tensor conversion and normalization
train_transform = T.Compose([
    T.RandomCrop(32, padding=4),         # pad by 4 pixels, then cut a random 32x32 crop
    T.RandomHorizontalFlip(),            # flip left-right with 50% chance
    T.ToTensor(),                        # image -> tensor with values in [0, 1], shape 3x32x32
    T.Normalize(CIFAR_MEAN, CIFAR_STD),  # center and scale each channel
])

# Transform for validation and test images: no augmentation
eval_transform = T.Compose([
    T.ToTensor(),
    T.Normalize(CIFAR_MEAN, CIFAR_STD),
])

# Load the 50,000 training images twice: one copy with augmentation and one without
train_full_aug = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=train_transform)
train_full_plain = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=eval_transform)
# Load the 10,000 test images
test_set = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=eval_transform)

CLASS_NAMES = train_full_aug.classes     # list of the 10 class names
NUM_CLASSES = len(CLASS_NAMES)           # 10

# Shuffle the image indices with a fixed seed, then split them into train and validation
num_total = len(train_full_aug)                          # 50,000
num_val = int(num_total * VAL_FRACTION)                  # 5,000
split_generator = torch.Generator().manual_seed(SEED)    # seeded generator so the split never changes
shuffled = torch.randperm(num_total, generator=split_generator).tolist()
val_indices = shuffled[:num_val]                         # first 5,000 shuffled indices -> validation
train_indices = shuffled[num_val:]                       # remaining 45,000 -> training

train_set = Subset(train_full_aug, train_indices)        # training images (with augmentation)
val_set = Subset(train_full_plain, val_indices)          # validation images (no augmentation)


def make_loaders(seed=SEED):
    # Build the three data loaders. A seeded generator makes the shuffling order repeatable,
    # so every experiment sees the batches in the same order.
    loader_generator = torch.Generator().manual_seed(seed)
    pin = torch.cuda.is_available()      # pin_memory speeds up the copy to the GPU
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=2,
                              pin_memory=pin, generator=loader_generator)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False, num_workers=2, pin_memory=pin)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=2, pin_memory=pin)
    return train_loader, val_loader, test_loader


train_loader, val_loader, test_loader = make_loaders()

print("Classes:", CLASS_NAMES)
print(f"Training images: {len(train_set)} | Validation images: {len(val_set)} | Test images: {len(test_set)}")
""")

md(r"""
### 3.2 Look at some sample images

This cell shows two example images from each class. Before plotting, it undoes the normalization so the colors look natural.
""")
code(r"""
def denormalize(img):
    # Undo the normalization so the image can be displayed: x * std + mean
    mean = torch.tensor(CIFAR_MEAN).view(3, 1, 1)   # shape 3x1x1 so it applies per channel
    std = torch.tensor(CIFAR_STD).view(3, 1, 1)
    return (img.cpu() * std + mean).clamp(0, 1)     # keep values in the valid range [0, 1]


def to_display(img):
    # Convert a normalized tensor (3 x H x W) to a NumPy image (H x W x 3) for plt.imshow
    return denormalize(img).permute(1, 2, 0).numpy()


# Find the first two test images of every class
test_labels = np.array(test_set.targets)                 # labels of all test images
examples_per_class = 2
fig, axes = plt.subplots(examples_per_class, NUM_CLASSES, figsize=(15, 3.6))
for class_id in range(NUM_CLASSES):
    indices = np.where(test_labels == class_id)[0][:examples_per_class]   # first two images of this class
    for row, idx in enumerate(indices):
        image, label = test_set[idx]                     # get the image tensor and its label
        ax = axes[row, class_id]
        ax.imshow(to_display(image))                     # show the image
        ax.axis("off")                                   # hide the axis ticks
        if row == 0:
            ax.set_title(CLASS_NAMES[label], fontsize=11)   # class name above the first row
fig.suptitle("CIFAR-10 sample images (two per class)", fontsize=14)
plt.tight_layout()
save_fig("fig01_samples.png")
""")

# ---------------------------------------------------------------- 4. Convolution basics
md(r"""
## 4. Convolution basics

A **convolution** slides a small grid of numbers, called a **filter** (or kernel), over the image. At each position it multiplies the filter by the pixels underneath and adds everything up. The result is a new image called a **feature map**. A filter responds strongly where the image matches its pattern, so each filter acts as a **feature detector**.

### 4.1 Hand-made filters: edges, blur, and sharpen

Before training anything, this cell applies four filters that we write by hand, using `F.conv2d`:

- **Sobel X** finds vertical edges (brightness changes from left to right).
- **Sobel Y** finds horizontal edges (brightness changes from top to bottom).
- **Blur** averages each pixel with its neighbors.
- **Sharpen** boosts each pixel against its neighbors.

A CNN learns filters like these by itself during training.
""")
code(r"""
# Pick one test image for all the demos in this section (index 7 in the test set)
demo_image, demo_label = test_set[7]
demo_rgb = denormalize(demo_image)                 # 3 x 32 x 32, values in [0, 1]

# Convert to grayscale by averaging the three color channels, then add batch and channel dimensions
# F.conv2d expects the shape (batch, channels, height, width) = (1, 1, 32, 32)
demo_gray = demo_rgb.mean(dim=0, keepdim=True).unsqueeze(0)

# Define the hand-made 3x3 filters
manual_filters = {
    "Sobel X (vertical edges)": torch.tensor([[-1., 0., 1.],
                                              [-2., 0., 2.],
                                              [-1., 0., 1.]]),
    "Sobel Y (horizontal edges)": torch.tensor([[-1., -2., -1.],
                                                [ 0.,  0.,  0.],
                                                [ 1.,  2.,  1.]]),
    "Blur (average)": torch.ones(3, 3) / 9.0,       # every weight is 1/9, so the output is the local mean
    "Sharpen": torch.tensor([[ 0., -1.,  0.],
                             [-1.,  5., -1.],
                             [ 0., -1.,  0.]]),
}

fig, axes = plt.subplots(1, 6, figsize=(16, 3.2))
axes[0].imshow(demo_rgb.permute(1, 2, 0).numpy())            # original color image
axes[0].set_title(f"Original ({CLASS_NAMES[demo_label]})")
axes[1].imshow(demo_gray[0, 0].numpy(), cmap="gray")         # grayscale version used as input
axes[1].set_title("Grayscale input")
for ax, (name, kernel) in zip(axes[2:], manual_filters.items()):
    weight = kernel.view(1, 1, 3, 3)                         # shape (out_channels, in_channels, 3, 3)
    output = F.conv2d(demo_gray, weight, padding=1)          # padding=1 keeps the output at 32x32
    ax.imshow(output[0, 0].numpy(), cmap="gray")             # show the feature map
    ax.set_title(name, fontsize=10)
for ax in axes:
    ax.axis("off")
fig.suptitle("Hand-made convolution filters applied with F.conv2d", fontsize=14)
plt.tight_layout()
save_fig("fig02_manual_filters.png")
""")

md(r"""
### 4.2 Padding and stride change the output size

- **Padding** adds a border of zeros around the image before the filter slides over it. With a 3 x 3 filter, `padding=1` keeps the output the same size as the input.
- **Stride** is how many pixels the filter moves at each step. `stride=2` skips every other position, so the output is about half the size.

The output size follows this formula, where $N$ is the input size, $K$ the filter size, $P$ the padding, and $S$ the stride:

$$\text{output size} = \left\lfloor \frac{N + 2P - K}{S} \right\rfloor + 1$$

This cell runs the same Sobel filter with four combinations of padding and stride. It prints the output size given by the formula next to the real output size, and plots each result.
""")
code(r"""
def conv_output_size(n, k, p, s):
    # Output size formula: floor((N + 2P - K) / S) + 1
    return (n + 2 * p - k) // s + 1


sobel_x = manual_filters["Sobel X (vertical edges)"].view(1, 1, 3, 3)   # the filter used in this demo
settings = [(0, 1), (1, 1), (0, 2), (1, 2)]                              # (padding, stride) pairs to try

fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
print(f"{'padding':>8} {'stride':>7} {'formula':>9} {'actual':>8}")
for ax, (padding, stride) in zip(axes, settings):
    output = F.conv2d(demo_gray, sobel_x, padding=padding, stride=stride)   # run the convolution
    actual = output.shape[-1]                                # real output width
    expected = conv_output_size(32, 3, padding, stride)      # width predicted by the formula
    assert actual == expected                                # stop if the formula were ever wrong
    print(f"{padding:>8} {stride:>7} {expected:>6}x{expected:<2} {actual:>5}x{actual:<2}")
    ax.imshow(output[0, 0].numpy(), cmap="gray")
    ax.set_title(f"padding={padding}, stride={stride}\noutput: {actual} x {actual}")
    ax.set_xlabel("pixels")
    ax.set_ylabel("pixels")
fig.suptitle("Effect of padding and stride on output size (input 32 x 32, filter 3 x 3)", fontsize=14)
plt.tight_layout()
save_fig("fig03_padding_stride.png")
""")

md(r"""
### 4.3 Translation equivariance

**Translation equivariance** means: if the input image moves, the feature map moves by the same amount. A convolution uses the same filter at every position, so it finds an edge wherever the edge is.

This cell checks that claim. It compares two things:

1. Shift the image first, then apply the filter.
2. Apply the filter first, then shift the feature map.

If convolution is translation equivariant, the two results are the same (apart from the border, where the shift brings in empty pixels). The last panel shows the difference, which should be zero away from the border.
""")
code(r"""
def shift_image(x, dx, dy):
    # Move the image dx pixels to the right and dy pixels down. Empty areas are filled with zeros.
    shifted = torch.zeros_like(x)
    height, width = x.shape[-2:]
    shifted[..., dy:, dx:] = x[..., :height - dy, :width - dx]
    return shifted


DX, DY = 6, 4                                                   # shift: 6 pixels right, 4 pixels down

conv_original = F.conv2d(demo_gray, sobel_x, padding=1)         # feature map of the original image
shifted_input = shift_image(demo_gray, DX, DY)                  # shift the image first...
conv_of_shifted = F.conv2d(shifted_input, sobel_x, padding=1)   # ...then convolve
shifted_conv = shift_image(conv_original, DX, DY)               # convolve first, then shift the feature map

# Compare the two results away from the border (the border differs because of the zero fill)
difference = (conv_of_shifted - shifted_conv).abs()
interior_diff = difference[..., DY + 1:, DX + 1:].max().item()
print(f"Largest difference away from the border: {interior_diff:.6f} (0 means the two results are identical)")

panels = [
    (demo_gray, "Original image"),
    (shifted_input, f"Shifted image ({DX} right, {DY} down)"),
    (conv_original, "Feature map of original"),
    (conv_of_shifted, "Shift, then convolve"),
    (shifted_conv, "Convolve, then shift"),
    (difference, "Absolute difference"),
]
fig, axes = plt.subplots(1, 6, figsize=(17, 3.3))
for ax, (tensor, title) in zip(axes, panels):
    ax.imshow(tensor[0, 0].numpy(), cmap="gray")
    ax.set_title(title, fontsize=10)
    ax.axis("off")
fig.suptitle("Translation equivariance: shifting the input shifts the feature map the same way", fontsize=14)
plt.tight_layout()
save_fig("fig04_translation_equivariance.png")
""")

md(r"""
### 4.4 Max pooling versus average pooling

**Pooling** shrinks a feature map by summarizing small blocks of it. With a 2 x 2 window and stride 2, the height and width are halved.

- **Max pooling** keeps the largest value in each block. It keeps the strongest responses, so edges stay sharp.
- **Average pooling** keeps the mean of each block. It smooths the map, so strong responses get weaker.

Pooling makes the network cheaper to run and less sensitive to small shifts in the image. This cell applies both types to the same feature map and shows them side by side.
""")
code(r"""
# Build a feature map: Sobel filter followed by ReLU (ReLU sets negative values to zero)
feature_map = F.relu(F.conv2d(demo_gray, sobel_x, padding=1))    # shape 1 x 1 x 32 x 32

max_pooled = F.max_pool2d(feature_map, kernel_size=2, stride=2)  # largest value in each 2x2 block -> 16 x 16
avg_pooled = F.avg_pool2d(feature_map, kernel_size=2, stride=2)  # mean value of each 2x2 block   -> 16 x 16

vmax = feature_map.max().item()                                  # same color scale for all three panels
panels = [
    (feature_map, f"Feature map {tuple(feature_map.shape[-2:])}"),
    (max_pooled, f"Max pooling {tuple(max_pooled.shape[-2:])}"),
    (avg_pooled, f"Average pooling {tuple(avg_pooled.shape[-2:])}"),
]
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
for ax, (tensor, title) in zip(axes, panels):
    im = ax.imshow(tensor[0, 0].numpy(), cmap="viridis", vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("pixels")
    ax.set_ylabel("pixels")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)            # color scale next to each panel
fig.suptitle("Max pooling keeps the strongest responses; average pooling smooths them", fontsize=14)
plt.tight_layout()
save_fig("fig05_pooling.png")

print(f"Mean activation after max pooling: {max_pooled.mean().item():.4f}")
print(f"Mean activation after average pooling: {avg_pooled.mean().item():.4f}")
""")

# ---------------------------------------------------------------- 5. Baseline CNN
md(r"""
## 5. Baseline CNN

This cell defines the baseline model. It has three convolution blocks (convolution, ReLU, max pooling) followed by two fully connected layers:

`Conv(3→32) → ReLU → MaxPool → Conv(32→64) → ReLU → MaxPool → Conv(64→128) → ReLU → MaxPool → Flatten → FC(→256) → ReLU → Dropout(0.5) → FC(→10)`

- The **convolution layers** learn the feature detectors.
- **ReLU** is the activation function. It sets negative values to zero, which lets the network learn non-linear patterns.
- **Max pooling** halves the height and width after each block.
- The **fully connected layers** combine the features into a score for each of the 10 classes.
- **Dropout** randomly switches off half of the units during training to reduce overfitting.

The comment next to each layer gives its output shape as channels x height x width.
""")
code(r"""
class BaselineCNN(nn.Module):
    # A small CNN for 32x32 color images with 10 output classes

    def __init__(self, num_classes=10):
        super().__init__()
        # --- Convolution block 1 ---
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)    # input: 3 x 32 x 32  -> output: 32 x 32 x 32
        # --- Convolution block 2 ---
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)   # input: 32 x 16 x 16 -> output: 64 x 16 x 16
        # --- Convolution block 3 ---
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)  # input: 64 x 8 x 8   -> output: 128 x 8 x 8
        # --- Shared layers (they have no weights, so one copy is enough) ---
        self.relu = nn.ReLU()                                      # activation: output has the same shape as its input
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)          # halves height and width, e.g. 32 x 32 -> 16 x 16
        # --- Classifier ---
        self.flatten = nn.Flatten()                                # 128 x 4 x 4 -> 2048 values
        self.fc1 = nn.Linear(128 * 4 * 4, 256)                     # output: 256
        self.dropout = nn.Dropout(p=0.5)                           # output: 256 (half of the units set to zero in training)
        self.fc2 = nn.Linear(256, num_classes)                     # output: 10 (one score per class)

    def forward(self, x):
        # x starts as a batch of images:                           # shape: 3 x 32 x 32
        x = self.relu(self.conv1(x))                               # output: 32 x 32 x 32
        x = self.pool(x)                                           # output: 32 x 16 x 16
        x = self.relu(self.conv2(x))                               # output: 64 x 16 x 16
        x = self.pool(x)                                           # output: 64 x 8 x 8
        x = self.relu(self.conv3(x))                               # output: 128 x 8 x 8
        x = self.pool(x)                                           # output: 128 x 4 x 4
        x = self.flatten(x)                                        # output: 2048
        x = self.relu(self.fc1(x))                                 # output: 256
        x = self.dropout(x)                                        # output: 256
        x = self.fc2(x)                                            # output: 10
        return x


set_seed(SEED)                               # same starting weights every run
baseline_model = BaselineCNN().to(device)    # build the model and move it to the GPU (or CPU)
print(baseline_model)
""")

md(r"""
### 5.1 Model summary and parameter count

This cell prints a summary table with every layer that has weights, its output shape, and its number of parameters. It also prints the total number of trainable parameters. A parameter is one number the model learns during training.
""")
code(r"""
def count_parameters(model):
    # Add up the number of values in every trainable weight tensor
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model, input_size=(1, 3, 32, 32)):
    # Print each weighted layer with its output shape and parameter count.
    # A "forward hook" is a function PyTorch calls right after a layer runs, so we can read its output shape.
    rows = []       # one entry per layer: (name, type, output shape, parameters)
    hooks = []      # keep the hook handles so we can remove them afterwards

    def make_hook(name):
        def hook(module, inputs, output):
            params = sum(p.numel() for p in module.parameters())      # parameters in this layer
            rows.append((name, module.__class__.__name__, tuple(output.shape[1:]), params))
        return hook

    for name, module in model.named_modules():
        # Only layers that hold weights are listed (conv, batch norm, and linear layers)
        if isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.Linear)):
            hooks.append(module.register_forward_hook(make_hook(name)))

    was_training = model.training
    model.eval()                                          # eval mode: dropout off for this test pass
    with torch.no_grad():                                 # no gradients needed
        model(torch.zeros(input_size, device=next(model.parameters()).device))   # one fake image
    model.train(was_training)                             # restore the previous mode
    for h in hooks:
        h.remove()                                        # remove the hooks again

    print(f"{'Layer':<22}{'Type':<14}{'Output shape':<20}{'Parameters':>12}")
    print("-" * 68)
    for name, layer_type, shape, params in rows:
        print(f"{name:<22}{layer_type:<14}{str(shape):<20}{params:>12,}")
    print("-" * 68)
    print(f"{'Total trainable parameters':<56}{count_parameters(model):>12,}")


print_model_summary(baseline_model)
""")

# ---------------------------------------------------------------- 6. Training
md(r"""
## 6. Training

### 6.1 Training and evaluation functions

This cell defines three reusable functions. They are used for the baseline and again for every experiment.

- `train_one_epoch` shows the model every training batch once and updates the weights.
- `evaluate` measures loss and accuracy on a dataset without changing the weights.
- `fit` runs the full training loop. After every epoch it checks the validation accuracy, and it keeps a copy of the weights from the best epoch.

The loss function is **cross-entropy** (the standard choice for classification) and the optimizer is **Adam**.
""")
code(r"""
def train_one_epoch(model, loader, criterion, optimizer):
    # Train the model for one full pass over the training data. Returns the mean loss and the accuracy.
    model.train()                                    # training mode: dropout and batch norm behave as in training
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)    # move the batch to the GPU
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()                        # clear the gradients from the previous step
        outputs = model(images)                      # forward pass: class scores for each image
        loss = criterion(outputs, labels)            # how wrong the scores are
        loss.backward()                              # backward pass: compute the gradients
        optimizer.step()                             # update the weights
        total_loss += loss.item() * images.size(0)   # add up the loss, weighted by batch size
        correct += (outputs.argmax(dim=1) == labels).sum().item()   # count correct predictions
        total += images.size(0)                      # count the images seen
    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    # Measure the mean loss and accuracy on a dataset. The weights are not changed.
    model.eval()                                     # evaluation mode: dropout off, batch norm uses stored statistics
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():                            # gradients are not needed, which saves time and memory
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)                  # forward pass only
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


def fit(model, train_loader, val_loader, epochs, name, lr=LEARNING_RATE):
    # Full training loop. Returns a history dictionary with one value per epoch.
    criterion = nn.CrossEntropyLoss()                        # loss function for classification
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # Adam optimizer
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "epoch_time": []}
    best_val_acc = -1.0                                      # best validation accuracy seen so far
    best_weights = copy.deepcopy(model.state_dict())         # copy of the best weights
    checkpoint_path = os.path.join(CKPT_DIR, f"{name}_best.pt")

    for epoch in range(1, epochs + 1):
        start = time.time()                                  # start the timer for this epoch
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        epoch_time = time.time() - start                     # seconds for this epoch (training + validation)

        # Store the numbers for the plots later
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["epoch_time"].append(epoch_time)

        # Keep the weights if this epoch has the best validation accuracy so far
        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, checkpoint_path)        # also save them to a file
            marker = "  <- best so far, saved"

        print(f"[{name}] epoch {epoch:02d}/{epochs} | train loss {train_loss:.4f}, acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f}, acc {val_acc:.4f} | {epoch_time:.1f}s{marker}")

    model.load_state_dict(best_weights)                      # go back to the best weights before returning
    history["best_val_acc"] = best_val_acc
    history["best_epoch"] = int(np.argmax(history["val_acc"])) + 1
    print(f"[{name}] finished. Best validation accuracy {best_val_acc:.4f} at epoch {history['best_epoch']}. "
          f"Weights saved to {checkpoint_path}")
    return history
""")

md(r"""
### 6.2 Train the baseline model

This cell trains the baseline CNN for `EPOCHS` epochs (15 by default). One epoch means the model has seen every training image once. Change `EPOCHS` in section 2.3 if you want a shorter or longer run.
""")
code(r"""
set_seed(SEED)                                                   # reset the seed so this run is repeatable
train_loader, val_loader, test_loader = make_loaders()           # fresh loaders with the same shuffle order
baseline_model = BaselineCNN().to(device)                        # fresh model with fresh weights

baseline_history = fit(baseline_model, train_loader, val_loader, epochs=EPOCHS, name="baseline")
""")

# ---------------------------------------------------------------- 7. Results
md(r"""
## 7. Results of the baseline model

### 7.1 Training and validation curves

This cell plots the loss and the accuracy for every epoch. The training curve shows how well the model fits the data it learns from. The validation curve shows how well it does on images it has not trained on. If the training curve keeps improving while the validation curve stops, the model is starting to overfit.
""")
code(r"""
# Fixed colors used in every training plot
COLOR_TRAIN = "#1f77b4"    # blue for training
COLOR_VAL = "#ff7f0e"      # orange for validation

epochs_axis = range(1, len(baseline_history["train_loss"]) + 1)   # 1, 2, ..., EPOCHS
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

# Left: loss
axes[0].plot(epochs_axis, baseline_history["train_loss"], color=COLOR_TRAIN, marker="o", label="Training")
axes[0].plot(epochs_axis, baseline_history["val_loss"], color=COLOR_VAL, marker="s", linestyle="--", label="Validation")
axes[0].set_title("Loss per epoch")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross-entropy loss")
axes[0].legend()

# Right: accuracy
axes[1].plot(epochs_axis, baseline_history["train_acc"], color=COLOR_TRAIN, marker="o", label="Training")
axes[1].plot(epochs_axis, baseline_history["val_acc"], color=COLOR_VAL, marker="s", linestyle="--", label="Validation")
axes[1].set_title("Accuracy per epoch")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()

for ax in axes:
    ax.grid(axis="y", alpha=0.3)        # light horizontal grid lines
fig.suptitle("Baseline CNN: training versus validation", fontsize=14)
plt.tight_layout()
save_fig("fig06_training_curves.png")
""")

md(r"""
### 7.2 Test accuracy

This cell measures the baseline model on the 10,000 test images. These images were never used during training or for choosing the best epoch, so this is the fair final score. It also collects the prediction for every test image, which the next cells need.
""")
code(r"""
def get_predictions(model, loader):
    # Run the model on every image in the loader. Returns true labels and predicted labels as NumPy arrays.
    model.eval()
    all_true, all_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))                   # class scores
            all_pred.append(outputs.argmax(dim=1).cpu())         # predicted class = highest score
            all_true.append(labels)
    return torch.cat(all_true).numpy(), torch.cat(all_pred).numpy()


criterion = nn.CrossEntropyLoss()
baseline_test_loss, baseline_test_acc = evaluate(baseline_model, test_loader, criterion)   # loss and accuracy on the test set
y_true, y_pred = get_predictions(baseline_model, test_loader)                              # labels and predictions

print(f"Baseline test loss: {baseline_test_loss:.4f}")
print(f"Baseline test accuracy: {baseline_test_acc * 100:.2f}%")
""")

md(r"""
### 7.3 Confusion matrix

A confusion matrix shows which classes get mixed up. Each row is the true class and each column is the predicted class. The diagonal holds the correct predictions. Large numbers off the diagonal show the pairs the model confuses, for example cat and dog.
""")
code(r"""
cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))   # 10 x 10 table of counts

plt.figure(figsize=(8.5, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar_kws={"label": "Number of images"},
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)             # numbers printed in every cell
plt.title("Baseline CNN: confusion matrix on the test set")
plt.xlabel("Predicted class")
plt.ylabel("True class")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
save_fig("fig07_confusion_matrix.png")
""")

md(r"""
### 7.4 Accuracy for each class

This cell computes the accuracy separately for each of the 10 classes and shows it as a bar chart. The dashed line marks the overall test accuracy, so it is easy to see which classes are easier or harder than average.
""")
code(r"""
# Per-class accuracy = correct predictions for the class / number of images in the class
per_class_acc = cm.diagonal() / cm.sum(axis=1)

plt.figure(figsize=(10, 4.2))
bars = plt.bar(CLASS_NAMES, per_class_acc * 100, color="#1f77b4")
plt.axhline(baseline_test_acc * 100, color="gray", linestyle="--",
            label=f"Overall accuracy ({baseline_test_acc * 100:.1f}%)")       # overall accuracy for reference
for bar, acc in zip(bars, per_class_acc):
    # Write the value above each bar
    plt.text(bar.get_x() + bar.get_width() / 2, acc * 100 + 1, f"{acc * 100:.1f}", ha="center", fontsize=9)
plt.title("Baseline CNN: test accuracy per class")
plt.xlabel("Class")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 105)
plt.xticks(rotation=30, ha="right")
plt.legend(loc="lower right")
plt.tight_layout()
save_fig("fig08_per_class_accuracy.png")

for name, acc in zip(CLASS_NAMES, per_class_acc):
    print(f"{name:<12} {acc * 100:.2f}%")
""")

md(r"""
### 7.5 Examples of correct and wrong predictions

This cell shows eight test images the model got right (top row) and eight it got wrong (bottom row). Each title gives the predicted class and the true class. Looking at the mistakes helps explain the confusion matrix.
""")
code(r"""
correct_idx = np.where(y_pred == y_true)[0]      # positions of correct predictions
wrong_idx = np.where(y_pred != y_true)[0]        # positions of wrong predictions

rng = np.random.default_rng(SEED)                # seeded random generator so the same images appear each run
num_show = 8
show_correct = rng.choice(correct_idx, size=min(num_show, len(correct_idx)), replace=False)
show_wrong = rng.choice(wrong_idx, size=min(num_show, len(wrong_idx)), replace=False)

fig, axes = plt.subplots(2, num_show, figsize=(16, 4.8))
for ax in axes.ravel():
    ax.axis("off")                               # hide all axes first (some may stay empty)
for row, (indices, color) in enumerate([(show_correct, "green"), (show_wrong, "red")]):
    for col, idx in enumerate(indices):
        image, _ = test_set[idx]                 # image tensor for this test index
        ax = axes[row, col]
        ax.imshow(to_display(image))
        # Title: predicted class on top, true class below. Green = correct, red = wrong.
        ax.set_title(f"pred: {CLASS_NAMES[y_pred[idx]]}\ntrue: {CLASS_NAMES[y_true[idx]]}", color=color, fontsize=10)
fig.suptitle("Baseline CNN predictions: correct (top row) and wrong (bottom row)", fontsize=14)
plt.tight_layout()
save_fig("fig09_predictions.png")
""")

# ---------------------------------------------------------------- 8. Visualization
md(r"""
## 8. Visualization: what did the network learn?

### 8.1 First-layer filters

The first convolution layer has 32 filters. Each filter is 3 x 3 pixels with 3 color channels, so it can be shown directly as a tiny RGB image. This cell draws all 32. Each filter is rescaled to the range 0 to 1 so its pattern is visible.

Look for filters that go from light to dark across the patch (edge detectors) and filters with one strong color (color detectors).
""")
code(r"""
def get_first_conv(model):
    # Return the first convolution layer of any model
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            return module
    raise ValueError("This model has no convolution layer")


def filters_to_grid(conv_layer, nrow=8):
    # Turn the filters of a conv layer (shape: filters x 3 x 3 x 3) into one image grid for plotting
    weights = conv_layer.weight.detach().cpu().clone()
    flat = weights.view(weights.size(0), -1)                       # one row per filter
    w_min = flat.min(dim=1)[0].view(-1, 1, 1, 1)                   # smallest value of each filter
    w_max = flat.max(dim=1)[0].view(-1, 1, 1, 1)                   # largest value of each filter
    weights = (weights - w_min) / (w_max - w_min + 1e-8)           # rescale every filter to [0, 1]
    grid = make_grid(weights, nrow=nrow, padding=1, pad_value=1.0) # white lines between the filters
    return grid.permute(1, 2, 0).numpy()                           # channels last for plt.imshow


plt.figure(figsize=(9, 5))
plt.imshow(filters_to_grid(get_first_conv(baseline_model)), interpolation="nearest")   # nearest = sharp pixels
plt.title("Baseline CNN: the 32 learned filters of conv1 (each is 3 x 3 pixels, shown in RGB)")
plt.axis("off")
plt.tight_layout()
save_fig("fig10_conv1_filters.png")
""")

md(r"""
### 8.2 Feature maps from conv1, conv2, and conv3

A feature map is the output of one filter for one image. Bright areas are where the filter found its pattern.

This cell uses **forward hooks** to capture the outputs of the three convolution layers while two test images pass through the model. A hook is a small function that PyTorch calls automatically when a layer finishes, which lets us read the layer's output without changing the model. For each image it shows the first eight feature maps of each layer (after ReLU).
""")
code(r"""
captured = {}                                    # the hooks store the layer outputs here


def make_capture_hook(layer_name):
    # Build a hook that saves the output of one layer under the given name
    def hook(module, inputs, output):
        captured[layer_name] = F.relu(output).detach().cpu()   # apply ReLU, as the model does, and move to CPU
    return hook


# Attach one hook to each convolution layer of the baseline model
hook_handles = [
    baseline_model.conv1.register_forward_hook(make_capture_hook("conv1")),
    baseline_model.conv2.register_forward_hook(make_capture_hook("conv2")),
    baseline_model.conv3.register_forward_hook(make_capture_hook("conv3")),
]

sample_indices = [7, 12]                         # two test images to look at
NUM_MAPS = 8                                     # number of feature maps to show per layer

baseline_model.eval()
for number, idx in enumerate(sample_indices, start=1):
    image, label = test_set[idx]
    with torch.no_grad():
        baseline_model(image.unsqueeze(0).to(device))          # forward pass; the hooks fill `captured`

    fig, axes = plt.subplots(3, NUM_MAPS + 1, figsize=(17, 6.2))
    for row, layer_name in enumerate(["conv1", "conv2", "conv3"]):
        maps = captured[layer_name][0]                         # feature maps of this layer: channels x H x W
        # First column: the input image on the first row, the layer description on every row
        axes[row, 0].axis("off")
        if row == 0:
            axes[row, 0].imshow(to_display(image))
        axes[row, 0].set_title(f"{layer_name}\n{maps.shape[0]} maps, {maps.shape[1]} x {maps.shape[2]}", fontsize=10)
        # Other columns: the first eight feature maps of this layer
        for col in range(NUM_MAPS):
            ax = axes[row, col + 1]
            ax.imshow(maps[col].numpy(), cmap="viridis", interpolation="nearest")
            ax.set_title(f"map {col}", fontsize=9)
            ax.axis("off")
    fig.suptitle(f"Feature maps for a test image of class '{CLASS_NAMES[label]}' (first {NUM_MAPS} maps per layer)", fontsize=14)
    plt.tight_layout()
    save_fig(f"fig{10 + number}_feature_maps_image{number}.png")

for handle in hook_handles:
    handle.remove()                              # remove the hooks so they do not slow down later code
""")

md(r"""
### 8.3 What each layer learns

CNNs build up understanding in steps. Each layer combines the outputs of the layer before it, and each layer sees a larger part of the image.

| Layer | Map size | What it responds to | What you see in the figures |
|---|---|---|---|
| **conv1** | 32 x 32 | **Edges and colors.** Simple patterns such as light-to-dark changes in one direction, and patches of one color. | The maps still look like the image. Outlines and colored regions are highlighted. The filters in Figure 10 look like small edge and color detectors, similar to the Sobel filters in section 4. |
| **conv2** | 16 x 16 | **Textures and simple parts.** Combinations of edges, such as corners, curves, stripes, and fur-like or metal-like textures. | The maps are coarser. Each one lights up on certain regions or textures instead of every outline. |
| **conv3** | 8 x 8 | **Object-level patterns.** Larger parts and rough shapes that separate the classes, such as wheels, heads, wings, or the body of the object against the background. | The maps are small and blocky. Each one is active in only a few places, which shows roughly *where* a high-level pattern is, without fine detail. |

Two things change together as we go deeper. The maps get **smaller** because of pooling, and the features get **more abstract** because each unit sees a larger area of the input (its receptive field). The fully connected layers at the end use the conv3 patterns to decide the class.

*After running the notebook, check these statements against your own figures and adjust the wording in your report to match what you actually see.*
""")

# ---------------------------------------------------------------- 9. Experiments
md(r"""
## 9. Architecture experiments

This section changes one thing at a time and compares the results. Every variant uses the same data, seed, optimizer, learning rate, batch size, and number of epochs (`EXP_EPOCHS`), so the comparison is fair.

| Variant | Change | Question it answers |
|---|---|---|
| **A** | Baseline (max pooling) | Reference point |
| **B** | Average pooling instead of max pooling | Does the type of pooling matter? |
| **C** | No pooling; stride-2 convolutions instead | Can the network learn its own downsampling? |
| **D** | Shallower network (2 convolution layers) | How much does depth help? |
| **E** | Baseline + Batch Normalization | Does normalizing the activations help training? |

### 9.1 A flexible model for the variants

This cell defines one model class that can build variants B to E from three options: the pooling type, the number of convolution layers, and whether to use batch normalization. Variant A uses the `BaselineCNN` class from section 5. The cell then prints the parameter count of every variant.
""")
code(r"""
class VariantCNN(nn.Module):
    # A configurable CNN used for the architecture experiments.
    #   pool_type: "max", "avg", or "none" ("none" uses stride-2 convolutions to shrink the maps instead)
    #   num_conv:  number of convolution blocks (2 or 3)
    #   use_bn:    add Batch Normalization after every convolution

    def __init__(self, pool_type="max", num_conv=3, use_bn=False, num_classes=10):
        super().__init__()
        channels = [3, 32, 64, 128][:num_conv + 1]       # e.g. [3, 32, 64, 128] for three conv blocks
        stride = 2 if pool_type == "none" else 1         # without pooling, the convolution itself halves the size
        layers = []
        for in_ch, out_ch in zip(channels[:-1], channels[1:]):
            # Convolution. With stride 1 the size stays the same; with stride 2 it is halved.
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1))
            if use_bn:
                layers.append(nn.BatchNorm2d(out_ch))    # normalize each channel over the batch (shape unchanged)
            layers.append(nn.ReLU())                     # activation (shape unchanged)
            if pool_type == "max":
                layers.append(nn.MaxPool2d(2, 2))        # halves height and width, keeps the largest value
            elif pool_type == "avg":
                layers.append(nn.AvgPool2d(2, 2))        # halves height and width, keeps the mean value
        self.features = nn.Sequential(*layers)           # the convolution part of the network

        # Every block halves the size once: 32 -> 16 -> 8 -> 4 (three blocks) or 32 -> 16 -> 8 (two blocks)
        final_size = 32 // (2 ** num_conv)
        flat_features = channels[-1] * final_size * final_size   # 128*4*4 = 2048, or 64*8*8 = 4096 for two blocks
        self.classifier = nn.Sequential(
            nn.Flatten(),                                # output: flat_features
            nn.Linear(flat_features, 256),               # output: 256
            nn.ReLU(),                                   # output: 256
            nn.Dropout(p=0.5),                           # output: 256
            nn.Linear(256, num_classes),                 # output: 10
        )

    def forward(self, x):
        x = self.features(x)                             # output: 128 x 4 x 4 (or 64 x 8 x 8 for two blocks)
        return self.classifier(x)                        # output: 10


# The five variants. Each entry has a short key, a label for plots, a function that builds the model, and a fixed color.
EXPERIMENTS = [
    {"key": "A_baseline_maxpool", "label": "A: Baseline (max pool)", "build": lambda: BaselineCNN(), "color": "#1f77b4"},
    {"key": "B_avgpool", "label": "B: Average pooling", "build": lambda: VariantCNN(pool_type="avg"), "color": "#ff7f0e"},
    {"key": "C_strided_conv", "label": "C: No pooling (stride-2 conv)", "build": lambda: VariantCNN(pool_type="none"), "color": "#2ca02c"},
    {"key": "D_shallow_2conv", "label": "D: Shallower (2 conv layers)", "build": lambda: VariantCNN(num_conv=2), "color": "#d62728"},
    {"key": "E_batchnorm", "label": "E: Baseline + BatchNorm", "build": lambda: VariantCNN(use_bn=True), "color": "#9467bd"},
]

# Check that every variant builds and produces 10 outputs, and print its size
for exp in EXPERIMENTS:
    model = exp["build"]()
    output = model(torch.zeros(2, 3, 32, 32))            # two fake images
    assert output.shape == (2, 10)                       # must give 10 class scores per image
    print(f"{exp['label']:<32} parameters: {count_parameters(model):>9,}")
""")

md(r"""
### 9.2 Train all five variants

This cell trains each variant for `EXP_EPOCHS` epochs (10 by default) with the same settings. Before each run it resets the seed and rebuilds the data loaders, so every variant starts under the same conditions. After each run it measures the test accuracy and stores everything in `experiment_results`.

This is the longest cell in the notebook: five models times `EXP_EPOCHS` epochs.
""")
code(r"""
experiment_results = []        # one dictionary per variant
experiment_models = {}         # trained models, kept for the filter comparison later

for exp in EXPERIMENTS:
    print("=" * 100)
    print("Training", exp["label"])
    set_seed(SEED)                                                # same seed for every variant
    train_loader, val_loader, test_loader = make_loaders()        # same batch order for every variant
    model = exp["build"]().to(device)                             # build the variant and move it to the GPU

    history = fit(model, train_loader, val_loader, epochs=EXP_EPOCHS, name=exp["key"])      # train
    test_loss, test_acc = evaluate(model, test_loader, nn.CrossEntropyLoss())               # final test score

    experiment_models[exp["key"]] = model
    experiment_results.append({
        "key": exp["key"],
        "label": exp["label"],
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "best_val_accuracy": history["best_val_acc"],
        "best_epoch": history["best_epoch"],
        "parameters": count_parameters(model),
        "time_per_epoch_sec": float(np.mean(history["epoch_time"])),   # average seconds per epoch
        "epochs": EXP_EPOCHS,
        "history": history,
    })
    print(f"{exp['label']}: test accuracy {test_acc * 100:.2f}%")
""")

md(r"""
### 9.3 Results table

This cell prints a table that compares the variants: test accuracy, best validation accuracy, number of parameters, and average time per epoch. It also saves the table to `results/experiments.csv`.
""")
code(r"""
# Print the table
print(f"{'Variant':<32}{'Test acc (%)':>13}{'Best val acc (%)':>18}{'Parameters':>13}{'Time/epoch (s)':>16}")
print("-" * 92)
for r in experiment_results:
    print(f"{r['label']:<32}{r['test_accuracy'] * 100:>13.2f}{r['best_val_accuracy'] * 100:>18.2f}"
          f"{r['parameters']:>13,}{r['time_per_epoch_sec']:>16.1f}")

# Save the same table as a CSV file
csv_path = os.path.join(RESULTS_DIR, "experiments.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["variant", "test_accuracy", "test_loss", "best_val_accuracy", "best_epoch",
                     "parameters", "time_per_epoch_sec", "epochs"])          # header row
    for r in experiment_results:
        writer.writerow([r["label"], round(r["test_accuracy"], 4), round(r["test_loss"], 4),
                         round(r["best_val_accuracy"], 4), r["best_epoch"], r["parameters"],
                         round(r["time_per_epoch_sec"], 2), r["epochs"]])
print("Saved", csv_path)
""")

md(r"""
### 9.4 Validation accuracy of all variants on one chart

This cell plots the validation accuracy of every variant against the epoch number. Each variant keeps the same color in every plot. The chart shows which variants learn faster and which end up higher.
""")
code(r"""
COLORS = {exp["key"]: exp["color"] for exp in EXPERIMENTS}       # fixed color per variant
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1))]                 # a different line style per variant as well

plt.figure(figsize=(10, 5))
for r, style in zip(experiment_results, LINESTYLES):
    x = range(1, len(r["history"]["val_acc"]) + 1)
    plt.plot(x, np.array(r["history"]["val_acc"]) * 100, color=COLORS[r["key"]], linestyle=style,
             marker="o", markersize=4, linewidth=2, label=r["label"])
plt.title(f"Validation accuracy of all variants ({EXP_EPOCHS} epochs, same settings)")
plt.xlabel("Epoch")
plt.xticks(range(1, EXP_EPOCHS + 1))                         # one tick per epoch
plt.ylabel("Validation accuracy (%)")
plt.grid(axis="y", alpha=0.3)
plt.legend(loc="lower right")
plt.tight_layout()
save_fig("fig13_experiment_val_accuracy.png")
""")

md(r"""
### 9.5 Test accuracy of all variants

This cell shows the final test accuracy of each variant as a bar chart, using the same colors as the chart above.
""")
code(r"""
labels = [r["label"].split(":")[0] for r in experiment_results]             # short labels: A, B, C, D, E
accuracies = [r["test_accuracy"] * 100 for r in experiment_results]

plt.figure(figsize=(11, 4.5))
bars = plt.bar(labels, accuracies, color=[COLORS[r["key"]] for r in experiment_results])
for bar, acc in zip(bars, accuracies):
    # Write the accuracy above each bar
    plt.text(bar.get_x() + bar.get_width() / 2, acc + 0.4, f"{acc:.2f}%", ha="center", fontsize=10)
# Legend that explains what each letter means
plt.legend(bars, [r["label"] for r in experiment_results], loc="center left", bbox_to_anchor=(1.02, 0.5))   # legend outside the plot
plt.title("Test accuracy of each variant")
plt.xlabel("Variant")
plt.ylabel("Test accuracy (%)")
plt.ylim(max(0, min(accuracies) - 15), min(100, max(accuracies) + 5))       # zoom in so the differences are visible
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_fig("fig14_experiment_test_accuracy.png")
""")

md(r"""
### 9.6 First-layer filters of the variants, side by side

This cell compares what the first convolution layer learned in each variant. All five variants are shown next to each other. Compare how clear the edge and color patterns are, for example between the baseline (A), the model without pooling (C), and the model with batch normalization (E).
""")
code(r"""
fig, axes = plt.subplots(1, len(EXPERIMENTS), figsize=(18, 3.6))
for ax, exp, r in zip(axes, EXPERIMENTS, experiment_results):
    first_conv = get_first_conv(experiment_models[exp["key"]])           # first conv layer of this variant
    ax.imshow(filters_to_grid(first_conv), interpolation="nearest")      # its 32 filters as an RGB grid
    ax.set_title(f"{exp['label']}\ntest acc {r['test_accuracy'] * 100:.1f}%", fontsize=10)
    ax.axis("off")
fig.suptitle("Learned conv1 filters of each variant (32 filters, 3 x 3 pixels each)", fontsize=14)
plt.tight_layout()
save_fig("fig15_conv1_filters_variants.png")
""")

md(r"""
### 9.7 Save all key results

This cell writes every important number to `results/results.json`: the settings, the baseline test accuracy, the per-class accuracy, the confusion matrix, the full training history, and the results of all experiments. You can open this file later to copy exact numbers into your report.
""")
code(r"""
def to_plain(value):
    # Convert NumPy numbers and arrays into normal Python types so they can be written as JSON
    if isinstance(value, dict):
        return {k: to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


results = {
    "settings": {
        "seed": SEED, "epochs_baseline": EPOCHS, "epochs_experiments": EXP_EPOCHS,
        "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "optimizer": "Adam",
        "loss": "CrossEntropyLoss", "train_size": len(train_set), "val_size": len(val_set),
        "test_size": len(test_set), "device": str(device),
    },
    "baseline": {
        "test_accuracy": baseline_test_acc,
        "test_loss": baseline_test_loss,
        "best_val_accuracy": baseline_history["best_val_acc"],
        "best_epoch": baseline_history["best_epoch"],
        "parameters": count_parameters(baseline_model),
        "time_per_epoch_sec": float(np.mean(baseline_history["epoch_time"])),
        "per_class_accuracy": {name: float(acc) for name, acc in zip(CLASS_NAMES, per_class_acc)},
        "confusion_matrix": cm,
        "class_names": CLASS_NAMES,
        "history": baseline_history,
    },
    "experiments": experiment_results,
}

json_path = os.path.join(RESULTS_DIR, "results.json")
with open(json_path, "w") as f:
    json.dump(to_plain(results), f, indent=2)        # indent=2 makes the file easy to read
print("Saved", json_path)
""")

# ---------------------------------------------------------------- 10. Conclusions
md(r"""
## 10. Conclusions

**Write conclusions after running.**

Use the results table, the charts, and `results/results.json` to answer these guiding questions:

- **Which variant was best? Why?** Compare test accuracy, but also look at the number of parameters and the time per epoch.
- **What did pooling change?** Compare A (max pooling), B (average pooling), and C (no pooling, stride-2 convolutions). Did the type of downsampling change the accuracy, the training speed, or the look of the conv1 filters?
- **What did BatchNorm change?** Compare A and E. Did E learn faster in the first epochs? Did it end higher? Was the gap between training and validation accuracy different?
- **What did depth change?** Compare A and D. D has fewer convolution layers but more parameters, because its flattened feature vector is larger. What does that say about depth versus parameter count?
- **Which classes were hardest for the baseline, and which pairs were confused most?** Use the confusion matrix and the per-class accuracy chart.
- **What does each layer learn?** Describe what you see in the conv1 filters and in the conv1, conv2, and conv3 feature maps.
- **What would you try next?** For example more epochs, more augmentation, a learning-rate schedule, or a deeper network.

*Your conclusions:*

...
""")

# ---------------------------------------------------------------- 11. Export
md(r"""
## 11. Export figures and results

This last cell packs the `figures/` and `results/` folders into one zip file and downloads it to your computer, so you can use the figures and numbers in your report. If the download does not start, open the Files panel on the left side of Colab and download `cnn_week6_outputs.zip` by hand.
""")
code(r"""
# Collect both folders in one temporary folder, so the zip file contains figures/ and results/
EXPORT_DIR = "cnn_week6_outputs"
if os.path.exists(EXPORT_DIR):
    shutil.rmtree(EXPORT_DIR)                                        # remove an old copy from a previous run
shutil.copytree(FIG_DIR, os.path.join(EXPORT_DIR, "figures"))       # copy all figures
shutil.copytree(RESULTS_DIR, os.path.join(EXPORT_DIR, "results"))   # copy results.json and experiments.csv

zip_path = shutil.make_archive(EXPORT_DIR, "zip", EXPORT_DIR)       # creates cnn_week6_outputs.zip
print("Created", zip_path)
print("Figures:", sorted(os.listdir(FIG_DIR)))
print("Results:", sorted(os.listdir(RESULTS_DIR)))

try:
    from google.colab import files       # only exists inside Google Colab
    files.download(zip_path)             # start the download in the browser
except ImportError:
    print("Not running in Colab, so the automatic download was skipped. The zip file is at:", zip_path)
""")

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
# nbformat 4.5 requires a unique id on every cell
for i, cell in enumerate(notebook["cells"]):
    cell["id"] = f"cell-{i:02d}"

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "CNN_Week6.ipynb")
with open(out, "w") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)
    f.write("\n")
print("wrote", out, "|", len(cells), "cells")
