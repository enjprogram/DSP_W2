# plot_metrics.py
import os
import matplotlib.pyplot as plt
import pickle
import numpy as np
from IPython.display import display, clear_output
import sys


# ==================================================
# Safe Base Directory Setup
# ==================================================
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
METRIC_DIR = os.path.join(PROJECT_ROOT, "notebook", "metrics")
os.makedirs(METRIC_DIR, exist_ok=True)


# ==================================================
# Utility Functions
# ==================================================
def save_pickle(obj, path):
    """Save Python object to a pickle file."""
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"Saved pickle: {path}")

def load_pickle(path):
    """Load Python object from a pickle file."""
    with open(path, "rb") as f:
        return pickle.load(f)

# ==================================================
# Plotting Functions
# ==================================================
def plot_metric(history, metric_name, save_path=None, realtime=False):
    """
    General plot function for any metric over epochs.
    Args:
        history (dict): Dictionary with keys like "train_loss", "val_loss", etc.
        metric_name (str): Metric to plot (e.g., 'loss', 'accuracy')
        save_path (str, optional): Path to save the figure
        realtime (bool): If True, update plot dynamically (Jupyter)
    """
    plt.figure(figsize=(8, 5))
    if f"train_{metric_name}" in history:
        plt.plot(history[f"train_{metric_name}"], label=f"Train {metric_name.title()}")
    if f"val_{metric_name}" in history:
        plt.plot(history[f"val_{metric_name}"], label=f"Validation {metric_name.title()}")
    plt.title(f"{metric_name.title()} Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel(metric_name.title())
    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved plot: {save_path}")

    if realtime and "IPython" in sys.modules:
        clear_output(wait=True)
        display(plt.gcf())

    plt.show()

def plot_histogram(values, title="Histogram", bins=20, save_path=None):
    """
    Plot a histogram of given values.
    Args:
        values (list/array): Values to plot
        title (str): Plot title
        bins (int): Number of bins
        save_path (str, optional): Path to save the figure
    """
    values = np.array(values, dtype=float)
    plt.figure(figsize=(8, 5))
    plt.hist(values, bins=bins, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title(title)
    plt.xlabel("Value")
    plt.ylabel("Frequency")
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved histogram: {save_path}")
    plt.show()

def plot_all_metrics(history, save_dir=METRIC_DIR, realtime=False):
    """
    Automatically plot all metrics present in history.
    Saves plots as PNG in save_dir.
    """
    os.makedirs(save_dir, exist_ok=True)
    # Robust metric detection
    metrics = set(k.replace("train_", "").replace("val_", "") for k in history.keys())
    for metric in metrics:
        save_path = os.path.join(save_dir, f"{metric}_plot.png")
        plot_metric(history, metric, save_path=save_path, realtime=realtime)
