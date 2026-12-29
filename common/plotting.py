"""Small matplotlib helpers, so each stage states only what it plots."""

import matplotlib.pyplot as plt
import numpy as np


def finish(ax, title, xlabel, ylabel):
    """Titles, grid, and a legend when anything is labelled."""
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()


def line_figure(title, xlabel, ylabel, lines, size=(10, 5), equal=False):
    """lines: iterable of (x, y, label). Returns the axes for further marks."""
    _, ax = plt.subplots(figsize=size, layout="constrained")
    for x, y, label in lines:
        ax.plot(x, y, label=label)
    finish(ax, title, xlabel, ylabel)
    if equal:
        ax.axis("equal")
    return ax


def box_figure(title, ylabel, groups):
    """groups: {label: values}."""
    _, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.boxplot(list(groups.values()), tick_labels=list(groups))
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y")
    return ax


def grouped_bar_figure(title, ylabel, categories, series):
    """series: {label: one value per category}."""
    _, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    width = 0.75 / len(series)
    x = np.arange(len(categories))
    for i, (label, values) in enumerate(series.items()):
        ax.bar(x + (i - (len(series) - 1) / 2) * width, values, width, label=label)
    ax.set_xticks(x, categories)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(axis="y")
    return ax
