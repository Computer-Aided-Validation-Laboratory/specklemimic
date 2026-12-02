"""
Plots and per-image statistics for one train.py run. Everything is written to the run folder.

    report(trainer, model, datasets, folder)

    history.png              training/eval loss and metrics per epoch (from the Trainer)
    per_image.csv            PSNR, SSIM, MSE of every test image, network and no-learning baseline,
                             plus its distortion coefficients
    distributions.png        histograms of each metric, network vs no learning, per test set
    vs_<coefficient>.png     network PSNR against each distortion coefficient, per test set

"No learning" is the distorted input itself compared to the truth (the identity physics baseline),
so the gap between the two shows what the network adds.
"""

import csv
from pathlib import Path

import deepinv as dinv
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

METRICS = {"PSNR": dinv.metric.PSNR(), "SSIM": dinv.metric.SSIM(), "MSE": dinv.metric.MSE()}
COEFFICIENTS = ("k1", "k2", "k3")


def plot_history(trainer, folder):
    """
    Loss and metric curves per epoch, from the histories the Trainer keeps in memory.
    """
    panels = [
        ("Loss", trainer.loss_history, trainer.eval_loss_history),
        *[(name, trainer.train_metrics_history, trainer.eval_metrics_history)
          for name in trainer.train_metrics_history],
    ]
    figure, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), squeeze=False)
    for axis, (title, train, evaluation) in zip(axes[0], panels):
        #Loss histories are keyed by loss class, metric histories by metric name.
        keys = train.keys() if title == "Loss" else [title]
        for key in keys:
            for label, history in (("train", train), ("eval", evaluation)):
                values = [float(v) for v in history.get(key, [])]
                if values:
                    axis.plot(range(1, len(values) + 1), values, marker="o", label=f"{label} {key}")
        axis.set(title=title, xlabel="epoch")
        if title == "Loss":
            axis.set_yscale("log")
        axis.legend()
    figure.tight_layout()
    figure.savefig(Path(folder) / "history.png", dpi=150)
    plt.close(figure)


@torch.no_grad()
def per_image(model, dataset, physics, device, batch_size=4):
    """
    Per-image metrics for the network output and the no-learning baseline (y itself).
    Returns {"net PSNR": array, ..., "nl MSE": array, "k1": array, ...}, in dataset order.
    """
    model.eval()
    rows = {f"{who} {name}": [] for who in ("net", "nl") for name in METRICS}
    for batch in DataLoader(dataset, batch_size=batch_size):
        x, y = batch["x"].to(device), batch["y"].to(device)
        x_net = model(y, physics)
        for name, metric in METRICS.items():
            rows[f"net {name}"].append(metric(x_net, x).flatten().cpu())
            rows[f"nl {name}"].append(metric(y, x).flatten().cpu())
    result = {key: torch.cat(values).numpy() for key, values in rows.items()}
    for name in COEFFICIENTS:
        result[name] = np.array([dataset.coefficients(i)[name] for i in range(len(dataset))])
    return result


def write_csv(results, path):
    """
    One row per test image: test set, index, then every column of per_image.
    """
    columns = list(next(iter(results.values())).keys())
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["set", "index", *columns])
        for set_name, result in results.items():
            for i in range(len(result[columns[0]])):
                writer.writerow([set_name, i, *(f"{result[c][i]:.6g}" for c in columns)])


def plot_distributions(results, folder):
    """
    Histogram per metric (columns) and test set (rows), network against no learning.
    """
    figure, axes = plt.subplots(len(results), len(METRICS), figsize=(5 * len(METRICS), 3.5 * len(results)),
                                squeeze=False)
    for row, (set_name, result) in enumerate(results.items()):
        for column, name in enumerate(METRICS):
            net, nl = result[f"net {name}"], result[f"nl {name}"]
            bins = np.histogram_bin_edges(np.concatenate([net, nl]), bins=30)
            axis = axes[row][column]
            axis.hist(nl, bins=bins, alpha=0.5, label=f"no learning (mean {nl.mean():.4g})")
            axis.hist(net, bins=bins, alpha=0.5, label=f"network (mean {net.mean():.4g})")
            axis.set(title=f"{set_name}: {name}", xlabel=name, ylabel="images")
            axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(Path(folder) / "distributions.png", dpi=150)
    plt.close(figure)


def plot_vs_coefficients(results, folder, metric="PSNR"):
    """
    Network and no-learning metric against each distortion coefficient, one figure per coefficient.
    """
    for name in COEFFICIENTS:
        figure, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4), squeeze=False, sharey=True)
        for axis, (set_name, result) in zip(axes[0], results.items()):
            axis.scatter(result[name], result[f"nl {metric}"], s=8, alpha=0.6, label="no learning")
            axis.scatter(result[name], result[f"net {metric}"], s=8, alpha=0.6, label="network")
            axis.set(title=set_name, xlabel=name, ylabel=metric)
            axis.legend()
        figure.tight_layout()
        figure.savefig(Path(folder) / f"vs_{name}.png", dpi=150)
        plt.close(figure)


def report(trainer, model, datasets, physics, device, folder):
    """
    Writes every plot and per_image.csv into folder. datasets: {"seen": dataset, "unseen": dataset}.
    Returns the per-image results.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    plot_history(trainer, folder)
    results = {name: per_image(model, dataset, physics, device) for name, dataset in datasets.items()}
    write_csv(results, folder / "per_image.csv")
    plot_distributions(results, folder)
    plot_vs_coefficients(results, folder)
    return results
