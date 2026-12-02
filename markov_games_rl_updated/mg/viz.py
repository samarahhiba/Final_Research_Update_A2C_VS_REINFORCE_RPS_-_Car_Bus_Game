from __future__ import annotations
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")  # write PNGs without needing a display (works on servers/SSH)
import matplotlib.pyplot as plt

COLORS = {"A2C": "#1f77b4", "REINFORCE": "#ff7f0e"}


def save_log_csv(path: str | Path, log: list[dict]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in log for k in row}) if log else ["episode", "return_p1"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in log:
            w.writerow(row)


def load_log_csv(path: str | Path) -> list[dict]:
    """Read a log written by save_log_csv back into a list of dicts of floats."""
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in row.items() if v != ""} for row in csv.DictReader(f)]


def moving_avg(x, k=50):
    x = np.asarray(x, dtype=float)
    if len(x) < k:
        return x
    w = np.ones(k) / k
    return np.convolve(x, w, mode="valid")


def _plot_series(ax, values, label, ma_window):
    """Faint raw curve + bold moving average, both on a true episode x-axis."""
    values = np.asarray(values, dtype=float)
    color = COLORS.get(label)
    k = ma_window if len(values) >= ma_window else 1
    ax.plot(np.arange(len(values)), values, color=color, alpha=0.15, linewidth=0.8)
    ma = moving_avg(values, k)
    # the k-episode average ending at episode i is drawn at x = i
    ax.plot(np.arange(k - 1, k - 1 + len(ma)), ma, color=color, linewidth=2,
            label=f"{label} ({k}-ep moving avg)")


def _finish(ax, title, ylabel, outpath):
    ax.set_title(title)
    ax.set_xlabel("episode")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    outpath = Path(outpath)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(outpath, bbox_inches="tight", dpi=160)
    plt.close(ax.figure)


def plot_compare(log_a, log_b, label_a, label_b, outpath: str | Path, ma_window=50,
                 title="Training return (P1)"):
    plot_metric_compare(log_a, log_b, "return_p1", label_a, label_b, outpath,
                        ma_window=ma_window, title=title, ylabel="return (P1)")


def plot_metric_compare(log_a, log_b, key: str, label_a, label_b, outpath: str | Path,
                        ma_window=50, title=None, ylabel=None):
    """Compare two training logs on a scalar metric. A log missing the key is skipped,
    so e.g. value_loss (A2C only) still plots with just the A2C curve."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    drawn = 0
    for log, label in ((log_a, label_a), (log_b, label_b)):
        if log and key in log[0]:
            _plot_series(ax, [r[key] for r in log], label, ma_window)
            drawn += 1
    if not drawn:
        plt.close(fig)
        return
    _finish(ax, title or key, ylabel or key, outpath)
