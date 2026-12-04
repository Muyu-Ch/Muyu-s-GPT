"""Plot RoPE and exit-gate validation results without touching legacy figures."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "outputs" / "metrics"
FIGURES = ROOT / "outputs" / "figures" / "current"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    with (METRICS / "rope_gate_metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    lengths = sorted({int(r["context_length"]) for r in rows})
    colors = plt.cm.viridis(np.linspace(.12, .88, len(lengths)))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 180})

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for length, color in zip(lengths, colors):
        group = sorted((r for r in rows if r["policy"] == "fixed" and
                        int(r["context_length"]) == length), key=lambda r: float(r["mean_loops"]))
        x = [float(r["mean_loops"]) for r in group]
        axes[0].plot(x, [float(r["nll"]) for r in group], "o-", ms=3, color=color, label=str(length))
        axes[1].plot(x, [float(r["accuracy"]) for r in group], "o-", ms=3, color=color)
    axes[0].set(xlabel="Loops", ylabel="Next-token NLL", title="Loss by context length")
    axes[1].set(xlabel="Loops", ylabel="Top-1 accuracy", title="Accuracy by context length")
    axes[0].legend(title="Context tokens", frameon=False)
    for ax in axes: ax.grid(alpha=.2)
    fig.suptitle("RoPE | fixed-depth predictions at the final context position")
    fig.savefig(FIGURES / "rope_context_depth.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for length, color in zip(lengths, colors):
        gate = sorted((r for r in rows if r["policy"] == "gate" and
                       int(r["context_length"]) == length), key=lambda r: float(r["mean_loops"]))
        x = [float(r["mean_loops"]) for r in gate]
        label = f"{length} tokens"
        axes[0, 0].plot(x, [float(r["nll"]) for r in gate], "o-", color=color, label=label)
        axes[0, 1].plot(x, [float(r["accuracy"]) for r in gate], "o-", color=color)
        axes[1, 0].plot(x, [float(r["ece10"]) for r in gate], "o-", color=color)
        axes[1, 1].plot(x, [float(r["high_confidence_error"]) for r in gate], "o-", color=color)
    for ax, ylabel, title in zip(axes.flat,
            ("Next-token NLL", "Top-1 accuracy", "ECE (10 bins)", "Confident errors / all samples"),
            ("Quality vs compute", "Accuracy vs compute", "Confidence calibration", "Errors with confidence >= 0.9")):
        ax.set(xlabel="Mean loops per prediction", ylabel=ylabel, title=title)
        ax.grid(alpha=.2)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Confidence exit gate | held-out final-position predictions")
    fig.savefig(FIGURES / "rope_gate_tradeoff.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    length = max(lengths)
    gate = sorted((r for r in rows if r["policy"] == "gate" and
                   int(r["context_length"]) == length), key=lambda r: float(r["threshold"]))
    depths = range(1, 1 + max(int(k.split("_")[-1]) for k in gate[0] if k.startswith("exit_at_")))
    bottom = np.zeros(len(gate))
    for depth in depths:
        values = np.array([float(r[f"exit_at_{depth}"]) for r in gate])
        ax.bar(range(len(gate)), values, bottom=bottom, label=str(depth), width=.8)
        bottom += values
    ax.set_xticks(range(len(gate)), [r["threshold"] for r in gate])
    ax.set(xlabel="Confidence threshold", ylabel="Share of predictions", ylim=(0, 1),
           title=f"Exit depth distribution | {length} context tokens")
    ax.legend(title="Loops", ncol=4, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.savefig(FIGURES / "rope_gate_exit_distribution.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved rope_context_depth.png, rope_gate_tradeoff.png, rope_gate_exit_distribution.png")


if __name__ == "__main__":
    main()
