"""Render the report figures from the saved roller-coaster diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from depth_project.baselines.temporal import grid, sample

FIGURES = Path(__file__).resolve().parent
PROJECT = FIGURES.parents[1]
RUN = "rollercoaster_20261119"
BASELINE = PROJECT / "reports" / "baselines" / RUN
FUSION = PROJECT / "reports/part3_b/video_results_20261207/evidence"
CACHE = PROJECT / "outputs" / "baselines" / RUN
FRAME = 66
BASELINES = {"da2": "DA-V2 Small", "vda": "VDA Small"}


def read_csv(name):
    with (BASELINE / name).open(newline="") as source:
        return list(csv.DictReader(source))


def residual_panels(pairs):
    with np.load(CACHE / "video/frames.npz") as source:
        rgb = source["frames"][FRAME]
    with np.load(CACHE / "rgb_flow.npz") as flows, np.load(CACHE / "masks.npz") as masks:
        valid = masks["forward_valid"][FRAME].astype(bool)
        target = grid(valid.shape) + flows["forward"][FRAME]

    fig, axes = plt.subplots(1, 3, figsize=(8.1, 1.52), layout="compressed")
    axes[0].imshow(rgb)
    axes[0].set_title(f"RGB, frame {FRAME}")
    for ax, (key, title) in zip(axes[1:], BASELINES.items()):
        prediction = np.load(CACHE / "video" / key / "predictions.npy", mmap_mode="r")
        lo, hi = np.percentile(prediction, [5, 95])
        source_depth, next_depth = ((prediction[FRAME:FRAME + 2] - lo) / (hi - lo)).astype(np.float32)
        residual = np.abs(source_depth - sample(next_depth, target))
        mean = residual[valid].mean()
        np.testing.assert_allclose(mean, float(pairs[FRAME][f"{key}_mean"]), atol=2e-7)
        colors = plt.get_cmap("inferno").with_extremes(bad="#bcbcbc")
        heatmap = ax.imshow(np.ma.array(residual, mask=~valid), cmap=colors, vmin=0, vmax=.16)
        ax.set_title(f"{title}  |  Mean {mean:.4f}")
    for ax in axes:
        ax.axis("off")
    fig.colorbar(heatmap, ax=axes[1:], extend="max", fraction=.035,
                 ticks=[0, .08, .16], label="Residual")
    fig.savefig(FIGURES / "coaster_residuals.png", dpi=290)
    plt.close(fig)


def stability_curves(pairs, filename="coaster_stability.pdf", *, residual_only=False, thin=False):
    scores = json.loads((FUSION / "scores.json").read_text())
    assert [int(row["source_frame"]) for row in pairs] == list(range(69))
    # Omit the startup pair from the plot. The first late-clip spike follows frame 56.
    start = 1
    split = 57
    fig, axes = plt.subplots(1, 3, figsize=(8.1, 1.85), layout="constrained",
                             gridspec_kw={"width_ratios": [1.05, 1.35, .83]})
    width = .65 if thin else 1.1
    for key, title in BASELINES.items():
        axes[0].plot(range(69), [float(row[f"{key}_mean"]) for row in pairs],
                     label=title, linewidth=width)
    axes[0].axvline(FRAME, color=".45", linestyle=":", linewidth=.8)
    for key, label, color, style in (
        ("raw", "Raw", "#202020", "-"),
        ("nyuv2U", "NYU-U", "#2166ac", "--"),
        ("nyuv2R", "NYU-R", "#2166ac", "-"),
        ("tumU", "TUM-U", "#b44b0c", "--"),
        ("tumR", "TUM-R", "#b44b0c", "-"),
    ):
        if residual_only and key in {"nyuv2U", "tumU"}:
            continue
        row = scores[key]
        common = np.asarray(row["pairs"]) * row["span"] / scores["raw"]["span"]
        assert len(common) == 69
        np.testing.assert_allclose(common.mean(), row["common"], atol=1e-9)
        axes[1].plot(range(start, split), common[start:split], label=label, color=color, linestyle=style, linewidth=width)
        axes[2].plot(range(split, 69), common[split:], color=color, linestyle=style, linewidth=width)
    for ax in axes:
        ax.set(xlabel="Source frame", ylabel="Mean pair residual")
        ax.grid(axis="y", alpha=.24)
    axes[0].set(title="(a) Relative depth", xlim=(0, 68), xticks=[0, 20, 40, 60, 68])
    axes[1].set(title="(b) Fusion: frames 1–56", xlim=(1, 56), xticks=[1, 14, 28, 42, 56])
    axes[2].set(title="(c) Fusion: frames 57–68", xlim=(57, 68), xticks=[57, 61, 65, 68])
    for ax in axes[1:]:
        ax.set_ylim(bottom=0)
    if thin:
        axes[1].set_ylim(0, .043)
        axes[2].set_ylim(0, .45)
    axes[0].legend(loc="upper left", frameon=False, ncol=2, fontsize=6)
    axes[1].legend(loc="upper right", frameon=False, ncol=3, fontsize=6)
    fig.savefig(FIGURES / filename)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "lines.linewidth": 1.1})
    pair_rows = read_csv("pairs.csv")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", action="store_true", help="Write two thin-line comparison previews.")
    if parser.parse_args().variants:
        stability_curves(pair_rows, "coaster_stability_residual.pdf", residual_only=True, thin=True)
        stability_curves(pair_rows, "coaster_stability_all.pdf", thin=True)
    else:
        residual_panels(pair_rows)
        stability_curves(pair_rows)
