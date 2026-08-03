"""Create presentation-ready PP-DocLayoutV3 training charts from VisualDL logs."""

from __future__ import annotations

import argparse
import csv
import json
import os.path
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


EPOCH_SIZE = 647
LOSS_TAGS = [
    "loss",
    "order_loss",
    "loss_class",
    "loss_bbox",
    "loss_giou",
    "loss_mask",
    "loss_dice",
]
DISPLAY_NAMES = {
    "loss": "Total loss",
    "order_loss": "Reading-order loss",
    "loss_class": "Classification loss",
    "loss_bbox": "Box loss",
    "loss_giou": "GIoU loss",
    "loss_mask": "Mask loss",
    "loss_dice": "Dice loss",
}

# These two evaluations were produced after training with the selected epoch-29
# model. They are included as a separate evaluation comparison, not as VisualDL
# training-log data.
FINAL_EVALUATIONS = {
    "Validation\n(2 pages)": {"AP": 0.367, "AP50": 0.596, "AP75": 0.384},
    "Held-out health\n(4 pages)": {"AP": 0.418, "AP50": 0.700, "AP75": 0.399},
}


def import_log_reader(workspace: Path):
    """Import VisualDL while redirecting its home cache into the workspace."""

    visualdl_home = workspace / "tmp" / "visualdl-home"
    visualdl_home.mkdir(parents=True, exist_ok=True)
    original_expanduser = os.path.expanduser
    os.path.expanduser = (
        lambda value: str(visualdl_home)
        if value == "~"
        else original_expanduser(value)
    )
    from visualdl.reader.reader import LogReader

    return LogReader


def scalar_values(reader, tag: str) -> list[float]:
    return [float(record.value) for record in reader.get_data("scalar", tag)]


def mean_blocks(values: list[float], blocks: int) -> list[float]:
    required = blocks * EPOCH_SIZE
    if len(values) < required:
        raise ValueError(
            f"Expected at least {required} values, but found only {len(values)}."
        )
    array = np.asarray(values[:required], dtype=np.float64)
    return array.reshape(blocks, EPOCH_SIZE).mean(axis=1).tolist()


def parse_training_history(log_dir: Path, workspace: Path):
    LogReader = import_log_reader(workspace)
    files = sorted(log_dir.glob("vdlrecords.*.log"))
    if len(files) != 3:
        raise ValueError(f"Expected three VisualDL logs, found {len(files)}.")

    parsed = []
    for path in files:
        reader = LogReader(file_path=str(path))
        tags = reader.get_tags().get("scalar", [])
        losses = scalar_values(reader, "loss")
        maps = scalar_values(reader, "bbox-mAP") if "bbox-mAP" in tags else []
        parsed.append(
            {
                "path": path,
                "reader": reader,
                "loss_count": len(losses),
                "map_count": len(maps),
            }
        )

    first = next(item for item in parsed if item["map_count"] == 1)
    long_run = max(parsed, key=lambda item: item["loss_count"])
    incomplete = next(
        item for item in parsed if item is not first and item is not long_run
    )

    completed_long_epochs = min(
        long_run["map_count"], long_run["loss_count"] // EPOCH_SIZE
    )
    if completed_long_epochs < 1:
        raise ValueError("The long training log contains no complete epochs.")

    rows: list[dict[str, float | int]] = []

    first_row: dict[str, float | int] = {"epoch": 1}
    for tag in LOSS_TAGS:
        values = scalar_values(first["reader"], tag)
        first_row[tag] = float(np.mean(values[:EPOCH_SIZE]))
    first_row["bbox_mAP"] = scalar_values(first["reader"], "bbox-mAP")[0]
    rows.append(first_row)

    block_means = {}
    for tag in LOSS_TAGS:
        block_means[tag] = mean_blocks(
            scalar_values(long_run["reader"], tag), completed_long_epochs
        )
    map_values = scalar_values(long_run["reader"], "bbox-mAP")[
        :completed_long_epochs
    ]

    for block in range(completed_long_epochs):
        row = {"epoch": block + 2}
        for tag in LOSS_TAGS:
            row[tag] = block_means[tag][block]
        row["bbox_mAP"] = map_values[block]
        rows.append(row)

    excluded = {
        "incomplete_retry_log": {
            "file": incomplete["path"].name,
            "training_iterations": incomplete["loss_count"],
            "reason": "No completed validation epoch / no bbox-mAP record.",
        },
        "initial_log_trailing_iterations": {
            "file": first["path"].name,
            "training_iterations": first["loss_count"] - EPOCH_SIZE,
            "reason": "Iterations after the first complete epoch were not paired with validation.",
        },
        "long_log_trailing_iterations": {
            "file": long_run["path"].name,
            "training_iterations": long_run["loss_count"]
            - completed_long_epochs * EPOCH_SIZE,
            "reason": "Partial epoch 30; no completed validation record.",
        },
    }
    sources = {
        "epoch_1_log": first["path"].name,
        "epochs_2_to_29_log": long_run["path"].name,
        "excluded": excluded,
    }
    return rows, sources


def set_presentation_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.8,
            "grid.alpha": 0.85,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "text.color": "#172033",
            "axes.labelcolor": "#475569",
            "xtick.color": "#64748B",
            "ytick.color": "#64748B",
        }
    )


def annotate_end(ax, x, y, text, color, offset=(8, 0)):
    ax.annotate(
        text,
        xy=(x, y),
        xytext=offset,
        textcoords="offset points",
        ha="left",
        va="center",
        color=color,
        fontweight="bold",
    )


def save_ap_chart(rows, output_dir: Path):
    epochs = np.array([row["epoch"] for row in rows])
    ap = np.array([row["bbox_mAP"] for row in rows])
    best_index = int(np.argmax(ap))

    fig, ax = plt.subplots(figsize=(13.333, 7.5), dpi=120)
    color = "#2563EB"
    ax.plot(epochs, ap, color=color, linewidth=3, marker="o", markersize=4)
    ax.scatter(
        [epochs[best_index]],
        [ap[best_index]],
        s=110,
        color="#F59E0B",
        edgecolor="white",
        linewidth=1.5,
        zorder=3,
    )
    ax.annotate(
        f"Selected best: epoch {epochs[best_index]}\nAP {ap[best_index]:.3f}",
        xy=(epochs[best_index], ap[best_index]),
        xytext=(-130, -55),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": "#64748B"},
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#CBD5E1"},
        fontsize=11,
    )
    ax.set_title("Validation AP improved across training")
    ax.set_xlabel("Completed epoch")
    ax.set_ylabel("COCO bbox AP (IoU 0.50–0.95)")
    ax.set_xlim(0.5, epochs[-1] + 1.2)
    ax.set_ylim(0, max(0.42, ap.max() + 0.04))
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(
        0.01,
        0.97,
        f"Epoch 1: {ap[0]:.3f}  →  Epoch {epochs[-1]}: {ap[-1]:.3f}",
        transform=ax.transAxes,
        va="top",
        color="#475569",
    )
    fig.tight_layout()
    fig.savefig(output_dir / "01-validation-ap-by-epoch.png", bbox_inches="tight")
    plt.close(fig)


def save_loss_chart(rows, output_dir: Path):
    epochs = np.array([row["epoch"] for row in rows])
    fig, axes = plt.subplots(1, 2, figsize=(13.333, 7.5), dpi=120)

    total = np.array([row["loss"] for row in rows])
    axes[0].plot(epochs, total, color="#7C3AED", linewidth=3)
    axes[0].scatter([epochs[0], epochs[-1]], [total[0], total[-1]], color="#7C3AED")
    annotate_end(
        axes[0], epochs[-1], total[-1], f"{total[-1]:.1f}", "#7C3AED"
    )
    axes[0].set_title("Mean total training loss")
    axes[0].set_xlabel("Completed epoch")
    axes[0].set_ylabel("Mean loss per iteration")
    axes[0].spines[["top", "right"]].set_visible(False)

    component_styles = [
        ("order_loss", "#2563EB"),
        ("loss_class", "#F59E0B"),
        ("loss_giou", "#10B981"),
        ("loss_dice", "#EF4444"),
    ]
    for tag, color in component_styles:
        values = np.array([row[tag] for row in rows])
        axes[1].plot(
            epochs, values, label=DISPLAY_NAMES[tag], color=color, linewidth=2.2
        )
    axes[1].set_title("Key loss components")
    axes[1].set_xlabel("Completed epoch")
    axes[1].set_ylabel("Mean loss per iteration")
    axes[1].spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, loc="upper right")

    fig.suptitle("PP-DocLayoutV3 training converged steadily", fontsize=18, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_dir / "02-training-loss-by-epoch.png", bbox_inches="tight")
    plt.close(fig)


def loss_reductions(rows):
    first, last = rows[0], rows[-1]
    reductions = {}
    for tag in LOSS_TAGS:
        reductions[tag] = 100.0 * (float(first[tag]) - float(last[tag])) / float(
            first[tag]
        )
    return reductions


def save_reduction_chart(rows, output_dir: Path):
    reductions = loss_reductions(rows)
    tags = [
        "loss_bbox",
        "order_loss",
        "loss_mask",
        "loss_giou",
        "loss_dice",
        "loss",
        "loss_class",
    ]
    labels = [DISPLAY_NAMES[tag] for tag in tags]
    values = [reductions[tag] for tag in tags]

    fig, ax = plt.subplots(figsize=(13.333, 7.5), dpi=120)
    y = np.arange(len(tags))
    bars = ax.barh(y, values, color="#0F766E", height=0.62)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Reduction from epoch 1 to epoch 29 (%)")
    ax.set_title("Every major loss component decreased")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", visible=False)
    for bar, value in zip(bars, values):
        ax.text(
            value + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center",
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(output_dir / "03-loss-reduction-by-component.png", bbox_inches="tight")
    plt.close(fig)


def save_evaluation_chart(output_dir: Path):
    datasets = list(FINAL_EVALUATIONS)
    metrics = ["AP", "AP50", "AP75"]
    colors = ["#2563EB", "#10B981", "#F59E0B"]
    x = np.arange(len(datasets))
    width = 0.23

    fig, ax = plt.subplots(figsize=(13.333, 7.5), dpi=120)
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        values = [FINAL_EVALUATIONS[name][metric] for name in datasets]
        bars = ax.bar(x + (i - 1) * width, values, width, label=metric, color=color)
        ax.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=4)
    ax.set_xticks(x, datasets)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("COCO bbox score")
    ax.set_title("Selected epoch-29 model: final evaluation")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(
        0.01,
        0.02,
        "Held-out health results are promising but based on only 4 pages.",
        transform=ax.transAxes,
        color="#64748B",
    )
    fig.tight_layout()
    fig.savefig(
        output_dir / "04-final-evaluation-comparison.png", bbox_inches="tight"
    )
    plt.close(fig)


def save_summary_slide(rows, output_dir: Path):
    epochs = np.array([row["epoch"] for row in rows])
    ap = np.array([row["bbox_mAP"] for row in rows])
    loss = np.array([row["loss"] for row in rows])
    reductions = loss_reductions(rows)
    best_index = int(np.argmax(ap))

    fig = plt.figure(figsize=(16, 9), dpi=120)
    grid = fig.add_gridspec(
        2, 2, left=0.06, right=0.97, top=0.88, bottom=0.10, hspace=0.38, wspace=0.28
    )
    ax_ap = fig.add_subplot(grid[0, 0])
    ax_loss = fig.add_subplot(grid[0, 1])
    ax_reduction = fig.add_subplot(grid[1, 0])
    ax_eval = fig.add_subplot(grid[1, 1])

    fig.suptitle(
        "PP-DocLayoutV3 fine-tuning results",
        x=0.06,
        y=0.965,
        ha="left",
        fontsize=25,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.06,
        0.915,
        "29 completed epochs • 647 training pages • selected checkpoint: epoch 29",
        ha="left",
        fontsize=13,
        color="#475569",
    )

    ax_ap.plot(epochs, ap, color="#2563EB", linewidth=2.8)
    ax_ap.scatter(epochs, ap, color="#2563EB", s=18)
    ax_ap.scatter(
        [epochs[best_index]], [ap[best_index]], color="#F59E0B", s=95, zorder=3
    )
    ax_ap.annotate(
        f"Best {ap[best_index]:.3f}",
        (epochs[best_index], ap[best_index]),
        xytext=(-58, -30),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": "#64748B"},
        fontweight="bold",
    )
    ax_ap.set_title("Validation AP by epoch", loc="left")
    ax_ap.set_xlabel("Epoch")
    ax_ap.set_ylabel("COCO bbox AP")
    ax_ap.set_ylim(0, 0.42)

    ax_loss.plot(epochs, loss, color="#7C3AED", linewidth=2.8)
    ax_loss.fill_between(epochs, loss, color="#7C3AED", alpha=0.10)
    ax_loss.annotate(
        f"{loss[0]:.1f}",
        (epochs[0], loss[0]),
        xytext=(4, 8),
        textcoords="offset points",
    )
    ax_loss.annotate(
        f"{loss[-1]:.1f}",
        (epochs[-1], loss[-1]),
        xytext=(-38, 8),
        textcoords="offset points",
        fontweight="bold",
    )
    ax_loss.set_title("Mean total training loss", loc="left")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Mean loss")

    reduction_tags = [
        "loss_bbox",
        "order_loss",
        "loss_mask",
        "loss_giou",
        "loss",
    ]
    labels = [
        "Order loss" if tag == "order_loss" else DISPLAY_NAMES[tag]
        for tag in reduction_tags
    ]
    values = [reductions[tag] for tag in reduction_tags]
    y = np.arange(len(labels))
    bars = ax_reduction.barh(y, values, color="#0F766E", height=0.58)
    ax_reduction.set_yticks(y, labels)
    ax_reduction.invert_yaxis()
    ax_reduction.set_xlim(0, 100)
    ax_reduction.set_xlabel("Reduction (%)")
    ax_reduction.set_title("Loss reduction, epoch 1 → 29", loc="left")
    ax_reduction.grid(axis="y", visible=False)
    for bar, value in zip(bars, values):
        ax_reduction.text(
            value + 1,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center",
            fontweight="bold",
            fontsize=10,
        )

    datasets = list(FINAL_EVALUATIONS)
    metrics = ["AP", "AP50", "AP75"]
    colors = ["#2563EB", "#10B981", "#F59E0B"]
    x = np.arange(len(datasets))
    width = 0.23
    for index, (metric, color) in enumerate(zip(metrics, colors)):
        values = [FINAL_EVALUATIONS[name][metric] for name in datasets]
        bars = ax_eval.bar(
            x + (index - 1) * width, values, width, label=metric, color=color
        )
        ax_eval.bar_label(
            bars, labels=[f"{value:.2f}" for value in values], padding=3, fontsize=9
        )
    ax_eval.set_xticks(x, datasets)
    ax_eval.set_ylim(0, 0.8)
    ax_eval.set_ylabel("Score")
    ax_eval.set_title("Selected checkpoint evaluation", loc="left")
    ax_eval.legend(frameon=False, ncol=3, loc="upper left", fontsize=9)

    for ax in [ax_ap, ax_loss, ax_reduction, ax_eval]:
        ax.spines[["top", "right"]].set_visible(False)

    fig.text(
        0.06,
        0.035,
        "Source: VisualDL training records. Incomplete retry and partial epoch-30 iterations were excluded. "
        "Held-out health evaluation contains 4 pages.",
        color="#64748B",
        fontsize=10,
    )
    fig.savefig(
        output_dir / "pp-doclayout-v3-training-summary-16x9.png",
        facecolor="white",
    )
    plt.close(fig)


def write_outputs(rows, sources, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "training-metrics-by-epoch.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["epoch", "bbox_mAP", *LOSS_TAGS]
        )
        writer.writeheader()
        writer.writerows(rows)

    reductions = loss_reductions(rows)
    best_row = max(rows, key=lambda row: row["bbox_mAP"])
    summary = {
        "completed_epochs": len(rows),
        "epoch_size_iterations": EPOCH_SIZE,
        "best_epoch": int(best_row["epoch"]),
        "best_validation_bbox_mAP": best_row["bbox_mAP"],
        "epoch_1_validation_bbox_mAP": rows[0]["bbox_mAP"],
        "absolute_AP_improvement": best_row["bbox_mAP"] - rows[0]["bbox_mAP"],
        "epoch_1_mean_total_loss": rows[0]["loss"],
        "epoch_29_mean_total_loss": rows[-1]["loss"],
        "total_loss_reduction_percent": reductions["loss"],
        "loss_reduction_percent": {
            DISPLAY_NAMES[tag]: value for tag, value in reductions.items()
        },
        "final_evaluations": FINAL_EVALUATIONS,
        "sources": sources,
    }
    (output_dir / "training-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    readme = f"""PP-DocLayoutV3 training visuals
=================================

Presentation headline
---------------------
The selected epoch-29 checkpoint reached validation bbox AP {best_row['bbox_mAP']:.3f},
up from {rows[0]['bbox_mAP']:.3f} at epoch 1. Mean total training loss fell
{reductions['loss']:.1f}% from {rows[0]['loss']:.1f} to {rows[-1]['loss']:.1f}.

Files
-----
- pp-doclayout-v3-training-summary-16x9.png: single-slide summary.
- 01-validation-ap-by-epoch.png: validation AP learning curve.
- 02-training-loss-by-epoch.png: total and component losses.
- 03-loss-reduction-by-component.png: loss reduction bar chart.
- 04-final-evaluation-comparison.png: selected-model validation/test comparison.
- training-metrics-by-epoch.csv: source table for PowerPoint/Excel.
- training-summary.json: machine-readable summary and exclusions.

Data handling
-------------
Only completed epochs with validation AP were plotted. The incomplete retry log,
12 trailing iterations in the initial log, and 378 partial epoch-30 iterations
were excluded. The held-out health result is based on only four pages, so it is
evidence of promise rather than a broad generalization estimate.
"""
    (output_dir / "README.txt").write_text(readme, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("drive-download-20260731T034707Z-1-001"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/pp_doclayout_v3_training_results"),
    )
    args = parser.parse_args()

    workspace = Path.cwd()
    rows, sources = parse_training_history(args.log_dir.resolve(), workspace)
    output_dir = args.output_dir.resolve()
    write_outputs(rows, sources, output_dir)
    set_presentation_style()
    save_ap_chart(rows, output_dir)
    save_loss_chart(rows, output_dir)
    save_reduction_chart(rows, output_dir)
    save_evaluation_chart(output_dir)
    save_summary_slide(rows, output_dir)

    best = max(rows, key=lambda row: row["bbox_mAP"])
    print(f"Created presentation visuals in: {output_dir}")
    print(
        f"Best completed epoch: {best['epoch']} | "
        f"validation bbox AP: {best['bbox_mAP']:.6f}"
    )
    print(
        f"Mean total loss: {rows[0]['loss']:.3f} -> {rows[-1]['loss']:.3f} "
        f"({loss_reductions(rows)['loss']:.1f}% reduction)"
    )


if __name__ == "__main__":
    main()
