"""EDA and evaluation plotting helpers.

Owner: EDA member.

Keep each figure in its own function so the notebook only calls it, e.g.
    plots.motor_position_histograms(labels)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path


def class_balance(tomos, ax=None):
    """Bar chart of tomograms with and without a motor."""
    ax = ax or plt.gca()
    counts = tomos["has_motor"].map({True: "motor", False: "no motor"}).value_counts()
    ax.bar(counts.index, counts.values)
    ax.set_ylabel("tomograms")
    ax.set_title("Tomograms with and without a motor")
    return ax


def voxel_spacing(tomos, ax=None):
    """Bar chart of how many tomograms have each voxel spacing."""
    ax = ax or plt.gca()
    counts = tomos["voxel_spacing"].value_counts().sort_index()
    counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Voxel spacing (Å)")
    ax.set_ylabel("Number of tomograms")
    ax.set_title("Voxel spacing of the training tomograms")
    return ax


def tomogram_sizes(tomos):
    """Tomogram size along z, y and x: one bar chart per axis."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["shape_z", "shape_y", "shape_x"]):
        tomos[col].value_counts().sort_index().plot(kind="bar", ax=ax)
        ax.set_title(col)
        ax.set_xlabel("Size (voxels)")
        ax.set_ylabel("Number of tomograms")
    fig.tight_layout()
    return fig

def normalized_positions(labels):
    """Motors only, with positions divided by tomogram size (0 = first voxel, 1 = last)."""
    motors = labels[labels["has_motor"]].copy()
    for axis in ["z", "y", "x"]:
        motors[f"{axis}_norm"] = motors[axis] / motors[f"shape_{axis}"]
    return motors


def position_histograms(labels):
    """Histograms of normalized motor positions along z, y and x."""
    motors = normalized_positions(labels)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, axis in zip(axes, ["z", "y", "x"]):
        ax.hist(motors[f"{axis}_norm"], bins=20, range=(0, 1))
        ax.set_title(f"{axis} (normalized)")
        ax.set_xlabel("Position / tomogram size")
        ax.set_ylabel("Number of motors")
    fig.tight_layout()
    return fig


def position_yx(labels, ax=None):
    """Top view: normalized motor positions in the y-x plane, with B1's mean position."""
    ax = ax or plt.gca()
    motors = normalized_positions(labels)
    ax.scatter(motors["x_norm"], motors["y_norm"], s=10, alpha=0.5, label="motors")
    ax.scatter(motors["x_norm"].mean(), motors["y_norm"].mean(),
               color="red", marker="x", s=150, label="mean position (B1 prediction)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("x / tomogram size")
    ax.set_ylabel("y / tomogram size")
    ax.set_title("Motor positions, top view (normalized)")
    ax.legend()
    return ax


def distances_to_mean(labels):
    """Distance in Å from each motor to B1's prediction (mean normalized position scaled to its tomogram)."""
    motors = normalized_positions(labels)
    squared = 0
    for axis in ["z", "y", "x"]:
        predicted = motors[f"{axis}_norm"].mean() * motors[f"shape_{axis}"]   # B1's guess, in voxels
        diff = (motors[axis] - predicted) * motors["voxel_spacing"]            # difference, in Å
        squared = squared + diff ** 2
    return np.sqrt(squared)


def distance_to_mean_hist(labels, threshold=1000, ax=None):
    """Histogram of motor distances to B1's prediction, with the 1000 Å threshold."""
    ax = ax or plt.gca()
    dist = distances_to_mean(labels)
    ax.hist(dist, bins=40)
    ax.axvline(threshold, color="red", linestyle="--", label=f"{threshold} Å threshold")
    ax.set_xlabel("Distance to B1's prediction (Å)")
    ax.set_ylabel("Number of motors")
    ax.set_title("How far is each motor from B1's prediction?")
    ax.legend()
    return ax


def load_examples(folder):
    """Read every .npz file in the examples/ folder of our Kaggle dataset into {tomo_id: {key: array}}."""
    examples = {}
    for path in sorted(Path(folder).glob("*.npz")):
        with np.load(path) as f:
            examples[path.stem] = {key: f[key] for key in f.files}
    return examples


def motor_vs_no_motor(motor_example, no_motor_example, voxel_spacing, threshold=1000):
    """Slice through a motor (red circle = `threshold` Å around it) next to a slice without a motor."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    z, y, x = motor_example["motor_zyx"]
    axes[0].imshow(motor_example["motor_slice"], cmap="gray")
    axes[0].add_patch(plt.Circle((x, y), threshold / voxel_spacing, color="red", fill=False, linewidth=1.5))
    axes[0].set_title(f"With a motor (slice z = {z}); red circle = {threshold} Å")
    axes[1].imshow(no_motor_example["middle_slice"], cmap="gray")
    axes[1].set_title("Without a motor (middle slice)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    return fig


def crop_grid(examples, ncols=6):
    """Close-up (192 x 192 voxels) of every motor example; the motor is at the centre of each crop."""
    motors = [(name, e) for name, e in examples.items() if "crops" in e]
    nrows = int(np.ceil(len(motors) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.5 * ncols, 2.7 * nrows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, e) in zip(axes.flat, motors):
        middle = min(4, e["motor_zyx"][0])          # the crop slice that contains the motor
        ax.imshow(e["crops"][middle], cmap="gray")
        ax.set_title(name, fontsize=9)
    fig.tight_layout()
    return fig


def full_vs_downsampled(example, volume, factor=8):
    """The same motor at full resolution and in the downsampled volume, covering the same physical area."""
    z, y, x = example["motor_zyx"]
    crop = example["crops"][min(4, z)]
    half = crop.shape[0] // (2 * factor)            # 192 voxels / 8 = 24, so 12 on each side
    sz, sy, sx = z // factor, y // factor, x // factor
    small = volume[sz, max(0, sy - half):sy + half, max(0, sx - half):sx + half]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(crop, cmap="gray")
    axes[0].set_title(f"Full resolution ({crop.shape[0]} x {crop.shape[1]} voxels)")
    axes[1].imshow(small, cmap="gray")
    axes[1].set_title(f"Downsampled {factor}x ({small.shape[0]} x {small.shape[1]} voxels)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    return fig


def intensity_histograms(examples, ax=None):
    """Pixel intensity distribution of each example slice: red = with a motor, blue = without."""
    ax = ax or plt.gca()
    for e in examples.values():
        has_motor = "crops" in e
        image = e["motor_slice"] if has_motor else e["middle_slice"]
        ax.hist(image.ravel(), bins=64, range=(0, 255), density=True, histtype="step",
                color="tab:red" if has_motor else "tab:blue", alpha=0.7)
    ax.plot([], [], color="tab:red", label="with a motor")
    ax.plot([], [], color="tab:blue", label="without a motor")
    ax.set_xlabel("Pixel intensity (0-255)")
    ax.set_ylabel("Density")
    ax.set_title("Intensity distribution of the example slices")
    ax.legend()
    return ax

# ---------------------------------------------------------------------------
# Assignment 2: evaluation plots (owner: Kaan)
# Inputs come from src/utils.py: threshold_curve() and prediction_distances().
# Each model keeps the same color in every plot.
# ---------------------------------------------------------------------------

MODEL_COLORS = {"B1": "#257de0", "B2": "#f47230", "CNN": "#00b894"}


def _row_at(curve, threshold):
    """Row of a threshold_curve() table that is in effect for this threshold.

    Predictions with prob < threshold become "no motor", so the result is the same as
    for the smallest tried threshold that is >= this one."""
    later = curve[curve["threshold"] >= threshold]
    return later.iloc[0] if len(later) else curve.iloc[-1]


def _threshold_text(threshold):
    return "no threshold" if threshold == 0 else f"threshold {threshold:.3f}"


def threshold_f2(curves, chosen=None, ax=None):
    """F2 on validation against the threshold on the model score, one line per model.

    curves: {"B2": utils.threshold_curve(...), "CNN": ...}
    chosen: {"CNN": 0.137, ...} marks the threshold each model really uses.
    """
    ax = ax or plt.gca()
    chosen = chosen or {}
    for name, curve in curves.items():
        color = MODEL_COLORS.get(name)
        # the F2 of a tried threshold holds for every threshold just below it -> step "pre"
        ax.step(curve["threshold"], curve["F2"], where="pre", color=color, linewidth=2, label=name)
        if name in chosen:
            row = _row_at(curve, chosen[name])
            ax.plot(chosen[name], row["F2"], "o", color=color, markersize=9, markeredgecolor="white")
            ax.annotate(f"{name}: F2 {row['F2']:.3f} ({_threshold_text(chosen[name])})",
                        (chosen[name], row["F2"]), xytext=(10, 8), textcoords="offset points")
    ax.set_xlabel("Threshold on the model score (prob)")
    ax.set_ylabel("F2 on validation")
    ax.set_ylim(0, 1)
    ax.set_title("F2 for every threshold (130 validation tomograms)")
    ax.legend()
    return ax


def precision_recall(curves, chosen=None, ax=None):
    """Precision against recall for every threshold, one line per model.

    Recall counts only predictions within 1000 Å, so it can stay below 1 even at
    threshold 0: a motor that is found in the wrong place is still a miss.
    """
    ax = ax or plt.gca()
    chosen = chosen or {}
    for name, curve in curves.items():
        color = MODEL_COLORS.get(name)
        ax.plot(curve["recall"], curve["precision"], color=color, linewidth=2, label=name)
        if name in chosen:
            row = _row_at(curve, chosen[name])
            ax.plot(row["recall"], row["precision"], "o", color=color, markersize=9, markeredgecolor="white")
            right_side = row["recall"] > 0.5  # keep the label inside the plot
            ax.annotate(f"{name} ({_threshold_text(chosen[name])})", (row["recall"], row["precision"]),
                        xytext=(-10, -18) if right_side else (10, -4), textcoords="offset points",
                        ha="right" if right_side else "left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Recall (motors found within 1000 Å)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision and recall for every threshold")
    ax.legend(loc="lower right")
    return ax


def distance_histograms(distances, threshold=1000):
    """Histogram of the distance from each prediction to the closest true motor, one panel per model.

    distances: {"B1": utils.prediction_distances(...), ...} (motor tomograms only).
    The x axis is logarithmic, because the distances go from ~30 Å to ~10000 Å.
    """
    fig, axes = plt.subplots(1, len(distances), figsize=(5 * len(distances), 3.8),
                             sharex=True, sharey=True, squeeze=False)
    bins = np.logspace(1, np.log10(20000), 31)  # 10 Å ... 20000 Å
    for ax, (name, table) in zip(axes[0], distances.items()):
        dist = table["dist"].dropna()
        no_motor = table["dist"].isna().sum()  # the model said "no motor"
        ax.hist(dist.clip(upper=bins[-1]), bins=bins, color=MODEL_COLORS.get(name))
        ax.axvline(threshold, color="#191919", linestyle="--", linewidth=1)
        ax.set_xscale("log")
        title = f"{name}: {(dist <= threshold).sum()} of {len(table)} within {threshold} Å"
        if no_motor:
            title += f"\n({no_motor} predicted as no motor)"
        ax.set_title(title)
        ax.set_xlabel("Distance to the closest motor (Å)")
    top = axes[0][0].get_ylim()[1]
    for ax in axes[0]:
        ax.text(threshold * 1.12, top * 0.95, f"{threshold} Å", va="top", fontsize=9)
    axes[0][0].set_ylabel("Motor tomograms")
    fig.tight_layout()
    return fig

OUTCOME_COLORS = {"found": "#00b894", "wrong place": "#f47230", "said no motor": "#257de0"}


def error_breakdown(errors):
    """Found and missed motors by voxel spacing, number of motors and distance to the side border.

    errors: utils.error_table(...); only tomograms with a motor are drawn.
    """
    m = errors[errors["has_motor"]]
    groups = {
        "Voxel spacing (Å)": m["voxel_spacing"].round(0).astype(int),
        "Motors in the tomogram": m["n_motors"],
        "Distance of the motor to the side border\n(fraction of the side)":
            pd.cut(m["border"], [0, 0.1, 0.2, 0.3, 0.5], labels=["0-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.5"]),
    }
    fig, axes = plt.subplots(1, len(groups), figsize=(15, 4.2), sharey=True)
    for ax, (title, key) in zip(axes, groups.items()):
        counts = pd.crosstab(key, m["outcome"]).reindex(columns=list(OUTCOME_COLORS), fill_value=0)
        x, bottom = np.arange(len(counts)), np.zeros(len(counts))
        for name, color in OUTCOME_COLORS.items():
            ax.bar(x, counts[name], 0.6, bottom=bottom, color=color, edgecolor="white", linewidth=1.5, label=name)
            bottom += counts[name].to_numpy()
        for i, (found, total) in enumerate(zip(counts["found"], bottom)):
            ax.text(i, total + 0.8, f"{found} of {total:.0f}", ha="center")
        ax.set_xticks(x, counts.index)
        ax.set_xlabel(title)
        ax.set_ylim(0, 75)
    axes[0].set_ylabel("Motor tomograms")
    axes[0].legend(title="Prediction", loc="upper right")
    fig.suptitle("Where the final model finds and misses the motor (label: found of all)")
    fig.tight_layout()
    return fig


def heatmap_examples(examples):
    """One column per tomogram: the slice of the predicted peak (top) and the heatmap on it (bottom).

    examples: list of dicts with title, vol, heat, peak (z, y, x) and motors (n, 3), all in small voxels.
    The true motors are drawn on the peak slice, and their own slice is written next to them.
    """
    fig, axes = plt.subplots(2, len(examples), figsize=(4 * len(examples), 8.6),
                             squeeze=False, layout="constrained")
    for col, e in enumerate(examples):
        z, y, x = e["peak"]
        img = e["vol"][z]
        low, high = np.percentile(img, [1, 99])
        for ax in axes[:, col]:
            ax.imshow(img, cmap="gray", vmin=low, vmax=high)
            ax.plot(x, y, "o", ms=16, mfc="none", mec="#f47230", mew=2, label="predicted peak")
            for i, (mz, my, mx) in enumerate(e["motors"]):
                ax.plot(mx, my, "s", ms=16, mfc="none", mec="#19c3ff", mew=2, label="true motor" if i == 0 else None)
                ax.annotate(f"z={mz:.0f}", (mx, my), xytext=(0, 13), textcoords="offset points",
                            color="#19c3ff", ha="center")
            ax.set_axis_off()
        # the heatmap is shown as its maximum over all slices, so a motor in another slice is visible too
        im = axes[1, col].imshow(e["heat"].max(axis=0), cmap="magma", vmin=0, vmax=0.5, alpha=0.75)
        axes[0, col].set_title(f"{e['title']}\npeak slice z={z}", fontsize=10)
        axes[1, col].set_title("heatmap (max over all slices)", fontsize=10)
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.colorbar(im, ax=axes[1, :], shrink=0.7, label="heatmap value")
    return fig