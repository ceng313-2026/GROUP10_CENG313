"""Evaluation metric, validation split and coordinate helpers.

Owner: baseline and evaluation member.

Metric (from the competition): for each tomogram,
  - motor present, prediction within 1000 Angstrom  -> TP
  - motor present, prediction too far or -1         -> FN
  - no motor, prediction given                      -> FP
  - no motor, prediction -1                         -> TN
Then F-beta with beta = 2 (recall weighs more than precision).
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

THRESHOLD_ANGSTROM = 1000.0


def fbeta(tp, fp, fn, beta=2.0):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0:
        return 0.0
    b2 = beta**2
    return (1 + b2) * precision * recall / (b2 * precision + recall)


def score(labels, predictions, threshold=THRESHOLD_ANGSTROM, beta=2.0, return_counts=False):
    """F2 score of predictions against labels.

    labels:      DataFrame, one row per motor, columns tomo_id, z, y, x, voxel_spacing
                 (tomograms without a motor have z = y = x = -1). Output of data.load_labels.
    predictions: DataFrame, one row per tomogram, columns tomo_id, z, y, x (-1 = no motor).

    For a tomogram with several true motors, a prediction counts as correct if it is
    within the threshold of any of them.
    """
    preds = predictions.set_index("tomo_id")
    tp = fp = fn = 0
    for tomo_id, group in labels.groupby("tomo_id"):
        true_motors = group[group["z"] >= 0][["z", "y", "x"]].to_numpy(dtype=float)
        has_true = len(true_motors) > 0

        p = preds.loc[tomo_id, ["z", "y", "x"]].to_numpy(dtype=float)
        has_pred = p[0] >= 0

        if has_true and has_pred:
            spacing = group["voxel_spacing"].iloc[0]
            dist = np.linalg.norm((true_motors - p) * spacing, axis=1).min()
            if dist <= threshold:
                tp += 1
            else:
                fn += 1
        elif has_true:
            fn += 1
        elif has_pred:
            fp += 1

    result = fbeta(tp, fp, fn, beta)
    if return_counts:
        return result, {"tp": tp, "fp": fp, "fn": fn}
    return result


def split_tomograms(tomos, val_size=0.2, seed=42):
    """Train/validation split at tomogram level, stratified by has_motor.

    tomos: one row per tomogram (data.tomogram_table). Returns two lists of tomo_id.
    Splitting by tomogram keeps parts of one tomogram from landing on both sides.
    """
    train_ids, val_ids = train_test_split(
        tomos["tomo_id"],
        test_size=val_size,
        stratify=tomos["has_motor"],
        random_state=seed,
    )
    return list(train_ids), list(val_ids)


def voxel_to_angstrom(distance_voxels, voxel_spacing):
    return distance_voxels * voxel_spacing


def to_submission(predictions):
    """Rename short columns back to the competition's submission format."""
    out = predictions[["tomo_id", "z", "y", "x"]].copy()
    out.columns = ["tomo_id", "Motor axis 0", "Motor axis 1", "Motor axis 2"]
    return out


# ---------------------------------------------------------------------------
# Assignment 2 evaluation (owner: Kaan)
# Every model is scored on the same 130 validation tomograms (splits/val_ids.csv).
# Predictions have one row per tomogram: tomo_id, z, y, x (original voxels, -1 = no motor)
# and, for models with a score, a "prob" column (B2 and the CNN).
# ---------------------------------------------------------------------------

def apply_threshold(predictions, threshold, score_col="prob"):
    """Rows whose score is below the threshold become "no motor" (-1).
    Same idea as models.with_threshold, repeated here on purpose: the CNN code in
    models.py needs torch, and utils.py should work without torch."""
    out = predictions.copy()
    out.loc[out[score_col] < threshold, ["z", "y", "x"]] = -1
    return out


def prediction_distances(labels, predictions):
    """Distance in Angstrom from each tomogram's predicted point to its closest true motor.

    One row per validation tomogram that has a motor: tomo_id and dist.
    dist is NaN when the model said "no motor" (-1) for that tomogram.
    """
    motors = labels[labels["z"] >= 0]
    preds = predictions.set_index("tomo_id")
    rows = []
    for tomo_id, group in motors.groupby("tomo_id"):
        p = preds.loc[tomo_id, ["z", "y", "x"]].to_numpy(dtype=float)
        if p[0] < 0:
            # the model said "no motor": there is no distance, this tomogram counts as an FN
            dist = np.nan
        else:
            true = group[["z", "y", "x"]].to_numpy(dtype=float)
            # voxel -> Angstrom: voxel size differs per tomogram (6.5-19.7 Å), so distances must be in Å
            # .min(): the closest true motor counts, so in a tomogram with 2+ motors hitting any one is enough
            dist = np.linalg.norm((true - p) * group["voxel_spacing"].iloc[0], axis=1).min()
        rows.append({"tomo_id": tomo_id, "dist": dist})
    return pd.DataFrame(rows)


def evaluate(labels, predictions, threshold=THRESHOLD_ANGSTROM):
    """One row of the results table: F2, precision, recall, TP / FP / FN and how many
    motor tomograms have the prediction within 1000 Å and within 2000 Å."""
    f2, c = score(labels, predictions, threshold=threshold, return_counts=True)
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    dist = prediction_distances(labels, predictions)["dist"]
    # one prediction per tomogram and score() calls it a TP when dist <= 1000 Å,
    # so within_1000 always equals tp (kept as a sanity check); within_2000 shows near misses
    return {"F2": round(f2, 4), "precision": round(precision, 3), "recall": round(recall, 3),
            **c, "within_1000": int((dist <= 1000).sum()), "within_2000": int((dist <= 2000).sum()),
            "motor_tomos": len(dist)}


def results_table(labels, named_predictions):
    """evaluate() for several models: {"B0": preds, "B1": preds, ...} -> one row per model."""
    rows = [evaluate(labels, p) for p in named_predictions.values()]
    return pd.DataFrame(rows, index=list(named_predictions))


def threshold_curve(labels, predictions, score_col="prob", thresholds=None):
    """F2, precision and recall for many thresholds on the model's score.

    By default every distinct score is tried (plus 0), because the result only changes
    when the threshold passes one of them. Below the threshold the model says "no motor".
    """
    if thresholds is None:
        thresholds = np.unique(np.concatenate([[0.0], predictions[score_col].to_numpy()]))
    rows = []
    for t in thresholds:
        row = evaluate(labels, apply_threshold(predictions, t, score_col))
        rows.append({"threshold": float(t), **row})
    return pd.DataFrame(rows)

def error_table(labels, tomos, predictions, threshold):
    """One row per tomogram that says what happened to its prediction.

    predictions: raw model output with "prob" (no threshold applied).
    outcome: "found" (TP), "wrong place" (FN), "said no motor" (FN),
             "false alarm" (FP) or "correct: no motor" (TN).
    peak_dist: distance in Å from the peak to the closest true motor, also for "said no motor".
    """
    table = tomos.merge(predictions[["tomo_id", "prob"]], on="tomo_id")
    peak = prediction_distances(labels, predictions).rename(columns={"dist": "peak_dist"})
    table = table.merge(peak, on="tomo_id", how="left")

    says_motor = table["prob"] >= threshold
    near = table["peak_dist"] <= THRESHOLD_ANGSTROM
    table["outcome"] = np.select(
        [table["has_motor"] & ~says_motor, table["has_motor"] & near, table["has_motor"], says_motor],
        ["said no motor", "found", "wrong place", "false alarm"], default="correct: no motor")

    # distance of the motor to the closest side border (y or x), as a fraction of the side: 0 = border, 0.5 = middle
    motors = labels[labels["z"] >= 0]
    ry, rx = motors["y"] / motors["shape_y"], motors["x"] / motors["shape_x"]
    border = np.minimum(np.minimum(ry, 1 - ry), np.minimum(rx, 1 - rx))
    table["border"] = table["tomo_id"].map(border.groupby(motors["tomo_id"]).min())
    return table