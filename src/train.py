"""Training loop for the 3D U-Net heatmap model (Assignment 2).

Owner: Salih (model and training).

The loop does not know how patches are made. It takes any PyTorch Dataset whose
items are (patch, target):
    patch  : float tensor (1, z, y, x), normalized volume patch (models.normalize_volume)
    target : float tensor (1, z, y, x), Gaussian heatmap, 1 at a motor center, 0 far away
Yasin's Dataset in src/data.py (MotorPatchDataset) gives exactly this.

After every epoch the model predicts all validation tomograms with the sliding
window (models.HeatmapCNN), we pick the threshold with the best F2 (utils.score),
and keep the weights of the best epoch. The history of every epoch goes to a JSON
file, so the notebook can draw the loss and F2 curves without training again.
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage
from torch.utils.data import DataLoader

from src import data, models, utils


def set_seed(seed=42):
    """Same seed -> same random patches and same starting weights, so runs can be compared."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    """One pass over the training patches. Returns the mean loss."""
    model.train()
    total, n = 0.0, 0
    for patch, target in loader:
        patch = patch.to(device, dtype=torch.float32)
        target = target.to(device, dtype=torch.float32)
        optimizer.zero_grad()
        loss = loss_fn(model(patch), target)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(patch)
        n += len(patch)
    return total / max(n, 1)


def best_threshold(preds, labels):
    """Try every useful threshold and return the one with the best F2.

    preds: tomo_id, z, y, x, prob (output of HeatmapCNN.predict, before any threshold).
    The result only changes when the threshold passes a prob value, so we try the
    middle point between every two neighbouring prob values, plus 0 (keep all) and
    a value above 1 (keep none). A middle point never sits exactly on a prob, so a
    tomogram is never dropped by a tiny rounding difference, and on new data the
    threshold has some room on both sides.
    Returns (threshold, f2, counts).
    """
    probs = sorted(set(preds["prob"]))
    middles = [(a + b) / 2 for a, b in zip(probs[:-1], probs[1:])]
    candidates = [0.0] + middles + [1.01]
    best = (0.0, -1.0, None)
    for t in candidates:
        f2, counts = utils.score(labels, models.with_threshold(preds, t), return_counts=True)
        if f2 > best[1]:
            best = (float(t), float(f2), counts)
    return best


def validate(model, val_tomos, val_labels, volume_dir, patch, device):
    """Predict every validation tomogram and score it with the best threshold."""
    predictor = models.HeatmapCNN(model, volume_dir, patch=patch, device=device)
    preds = predictor.predict(val_tomos)
    t, f2, counts = best_threshold(preds, val_labels)
    return {"val_f2": f2, "threshold": t, **counts,
            "mean_prob": float(preds["prob"].mean())}


def train(model, train_set, val_tomos, val_labels, volume_dir, out_dir="runs/cnn_v1",
          epochs=30, batch_size=4, lr=1e-3, weight_decay=1e-4, pos_weight=1.0,
          patch=(32, 96, 96), num_workers=2, device=None, seed=42, lr_schedule=None,
          max_hours=None):
    """Train the U-Net and keep the epoch with the best validation F2.

    val_tomos : one row per validation tomogram (needs tomo_id)
    val_labels: one row per motor of the validation tomograms (data.load_labels rows)
    volume_dir: folder with the downsampled <tomo_id>.npz files
    pos_weight: >1 makes missing the motor cost more than a false bright spot
                (the motor is a very small part of a patch).
    lr_schedule: None = same lr in every epoch (v1). "cosine" = lr goes down slowly to 0 until
                 the last epoch, so the last epochs change the weights less and F2 is more stable.
    max_hours : if given, training stops after the epoch that passes this time
                (Kaggle stops a run after 12 hours, so the saved best.pt is not lost).

    Writes out_dir/best.pt (weights) and out_dir/history.json (one row per epoch).
    Returns the history list.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = model.to(device)
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                        num_workers=num_workers, drop_last=True)
    if len(loader) == 0:
        # otherwise the loop would silently train nothing and report loss 0
        raise ValueError(f"train_set has {len(train_set)} items, fewer than one batch ({batch_size})")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight), device=device))
    scheduler = None
    if lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif lr_schedule is not None:
        raise ValueError(f"unknown lr_schedule: {lr_schedule}")

    history, best_f2, train_start = [], -1.0, time.time()
    for epoch in range(1, epochs + 1):
        start = time.time()
        epoch_lr = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(model, loader, optimizer, loss_fn, device)
        if scheduler is not None:
            scheduler.step()
        row = {"epoch": epoch, "train_loss": train_loss, "lr": epoch_lr,
               **validate(model, val_tomos, val_labels, volume_dir, patch, device)}
        row["seconds"] = round(time.time() - start, 1)
        row["best"] = row["val_f2"] > best_f2
        if row["best"]:
            best_f2 = row["val_f2"]
            torch.save(model.state_dict(), out_dir / "best.pt")
        history.append(row)
        with open(out_dir / "history.json", "w") as f:
            json.dump({"settings": {"epochs": epochs, "batch_size": batch_size, "lr": lr,
                                    "weight_decay": weight_decay, "pos_weight": pos_weight,
                                    "patch": list(patch), "seed": seed,
                                    "lr_schedule": lr_schedule, "max_hours": max_hours},
                       "history": history}, f, indent=1)
        print(f"epoch {epoch:2d}  loss {train_loss:.4f}  val F2 {row['val_f2']:.3f}"
              f"  thr {row['threshold']:.2f}  tp {row['tp']} fp {row['fp']} fn {row['fn']}"
              f"  {row['seconds']}s" + ("  *best*" if row["best"] else ""))
        if max_hours is not None and time.time() - train_start > max_hours * 3600:
            print(f"time limit {max_hours} h reached, training stopped after epoch {epoch}")
            break
    return history


def load_best(out_dir="runs/cnn_v1", device="cpu"):
    """Load the saved best weights into a new UNet3D and read the history."""
    out_dir = Path(out_dir)
    model = models.UNet3D()
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    with open(out_dir / "history.json") as f:
        return model, json.load(f)


# --- Hard negative fine-tuning -------------------------------------------------
# Error analysis on val (21 Dec) showed: in 21 of 23 missed motors the motor is bright in the
# heatmap, but another wrong spot is brighter. Because of this, places where the trained model
# gives a wrong bright spot on TRAIN tomograms are found, and the model is trained a bit more
# with patches cut at these places ("no motor here").
# On val with 8-view TTA this raised F2 from 0.635 to 0.667 (fp 52 -> 20, tp 50 -> 48).
def mine_hard_negatives(model, tomos, labels, volume_dir, patch=(32, 96, 96), per_tomo=5,
                        min_prob=0.02, min_dist_A=1500.0, device="cpu"):
    """Wrong bright spots of the model on the given (train) tomograms.

    For every tomogram the heatmap is predicted (no TTA), local maxima are found, and the
    per_tomo brightest ones that are farther than min_dist_A from every true motor are kept.
    Returns {tomo_id: array (n, 3)} with small-volume coordinates (z, y, x)."""
    out = {}
    for row in tomos.itertuples():
        vol, meta = data.load_downsampled(Path(volume_dir) / f"{row.tomo_id}.npz")
        f = meta["factor"]
        heat = models.predict_heatmap(model, models.normalize_volume(vol), patch=patch,
                                      overlap=0.5, device=device)
        peaks = np.argwhere((ndimage.maximum_filter(heat, size=5) == heat) & (heat >= min_prob))
        peaks = peaks[np.argsort(-heat[tuple(peaks.T)])]
        g = labels[(labels["tomo_id"] == row.tomo_id) & (labels["z"] >= 0)]
        true = g[["z", "y", "x"]].to_numpy(dtype=float)
        keep = []
        for p in peaks:
            orig = p * f + f // 2                     # same mapping as models.to_original
            if len(true) and np.linalg.norm((true - orig) * row.voxel_spacing, axis=1).min() < min_dist_A:
                continue
            keep.append(p)
            if len(keep) == per_tomo:
                break
        out[row.tomo_id] = np.array(keep, dtype=float).reshape(-1, 3)
    return out


class HardNegativePatchDataset(data.MotorPatchDataset):
    """MotorPatchDataset, but hard_fraction of the items are cut around a hard negative
    (a wrong bright spot of the model). The target is still the true heatmap of that crop,
    so if a real motor is inside the crop it is still 1 there. The other items are the same
    as MotorPatchDataset (pos_fraction of them centred on a motor, the rest random)."""

    def __init__(self, labels, tomo_ids, volume_dir, hard_negatives, hard_fraction=0.3, **kwargs):
        tomo_ids = list(tomo_ids)
        super().__init__(labels, tomo_ids, volume_dir, **kwargs)
        self.hard_fraction = hard_fraction
        self.hard = [(t, c) for t, tomo_id in enumerate(tomo_ids)
                     for c in hard_negatives.get(tomo_id, np.zeros((0, 3)))]

    def sample(self, rng):
        if not self.hard or rng.random() >= self.hard_fraction:
            return super().sample(rng)
        t, center = self.hard[int(rng.integers(len(self.hard)))]
        vol = self.vols[t]
        # margin of MotorPatchDataset keeps the spot away from the crop edge
        corner = [self._corner(rng, s, p, center[i])
                  for i, (s, p) in enumerate(zip(vol.shape, self.patch))]
        (z0, y0, x0), (pz, py, px) = corner, self.patch
        mean, std = self.stats[t]
        x = (vol[z0:z0 + pz, y0:y0 + py, x0:x0 + px].astype(np.float32) - mean) / std
        y = data.gaussian_heatmap(self.patch, self.motors[t] - np.array(corner), self.sigma)
        if self.augment:                              # same augmentation as MotorPatchDataset
            if rng.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            if rng.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, :, ::-1]
            if py == px:
                k = int(rng.integers(4))
                x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k, axes=(1, 2))
            x = x * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1)
        return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(y, dtype=np.float32)


def merge_hard_negatives(old, new, min_gap=2, max_new=None):
    """Next round of hard negative mining: the spots of the earlier rounds (old) are kept, so the
    model does not go back to its old mistakes, and the new spots are added. A new spot that is
    within min_gap small voxels (on every axis) of a spot already kept is not added again.
    max_new: if given, at most this many new spots are added per tomogram (new is sorted from
    brightest to dimmest by mine_hard_negatives, so the brightest ones are kept).
    old, new: {tomo_id: array (n, 3)}. Returns the merged dict in the same form.
    8x round 2 (min_gap 2): val F2 with 8-view TTA 0.667 -> 0.681, Kaggle private 0.287 -> 0.359.
    4x rounds used min_gap 4 (same size in original voxels) and max_new 5."""
    hard = {}
    for k in set(old) | set(new):
        kept = list(old.get(k, np.zeros((0, 3))))
        added = 0
        for p in new.get(k, np.zeros((0, 3))):
            if max_new is not None and added == max_new:
                break
            if not any(np.abs(p - q).max() <= min_gap for q in kept):
                kept.append(p)
                added += 1
        hard[k] = np.array(kept, dtype=float).reshape(-1, 3)
    return hard


def rescale_hard_negatives(hard, from_factor, to_factor):
    """Hard negative spots found on one downsampled volume (e.g. 8x) are moved to another
    downsampling (e.g. 4x): small coordinate -> original voxel (same as models.to_original)
    -> small coordinate of the other volume (data.to_small).
    The 4x model was trained from the start with the 8x round 2 spots moved like this."""
    return {k: data.to_small(np.asarray(v, dtype=float).reshape(-1, 3) * from_factor + from_factor // 2,
                             to_factor)
            for k, v in hard.items()}
