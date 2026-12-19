"""Training loop for the 3D U-Net heatmap model (Assignment 2).

Owner: Salih (model and training).

The loop does not know how patches are made. It takes any PyTorch Dataset whose
items are (patch, target):
    patch  : float tensor (1, z, y, x), normalized volume patch (models.normalize_volume)
    target : float tensor (1, z, y, x), Gaussian heatmap, 1 at a motor center, 0 far away
Yasin's Dataset in src/data.py will give exactly this.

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
from torch.utils.data import DataLoader

from src import models, utils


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
          patch=(32, 96, 96), num_workers=2, device=None, seed=42):
    """Train the U-Net and keep the epoch with the best validation F2.

    val_tomos : one row per validation tomogram (needs tomo_id)
    val_labels: one row per motor of the validation tomograms (data.load_labels rows)
    volume_dir: folder with the downsampled <tomo_id>.npz files
    pos_weight: >1 makes missing the motor cost more than a false bright spot
                (the motor is a very small part of a patch).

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

    history, best_f2 = [], -1.0
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, loader, optimizer, loss_fn, device)
        row = {"epoch": epoch, "train_loss": train_loss,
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
                                    "patch": list(patch), "seed": seed},
                       "history": history}, f, indent=1)
        print(f"epoch {epoch:2d}  loss {train_loss:.4f}  val F2 {row['val_f2']:.3f}"
              f"  thr {row['threshold']:.2f}  tp {row['tp']} fp {row['fp']} fn {row['fn']}"
              f"  {row['seconds']}s" + ("  *best*" if row["best"] else ""))
    return history


def load_best(out_dir="runs/cnn_v1", device="cpu"):
    """Load the saved best weights into a new UNet3D and read the history."""
    out_dir = Path(out_dir)
    model = models.UNet3D()
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    with open(out_dir / "history.json") as f:
        return model, json.load(f)
