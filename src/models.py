"""Baseline models.

Owner: baseline and evaluation member.

Every model has the same interface:
    model.fit(labels)            labels = output of data.load_labels (train part only)
    model.predict(tomos)         tomos = one row per tomogram with tomo_id, shape_z, shape_y, shape_x
                                 returns DataFrame tomo_id, z, y, x  (-1 = no motor)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import uniform_filter

from src import data


class NoMotorBaseline:
    """B0: always predict "no motor". F2 = 0, the lower bound."""

    def fit(self, labels):
        return self

    def predict(self, tomos):
        out = tomos[["tomo_id"]].copy()
        out["z"] = out["y"] = out["x"] = -1
        return out


class MeanPositionBaseline:
    """B1: always predict a motor at the mean normalized position of training motors.

    Position is normalized by the tomogram shape (z / shape_z etc.) because tomograms
    have different sizes, then scaled back to each test tomogram's shape.
    """

    def fit(self, labels):
        motors = labels[labels["z"] >= 0]
        self.mean_ = {
            axis: (motors[axis] / motors[f"shape_{axis}"]).mean() for axis in ("z", "y", "x")
        }
        return self

    def predict(self, tomos):
        out = tomos[["tomo_id"]].copy()
        for axis in ("z", "y", "x"):
            out[axis] = (self.mean_[axis] * tomos[f"shape_{axis}"]).round().astype(int)
        return out


# ---------------------------------------------------------------------------
# B2: classical ML patch classifier + sliding window on the 8x downsampled volumes
# ---------------------------------------------------------------------------

def normalize_volume(vol):
    """Make mean 0 and std 1 for one tomogram.
    Some tomograms are brighter than others, this removes that difference."""
    vol = vol.astype(np.float32)
    return (vol - vol.mean()) / (vol.std() + 1e-6)


def patch_at(vol, z, y, x, size):
    """Cut a 2D square (size x size) with center (z, y, x) from the small volume.
    Returns None if the square goes outside the volume."""
    h = size // 2
    if not (0 <= z < vol.shape[0] and h <= y <= vol.shape[1] - (size - h)
            and h <= x <= vol.shape[2] - (size - h)):
        return None
    return vol[z, y - h:y - h + size, x - h:x - h + size]


def extract_training_patches(labels, volume_dir, size=16, neg_per_tomo=30,
                             neg_min_dist_angstrom=2000.0, seed=0):
    """Make the B2 training data from the small volumes.

    Positive patches: around each motor, on its slice and the slices above and below.
    We also move the patch 1 pixel up/down/left/right to get more motor examples
    (we have few motors).
    Negative patches: random places in each tomogram that are more than
    neg_min_dist_angstrom away from all motors.

    Returns X with shape (n, size*size) and y with shape (n,), 1 = motor, 0 = no motor.
    """
    rng = np.random.default_rng(seed)
    X, y = [], []
    for tomo_id, group in labels.groupby("tomo_id"):
        vol, meta = data.load_downsampled(Path(volume_dir) / f"{tomo_id}.npz")
        vol = normalize_volume(vol)
        factor = meta["factor"]
        motors = group[group["z"] >= 0][["z", "y", "x"]].to_numpy(dtype=float) / factor
        spacing_small = meta["voxel_spacing"] * factor          # Angstrom for one small voxel

        # positives
        for mz, my, mx in np.round(motors).astype(int):
            for dz in (-1, 0, 1):
                for dy, dx in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                    p = patch_at(vol, mz + dz, my + dy, mx + dx, size)
                    if p is not None:
                        X.append(p.ravel())
                        y.append(1)

        # negatives
        found, tries = 0, 0
        while found < neg_per_tomo and tries < neg_per_tomo * 20:
            tries += 1
            c = np.array([rng.integers(0, vol.shape[0]),
                          rng.integers(size // 2, vol.shape[1] - size // 2),
                          rng.integers(size // 2, vol.shape[2] - size // 2)])
            if len(motors) and (np.linalg.norm(motors - c, axis=1).min() * spacing_small
                                < neg_min_dist_angstrom):
                continue
            p = patch_at(vol, *c, size)
            if p is not None:
                X.append(p.ravel())
                y.append(0)
                found += 1
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int8)


class PatchClassifierBaseline:
    """B2: a simple classifier (for example Logistic Regression or Random Forest)
    says "motor / no motor" for small 2D patches. We slide a window over the small
    volume and take the place with the highest motor probability.

    The first version did not work well (see notebook, Block 5.4), so we added:
    - hard negatives: after the first training, we run the model on the TRAIN
      tomograms, take places far from real motors where the model still says
      "motor", add them as negatives and train again;
    - margin: we do not search the outer part of the volume (many wrong
      predictions were near the border);
    - smoothing: we average the probability with the nearby windows, so one
      noisy window does not win;
    - refine: around the best window we check every slice and every pixel,
      because the first search only checks every 4th pixel and every 2nd slice.

    predict() returns tomo_id, z, y, x in ORIGINAL voxel coordinates and `prob`.
    with_threshold() changes low-probability rows to "no motor" (-1), so we can
    try many thresholds without running the sliding window again.
    """

    def __init__(self, classifier, volume_dir, size=16, stride=4, z_step=2,
                 neg_per_tomo=30, hard_rounds=1, hard_per_tomo=10, margin=0.1,
                 smooth=3, refine=True, neg_min_dist_angstrom=2000.0, seed=0):
        self.classifier = classifier
        self.volume_dir = Path(volume_dir)
        self.size, self.stride, self.z_step = size, stride, z_step
        self.neg_per_tomo, self.seed = neg_per_tomo, seed
        self.hard_rounds, self.hard_per_tomo = hard_rounds, hard_per_tomo
        self.margin, self.smooth, self.refine = margin, smooth, refine
        self.neg_min_dist = neg_min_dist_angstrom

    # --- sliding window -----------------------------------------------------
    def prob_map(self, vol):
        """Motor probability for every window of a normalized volume.

        Returns prob with shape (nz, ny, nx) and the window centers (zc, yc, xc)
        in small-volume coordinates. We call predict_proba only once (faster)."""
        s, st = self.size, self.stride
        zc = np.arange(0, vol.shape[0], self.z_step)
        win = sliding_window_view(vol[zc], (s, s), axis=(1, 2))[:, ::st, ::st]  # (nz, ny, nx, s, s)
        nz, ny, nx = win.shape[:3]
        prob = self.classifier.predict_proba(win.reshape(nz * ny * nx, s * s))[:, 1]
        yc = np.arange(ny) * st + s // 2
        xc = np.arange(nx) * st + s // 2
        return prob.reshape(nz, ny, nx), (zc, yc, xc)

    def _inside(self, shape, centers):
        """True for windows that are not in the border margin."""
        keep = [(c >= self.margin * n) & (c < (1 - self.margin) * n)
                for c, n in zip(centers, shape)]
        return keep[0][:, None, None] & keep[1][None, :, None] & keep[2][None, None, :]

    def locate(self, vol):
        """Best window center (z, y, x) in small-volume coordinates and its probability."""
        prob, (zc, yc, xc) = self.prob_map(vol)
        if self.smooth > 1:
            prob = uniform_filter(prob, size=self.smooth, mode="nearest")
        prob[~self._inside(vol.shape, (zc, yc, xc))] = -1.0
        k, i, j = np.unravel_index(int(prob.argmax()), prob.shape)
        best = (int(zc[k]), int(yc[i]), int(xc[j]))
        if self.refine:
            best = self._refine(vol, best)
        # we keep the probability from the first search, so the threshold works the same with refine
        return best, float(prob[k, i, j])

    def _refine(self, vol, center):
        """Check every pixel and slice near the best window (one grid step around it)."""
        s, h = self.size, self.size // 2
        z0, y0, x0 = center
        zs = np.arange(max(z0 - self.z_step, 0), min(z0 + self.z_step, vol.shape[0] - 1) + 1)
        ys = np.arange(max(y0 - self.stride, h), min(y0 + self.stride, vol.shape[1] - (s - h)) + 1)
        xs = np.arange(max(x0 - self.stride, h), min(x0 + self.stride, vol.shape[2] - (s - h)) + 1)
        patches = np.stack([vol[z, y - h:y - h + s, x - h:x - h + s].ravel()
                            for z in zs for y in ys for x in xs])
        prob = self.classifier.predict_proba(patches)[:, 1].reshape(len(zs), len(ys), len(xs))
        if self.smooth > 1:
            prob = uniform_filter(prob, size=self.smooth, mode="nearest")
        k, i, j = np.unravel_index(int(prob.argmax()), prob.shape)
        return int(zs[k]), int(ys[i]), int(xs[j])

    # --- training -----------------------------------------------------------
    def _hard_negatives(self, labels):
        """Places in the train tomograms where the model says "motor" but there is no motor near."""
        X = []
        for tomo_id, group in labels.groupby("tomo_id"):
            vol, meta = data.load_downsampled(self.volume_dir / f"{tomo_id}.npz")
            vol = normalize_volume(vol)
            f = meta["factor"]
            motors = group[group["z"] >= 0][["z", "y", "x"]].to_numpy(dtype=float) / f
            prob, (zc, yc, xc) = self.prob_map(vol)
            prob[~self._inside(vol.shape, (zc, yc, xc))] = -1.0
            picked = []
            for idx in np.argsort(prob, axis=None)[::-1]:
                if len(picked) == self.hard_per_tomo or prob.flat[idx] < 0.5:
                    break
                k, i, j = np.unravel_index(idx, prob.shape)
                c = np.array([zc[k], yc[i], xc[j]], dtype=float)
                if len(motors) and (np.linalg.norm(motors - c, axis=1).min()
                                    * meta["voxel_spacing"] * f < self.neg_min_dist):
                    continue
                # skip windows very close to one we already took (it is the same thing)
                if any(np.abs(c - q).max() <= 2 * self.stride for q in picked):
                    continue
                picked.append(c)
                X.append(patch_at(vol, *c.astype(int), self.size).ravel())
        return np.array(X, dtype=np.float32).reshape(-1, self.size * self.size)

    def fit(self, labels):
        X, y = extract_training_patches(labels, self.volume_dir, self.size, self.neg_per_tomo,
                                        self.neg_min_dist, seed=self.seed)
        self.classifier.fit(X, y)
        self.n_hard_ = 0
        for _ in range(self.hard_rounds):
            Xh = self._hard_negatives(labels)
            self.n_hard_ += len(Xh)
            X = np.vstack([X, Xh])
            y = np.concatenate([y, np.zeros(len(Xh), dtype=np.int8)])
            self.classifier.fit(X, y)
        self.n_pos_, self.n_neg_ = int(y.sum()), int(len(y) - y.sum())
        return self

    def predict(self, tomos):
        rows = []
        for tomo_id in tomos["tomo_id"]:
            vol, meta = data.load_downsampled(self.volume_dir / f"{tomo_id}.npz")
            (z, y, x), p = self.locate(normalize_volume(vol))
            f = meta["factor"]
            # small coordinate * 8 + 4 = center of the 8x8x8 block in original voxels
            rows.append({"tomo_id": tomo_id, "z": int(z * f + f // 2),
                         "y": int(y * f + f // 2), "x": int(x * f + f // 2), "prob": p})
        return pd.DataFrame(rows)


def with_threshold(predictions, threshold):
    """If prob is lower than the threshold, the prediction becomes "no motor" (-1)."""
    out = predictions.copy()
    low = out["prob"] < threshold
    out.loc[low, ["z", "y", "x"]] = -1
    return out

# ---------------------------------------------------------------------------
# Assignment 2: small 3D U-Net that predicts a motor "heatmap"
# ---------------------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock3d(nn.Module):
    """Two 3x3x3 convolutions, each followed by normalization and ReLU.
    padding=1 keeps the size the same, so only the number of channels changes."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet3D(nn.Module):
    """Small 3D U-Net with 3 levels (16-32-64 channels).

    Input : (batch, 1, z, y, x)  normalized volume patch
    Output: (batch, 1, z, y, x)  logits; torch.sigmoid(output) is the heatmap (0..1).
    The highest point of the heatmap is the motor position,
    its value is the confidence that there is a motor.

    Down path: size / 2 at each level, so the model sees a wider area.
    Up path:   size * 2 at each level, and we add the matching down-path features
               (skip connection) so the fine position details are not lost.
    """

    def __init__(self, in_ch=1, channels=(16, 32, 64)):
        super().__init__()
        c1, c2, c3 = channels
        self.enc1 = ConvBlock3d(in_ch, c1)           # full size
        self.enc2 = ConvBlock3d(c1, c2)              # 1/2 size
        self.bottom = ConvBlock3d(c2, c3)            # 1/4 size
        self.pool = nn.MaxPool3d(2)
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3d(c2 + c2, c2)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3d(c1 + c1, c1)
        self.head = nn.Conv3d(c1, 1, kernel_size=1)
        # Motors are rare, so start the output near 0 (sigmoid(-4) ~ 0.02).
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x):
        # Each side must be divisible by 4 (two poolings). Pad if needed, crop at the end.
        z, y, w = x.shape[-3:]
        pad = [(-s) % 4 for s in (w, y, z)]
        x = F.pad(x, (0, pad[0], 0, pad[1], 0, pad[2]))

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottom(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        out = self.head(d1)
        return out[..., :z, :y, :w]


def count_parameters(model):
    """Number of trainable numbers (weights) in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Assignment 2: whole-volume prediction with overlapping windows
# ---------------------------------------------------------------------------

def window_starts(size, patch, step):
    """Start positions of the windows on one axis.
    Windows go from 0 with the given step; the last one always touches the end,
    so no part of the volume is left out."""
    if size <= patch:
        return [0]
    starts = list(range(0, size - patch + 1, step))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts


@torch.no_grad()
def predict_heatmap(model, vol, patch=(32, 96, 96), overlap=0.5, batch_size=4, device="cpu"):
    """Run the model on the whole (normalized) volume and return a heatmap (0..1)
    with the same shape as the volume.

    The model is trained on patches, so we cut the volume into overlapping windows,
    predict each window and put the results back. Where windows overlap we take
    the average, so the edges of one window are helped by its neighbours."""
    model.eval()
    vol = torch.as_tensor(vol, dtype=torch.float32)
    # if the volume is smaller than the patch on an axis, pad it with zeros
    pad = [max(p - s, 0) for s, p in zip(vol.shape, patch)]
    vol = F.pad(vol, (0, pad[2], 0, pad[1], 0, pad[0]))
    shape = vol.shape

    heat = torch.zeros(shape)
    count = torch.zeros(shape)
    steps = [max(int(p * (1 - overlap)), 1) for p in patch]
    corners = [(z, y, x)
               for z in window_starts(shape[0], patch[0], steps[0])
               for y in window_starts(shape[1], patch[1], steps[1])
               for x in window_starts(shape[2], patch[2], steps[2])]

    pz, py, px = patch
    for i in range(0, len(corners), batch_size):
        group = corners[i:i + batch_size]
        x_in = torch.stack([vol[z:z + pz, y:y + py, x:x + px] for z, y, x in group])
        out = torch.sigmoid(model(x_in[:, None].to(device)))[:, 0].cpu()
        for (z, y, x), o in zip(group, out):
            heat[z:z + pz, y:y + py, x:x + px] += o
            count[z:z + pz, y:y + py, x:x + px] += 1

    heat = heat / count
    # remove the zero padding again
    return heat[:shape[0] - pad[0], :shape[1] - pad[1], :shape[2] - pad[2]].numpy()


# The 8 turns/mirrors of the y-x plane: (k, mirror) = mirror x first if mirror, then turn
# k * 90 degrees. Training saw exactly these (data.MotorPatchDataset flips y/x and turns
# 90 degrees), z is never changed (beam direction). The first one is "no change".
TTA_TRANSFORMS = [(k, mirror) for k in range(4) for mirror in (False, True)]


def predict_heatmap_tta(model, vol, n_tta=8, **kwargs):
    """Test-time augmentation: predict the volume turned/mirrored in n_tta ways (1, 4 or 8),
    turn every heatmap back and return their average.

    A real motor is found at the same place in every view, a bright noise spot usually not,
    so the average keeps the motor and smooths the noise. On our 130 validation tomograms
    8 views raised F2 from 0.580 to 0.635 (same weights). n_tta=1 is predict_heatmap.
    kwargs go to predict_heatmap (patch, overlap, batch_size, device)."""
    views = {1: TTA_TRANSFORMS[:1],
             4: [(0, False), (0, True), (2, False), (2, True)],   # mirror y, x, both
             8: TTA_TRANSFORMS}[n_tta]
    total = None
    for k, mirror in views:
        v = vol[:, :, ::-1] if mirror else vol
        heat = predict_heatmap(model, np.ascontiguousarray(np.rot90(v, k, axes=(1, 2))), **kwargs)
        heat = np.rot90(heat, -k, axes=(1, 2))
        heat = heat[:, :, ::-1] if mirror else heat
        total = heat if total is None else total + heat
    return np.ascontiguousarray(total / len(views))


def find_peak(heat):
    """Brightest point of the heatmap: its position (z, y, x) and its value.
    The value is our confidence that there is a motor."""
    k = int(np.argmax(heat))
    z, y, x = np.unravel_index(k, heat.shape)
    return (int(z), int(y), int(x)), float(heat[z, y, x])


def to_original(z, y, x, factor):
    """Small-volume voxel -> original voxel: * factor + factor // 2
    (the center of the factor x factor x factor block, same as B2)."""
    return tuple(int(c * factor + factor // 2) for c in (z, y, x))


class HeatmapCNN:
    """Wraps a trained UNet3D with the same predict() interface as B0/B1/B2.

    predict(tomos) returns tomo_id, z, y, x (ORIGINAL voxels) and prob (peak value).
    Use with_threshold() to turn low-prob rows into "no motor" (-1).
    n_tta: 1 (training-time validation) or 8 views (predict_heatmap_tta). The threshold
    must be chosen with the same n_tta, because averaging lowers the peak values.
    Training is done in src/train.py, not here."""

    def __init__(self, model, volume_dir, patch=(32, 96, 96), overlap=0.5,
                 batch_size=4, device="cpu", n_tta=1):
        self.model = model.to(device)
        self.volume_dir = Path(volume_dir)
        self.patch, self.overlap = patch, overlap
        self.batch_size, self.device, self.n_tta = batch_size, device, n_tta

    def predict(self, tomos):
        rows = []
        for tomo_id in tomos["tomo_id"]:
            vol, meta = data.load_downsampled(self.volume_dir / f"{tomo_id}.npz")
            heat = predict_heatmap_tta(self.model, normalize_volume(vol), self.n_tta,
                                       patch=self.patch, overlap=self.overlap,
                                       batch_size=self.batch_size, device=self.device)
            (z, y, x), p = find_peak(heat)
            z, y, x = to_original(z, y, x, meta["factor"])
            rows.append({"tomo_id": tomo_id, "z": z, "y": y, "x": x, "prob": p})
        return pd.DataFrame(rows)
