"""Loading the competition labels and tomograms.

Owner: Yasin (data and infrastructure).

The competition stores each tomogram as a folder of 2D JPEG slices:

    train/<tomo_id>/slice_0000.jpg, slice_0001.jpg, ...

Stacking the slices along z gives a (Z, Y, X) uint8 volume.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

try:  # PyTorch is only needed for the Assignment 2 training data (MotorPatchDataset)
    import torch
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:
    torch = None
    _TorchDataset = object

# Short names used everywhere in the project, mapped from the original CSV headers.
LABEL_COLUMNS = {
    "Motor axis 0": "z",
    "Motor axis 1": "y",
    "Motor axis 2": "x",
    "Array shape (axis 0)": "shape_z",
    "Array shape (axis 1)": "shape_y",
    "Array shape (axis 2)": "shape_x",
    "Voxel spacing": "voxel_spacing",
    "Number of motors": "n_motors",
}

def find_data_dir(root="/kaggle/input"):
    """Locate the competition folder on Kaggle by searching for train_labels.csv.

    Kaggle's mount path for competition data is not always the same,
    so we search a few levels deep instead of hard-coding it.
    """
    root = Path(root)
    for pattern in ("train_labels.csv", "*/train_labels.csv", "*/*/train_labels.csv", "*/*/*/train_labels.csv"):
        hits = sorted(root.glob(pattern))
        if hits:
            return hits[0].parent
    raise FileNotFoundError(f"train_labels.csv not found under {root}")


def load_labels(csv_path):
    """Read train_labels.csv and rename columns to short names.

    A tomogram with no motor appears once with z, y, x = -1.
    A tomogram with several motors appears once per motor.
    """
    df = pd.read_csv(csv_path).rename(columns=LABEL_COLUMNS)
    # -1 is a "no motor" sentinel, not a real coordinate.
    df["has_motor"] = df["z"] >= 0
    return df


def tomogram_table(labels):
    """One row per tomogram (instead of one row per motor)."""
    return (
        labels.groupby("tomo_id")
        .agg(
            shape_z=("shape_z", "first"),
            shape_y=("shape_y", "first"),
            shape_x=("shape_x", "first"),
            voxel_spacing=("voxel_spacing", "first"),
            n_motors=("n_motors", "first"),
            has_motor=("has_motor", "any"),
        )
        .reset_index()
    )


def list_slices(tomo_dir):
    """Slice file paths of one tomogram, sorted along z."""
    return sorted(Path(tomo_dir).glob("*.jpg"))


def tomogram_shape(tomo_dir):
    """(Z, Y, X) of a tomogram without loading all slices."""
    slices = list_slices(tomo_dir)
    with Image.open(slices[0]) as img:
        width, height = img.size
    return len(slices), height, width


def load_tomogram(tomo_dir, z_step=1, scale=1.0):
    """Load a tomogram as a uint8 array of shape (Z, Y, X).

    z_step: read every z_step-th slice (2 halves the memory and time).
    scale:  resize factor applied to each slice in y and x (0.25 = quarter size).
    """
    slices = list_slices(tomo_dir)[::z_step]
    volume = []
    for path in slices:
        with Image.open(path) as img:
            img = img.convert("L")
            if scale != 1.0:
                new_size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
                img = img.resize(new_size, Image.BILINEAR)
            volume.append(np.asarray(img, dtype=np.uint8))
    return np.stack(volume)


def downsample_tomogram(tomo_dir, factor=8):
    """Shrink a tomogram by `factor` along all three axes using block averaging.

    Every group of `factor` consecutive slices is averaged in z, and each slice is
    reduced by `factor` in y and x (Image.reduce averages factor x factor blocks).
    Averaging, instead of skipping slices, also lowers the noise of the tomogram.
    Because the factor is the same on every axis, a voxel stays a cube and
    original coordinates map to small ones by simple division: z_small = z / factor.

    Returns a uint8 array of shape (Z // factor, Y // factor, X // factor).
    """
    slices = list_slices(tomo_dir)
    n_blocks = len(slices) // factor
    blocks = []
    for b in range(n_blocks):
        acc = None
        for path in slices[b * factor:(b + 1) * factor]:
            with Image.open(path) as img:
                small = np.asarray(img.convert("L").reduce(factor), dtype=np.float32)
            acc = small if acc is None else acc + small
        blocks.append(acc / factor)
    return np.clip(np.rint(np.stack(blocks)), 0, 255).astype(np.uint8)


def load_downsampled(npz_path):
    """Read one file written by kaggle/downsample_train.py."""
    with np.load(npz_path) as f:
        return f["volume"], {k: f[k].item() for k in f.files if k != "volume"}


# ---------------------------------------------------------------------------
# Assignment 2: training patches for the 3D U-Net (src/models.py UNet3D)
# ---------------------------------------------------------------------------

def to_small(c, factor):
    """Original voxel coordinate -> coordinate in the downsampled volume.

    Small voxel i averages original voxels i*f ... i*f+f-1, so its centre is i*f + (f-1)/2.
    This is the inverse of that, and it matches models.to_original (c * f + f // 2)
    to within half an original voxel.
    """
    return (np.asarray(c, dtype=np.float64) + 0.5) / factor - 0.5


def gaussian_heatmap(shape, centers, sigma=2.0):
    """Heatmap of the given shape: 1 at each motor centre, falling off as a Gaussian.

    shape  : (z, y, x) of the patch
    centers: array (n, 3) of motor centres in patch coordinates (may lie outside the patch)
    sigma  : width in downsampled voxels. 1000 Angstrom is 6-19 small voxels (8x), so 2 keeps
             the peak well inside the scoring radius.
    Several motors: the maximum of their Gaussians, so a peak is always 1 high.
    No motor: all zeros.
    """
    heat = np.zeros(shape, dtype=np.float32)
    if len(centers) == 0:
        return heat
    zz, yy, xx = (np.arange(n, dtype=np.float32) for n in shape)
    for cz, cy, cx in np.asarray(centers, dtype=np.float32):
        # separable: exp(-(dz^2 + dy^2 + dx^2) / 2 sigma^2) = gz * gy * gx
        gz = np.exp(-((zz - cz) ** 2) / (2 * sigma ** 2))
        gy = np.exp(-((yy - cy) ** 2) / (2 * sigma ** 2))
        gx = np.exp(-((xx - cx) ** 2) / (2 * sigma ** 2))
        np.maximum(heat, gz[:, None, None] * gy[None, :, None] * gx[None, None, :], out=heat)
    return heat


class MotorPatchDataset(_TorchDataset):
    """Random 3D patches of the downsampled tomograms with their target heatmap.

    Each item is (patch, target), both float32 tensors of shape (1, z, y, x):
      patch : volume crop normalized with the WHOLE tomogram's mean and std, exactly like
              models.normalize_volume, so training and HeatmapCNN.predict see the same values
      target: gaussian_heatmap of every motor of that tomogram that falls near the crop

    labels     : data.load_labels rows (one per motor; -1 rows for tomograms without a motor)
    tomo_ids   : tomograms to draw from (the training split only)
    volume_dir : folder with <tomo_id>.npz from kaggle/downsample_train.py
    patch      : (z, y, x) crop size; must match the patch HeatmapCNN predicts with
    pos_fraction: share of items centred near a motor. Motors are rare, so without this most
                  patches would be empty and the model could learn to predict 0 everywhere.
    length     : items per epoch (default 2 per tomogram). Every item is a NEW random crop.
    margin     : a motor in a positive patch is at least this many voxels from the patch edge
    augment    : random flips in y and x, a 90 degree turn in the y-x plane (square patches),
                 and a small brightness/contrast change. The cell has no "up" in the y-x plane,
                 so these make the same motor look new; z is not flipped (beam direction, lower resolution).

    All volumes are loaded once and kept as uint8 (the whole training set is about 0.3 GB at 8x).
    Randomness comes from torch's generator, so train.set_seed makes runs repeatable and every
    DataLoader worker and every epoch draws different crops.
    """

    def __init__(self, labels, tomo_ids, volume_dir, patch=(32, 96, 96), pos_fraction=0.5,
                 length=None, sigma=2.0, margin=4, augment=True):
        if torch is None:
            raise ImportError("MotorPatchDataset needs PyTorch")
        self.patch = tuple(int(p) for p in patch)
        self.pos_fraction, self.sigma, self.margin, self.augment = pos_fraction, sigma, margin, augment
        volume_dir = Path(volume_dir)

        self.vols, self.stats, self.motors = [], [], []
        for tomo_id in tomo_ids:
            vol, meta = load_downsampled(volume_dir / f"{tomo_id}.npz")
            mean, std = float(vol.mean()), float(vol.std()) + 1e-6
            # Pad small volumes up to the patch size with the mean, which is 0 after
            # normalization: the same zero padding HeatmapCNN.predict uses.
            pad = [(0, max(p - s, 0)) for s, p in zip(vol.shape, self.patch)]
            if any(after for _, after in pad):
                vol = np.pad(vol, pad, constant_values=int(round(mean)))
            rows = labels[(labels["tomo_id"] == tomo_id) & (labels["z"] >= 0)]
            centers = to_small(rows[["z", "y", "x"]].to_numpy(), meta["factor"])
            self.vols.append(vol)
            self.stats.append((mean, std))
            self.motors.append(centers.reshape(-1, 3))
        self.positives = [(t, m) for t, c in enumerate(self.motors) for m in range(len(c))]
        self.length = int(length) if length else 2 * len(self.vols)

    def __len__(self):
        return self.length

    def _corner(self, rng, size, patch, center=None):
        """Start of the crop on one axis; with a centre, the crop contains it."""
        hi = size - patch
        if center is None:
            return int(rng.integers(0, hi + 1))
        m = min(self.margin, (patch - 1) // 2)
        lo_c = int(np.ceil(center - (patch - 1 - m)))     # centre sits at most m from the far edge
        hi_c = int(np.floor(center - m))                  # and at least m from the near edge
        lo_c, hi_c = max(lo_c, 0), min(hi_c, hi)
        if lo_c > hi_c:                                   # motor at the volume edge: clamp
            return int(np.clip(round(center - patch / 2), 0, hi))
        return int(rng.integers(lo_c, hi_c + 1))

    def sample(self, rng):
        """One (patch, target) pair as numpy arrays of shape (z, y, x)."""
        if self.positives and rng.random() < self.pos_fraction:
            t, m = self.positives[int(rng.integers(len(self.positives)))]
            center = self.motors[t][m]
        else:
            t, center = int(rng.integers(len(self.vols))), None
        vol = self.vols[t]
        corner = [self._corner(rng, s, p, None if center is None else center[i])
                  for i, (s, p) in enumerate(zip(vol.shape, self.patch))]
        (z0, y0, x0), (pz, py, px) = corner, self.patch
        mean, std = self.stats[t]
        x = (vol[z0:z0 + pz, y0:y0 + py, x0:x0 + px].astype(np.float32) - mean) / std
        y = gaussian_heatmap(self.patch, self.motors[t] - np.array(corner), self.sigma)

        if self.augment:
            if rng.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            if rng.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, :, ::-1]
            if py == px:
                k = int(rng.integers(4))
                x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k, axes=(1, 2))
            x = x * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1)
        return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(y, dtype=np.float32)

    def __getitem__(self, i):
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))
        x, y = self.sample(rng)
        return torch.from_numpy(x[None]), torch.from_numpy(y[None])

