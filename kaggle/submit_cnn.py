"""Kaggle submission for the Assignment 2 model (3D U-Net heatmap, src/models.py UNet3D).

How to use:
  1. Train the model (src/train.py). It writes runs/<name>/best.pt and history.json.
  2. Make a Kaggle Dataset (ours: "group10-cnn-4x-hardneg-weights") that holds (at its top level
     or in one folder):
         best.pt          the trained weights
         history.json     the training history (the threshold is read from it)
         src/             a copy of our repository's src/ folder (same commit as the training)
     For the final model this folder is cnn_4x_hardneg/ (output of kaggle/train_cnn_4x.py,
     STAGE "4x-hn").
     The submission notebook has no internet and cannot clone the repository, so the model
     code travels with the weights. This also guarantees the code matches the weights.
  3. Kaggle -> competition page -> Code -> New Notebook
     Settings: Internet OFF (required for this code competition), Accelerator GPU T4
     Add Input -> Your Work / Datasets -> "group10-cnn-4x-hardneg-weights"
     (the competition data is already there)
  4. Paste this whole file into one cell and Run All
  5. "Save Version" -> "Save & Run All (Commit)"
  6. When the run finishes: notebook's Output tab -> "Submit" (late submission)

Steps: downsample each test tomogram FACTOR times with the same function as the training data
(src/data.py downsample_tomogram), normalize it, predict the heatmap with overlapping
windows (averaged over 8 turned/mirrored views, models.predict_heatmap_tta), take the
brightest point, map it back to original voxels, and write
"no motor" (-1) when the peak is below the threshold chosen on validation.

Time: with the final 4x model one test tomogram takes about 25 s on one GPU, so the hidden
test run (about 900 tomograms) took about 10.5 hours with this file. This is near the 12 hour
limit of Kaggle. Because of this the final submission was done with kaggle/submit_cnn_2gpu.py
(same calculation with 2 GPUs, same submission).
"""

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/submission.csv")
FACTOR = 4            # must match the training data (4x for the final model, 8 for the 8x models)
OVERLAP = 0.5         # window overlap in predict_heatmap
THRESHOLD = None      # None: read it from history.json (best epoch); or set a number
N_TTA = 8             # views averaged by models.predict_heatmap_tta (1 = no TTA)
# history.json's threshold was chosen WITHOUT TTA. Averaging 8 views lowers the peaks,
# so with TTA we use the threshold chosen on the 130 validation tomograms with 8 views.
# This threshold is for the final model (4x, hard negative round 1, epoch 9, threshold_tta8.json):
# val F2 0.810 with TTA (0.776 without TTA), Kaggle private 0.436 / public 0.427.
# For the first CNN v1 weights (8x) it was 0.033310554921627 (val F2 0.635).
THRESHOLD_TTA8 = 0.137479268014431


# ---------------------------------------------------------------------------
# find the input folders
# ---------------------------------------------------------------------------

def find_dir(marker):
    """Folder under /kaggle/input that contains `marker` (file or folder)."""
    for depth in range(5):
        hits = sorted(INPUT.glob("/".join(["*"] * depth + [marker])))
        if hits:
            return hits[0].parent
    for p in sorted(INPUT.glob("*")) + sorted(INPUT.glob("*/*")):
        print(p)
    raise FileNotFoundError(f"{marker} not found under {INPUT}")


DATA = find_dir("train_labels.csv")      # competition data
WEIGHTS = find_dir("best.pt")            # our weights dataset (with src/)
print("Competition data:", DATA)
print("Weights and code:", WEIGHTS)

sys.path.insert(0, str(WEIGHTS))
import torch  # noqa: E402
from src import data, models  # noqa: E402

# ---------------------------------------------------------------------------
# model, patch size and threshold from the training run
# ---------------------------------------------------------------------------

with open(WEIGHTS / "history.json") as f:
    run = json.load(f)
best = max(run["history"], key=lambda r: r["val_f2"])
patch = tuple(run["settings"]["patch"])
if THRESHOLD is not None:
    threshold = THRESHOLD
elif N_TTA == 8:
    threshold = THRESHOLD_TTA8
elif N_TTA == 1:
    threshold = best["threshold"]
else:
    raise ValueError(f"no threshold chosen for N_TTA={N_TTA}; set THRESHOLD")
print(f"best epoch {best['epoch']}: val F2 {best['val_f2']:.3f} (no TTA), patch {patch}")
print(f"TTA views: {N_TTA}, threshold {threshold:.4f}")

device = "cuda" if torch.cuda.is_available() else "cpu"
model = models.UNet3D()
model.load_state_dict(torch.load(WEIGHTS / "best.pt", map_location=device))
model = model.to(device).eval()
print("device:", device, "| parameters:", models.count_parameters(model))


# ---------------------------------------------------------------------------
# predict every test tomogram
# ---------------------------------------------------------------------------

def downsample(tomo_dir):
    """Runs in a worker process: reading and shrinking the JPEG slices is the slow part."""
    return tomo_dir.name, data.downsample_tomogram(tomo_dir, factor=FACTOR)


test_dirs = sorted(p for p in (DATA / "test").iterdir() if p.is_dir())
print(len(test_dirs), "test tomograms")

rows, start = [], time.time()
with Pool() as pool:
    # the CPU workers downsample the next tomograms while the GPU predicts this one
    for i, (tomo_id, vol) in enumerate(pool.imap(downsample, test_dirs), 1):
        heat = models.predict_heatmap_tta(model, models.normalize_volume(vol), N_TTA,
                                          patch=patch, overlap=OVERLAP, device=device)
        (z, y, x), prob = models.find_peak(heat)
        z, y, x = models.to_original(z, y, x, FACTOR)
        rows.append({"tomo_id": tomo_id, "z": z, "y": y, "x": x, "prob": prob})
        print(f"{i}/{len(test_dirs)} {tomo_id}: peak {prob:.3f} at ({z}, {y}, {x})  "
              f"{time.time() - start:.0f}s", flush=True)

preds = models.with_threshold(pd.DataFrame(rows), threshold)
submission = preds[["tomo_id", "z", "y", "x"]].rename(
    columns={"z": "Motor axis 0", "y": "Motor axis 1", "x": "Motor axis 2"})
submission.to_csv(OUT, index=False)
print(submission)
print(f"Wrote {len(submission)} rows to {OUT}; "
      f"{int((submission['Motor axis 0'] >= 0).sum())} with a motor")
