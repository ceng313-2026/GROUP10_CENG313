"""Training of the 4x model and its 2 hard negative rounds on Kaggle (Assignment 2).

Owner: Salih (model and training).

On 8x data a motor is only about 4 voxels, on 4x data it is about 8 voxels. So on 4x the
model can see the shape of the motor. Error analysis on val showed that most missed motors
were lost because another wrong spot was brighter than the motor. Because of this the 4x
model is also trained with hard negatives (wrong bright spots of the model, src/train.py).
This script is the same code as the 3 Kaggle notebooks that trained the 4x models.
The stage is chosen with STAGE. Every stage is run in its own notebook, and the output of
one stage is the input of the next stage.

  STAGE      notebook                         what is done
  "4x"       group10-cnn-4x-train             trained from scratch, 30 epochs, cosine lr.
                                              8x round 2 hard negatives (1838 spots) are
                                              moved to 4x and used from the start.
  "4x-hn"    group10-cnn-4x-hardneg-train     continued from "4x". New wrong spots of the
                                              model on train tomograms are found and added
                                              to the old spots, 10 more epochs with lr 3e-4.
  "4x-hn2"   group10-cnn-4x-hardneg2-train    same as "4x-hn", continued from "4x-hn".

Validation results (130 val tomograms, splits/val_ids.csv):
  4x      best epoch 28  F2 0.654 (no TTA)   8-view TTA F2 0.701  threshold 0.1039
  4x-hn   best epoch 9   F2 0.776 (no TTA)   8-view TTA F2 0.810  threshold 0.1375
  4x-hn2  best epoch 10  F2 0.847 (no TTA)   8-view TTA F2 0.864  threshold 0.2165
  (8x hard negative round 2 model, for comparison: 8-view TTA F2 0.681)
Kaggle (private / public, 8-view TTA): 4x 0.325 / 0.292, 4x-hn 0.436 / 0.427,
4x-hn2 0.420 / 0.413 (8x round 2: 0.359 / 0.316). 4x-hn has the best Kaggle score, so it is
the final model, even if 4x-hn2 is better on val.

How to use:
  1. Kaggle -> New Notebook, the name in the table above is given.
     Settings: Accelerator GPU T4, Internet ON (the repository is cloned)
  2. Add Input (Your Work -> Notebooks / Datasets):
       every stage: 4x data, made by kaggle/downsample_train.py with FACTOR = 4
                    (notebook group10-byu-downsample-4x). 8x data must NOT be added.
       "4x"     : + group10-cnn-hardneg2-train    (hard_negatives_round2.json, 8x round 2 spots)
       "4x-hn"  : + group10-cnn-4x-train          (cnn_4x/best.pt)
                  + group10-cnn-hardneg2-train    (hard_negatives_round2.json)
       "4x-hn2" : + group10-cnn-4x-hardneg-train  (cnn_4x_hardneg/best.pt, hard_negatives_4x.json)
  3. STAGE below is set, this whole file is pasted into one cell and run. When the first lines
     look fine ("4x-hn" and "4x-hn2": the control line), the run is stopped and
     "Save Version" -> "Save & Run All (Commit)" is done. "4x" takes about 7.5 hours, the
     others about 4 hours.
  4. Output in /kaggle/working:
       <out>/best.pt, history.json, threshold_tta8.json, src/   ready for kaggle/submit_cnn.py
                                                                  (FACTOR = 4, threshold is
                                                                  taken from threshold_tta8.json)
       val_preds_..._tta8.csv     8-view TTA predictions of the val tomograms
       hard_negatives_4x....json  merged hard negative spots ("4x-hn" and "4x-hn2")
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

STAGE = "4x"                           # "4x", "4x-hn" or "4x-hn2"

INPUT = "/kaggle/input"
WORK = "/kaggle/working"
REPO = "/tmp/GROUP10_CENG313"
COMMIT = "0564495"                     # train.py with merge_hard_negatives and rescale_hard_negatives
FACTOR = 4
PATCH = (48, 128, 128)                 # bigger than 32x96x96 of 8x, so the model still sees a wide area
SIGMA, MARGIN = 4.0, 8                 # same physical size as sigma 2 / margin 4 of 8x
HARD_FRACTION = 0.3                    # part of training patches that are cut around a hard negative
PER_TOMO = 5                           # in a hard negative round at most 5 new wrong spots are added per tomogram
SAME_SPOT = 4                          # two spots within 4 voxels are the same spot (2 on 8x)
LENGTH = None                          # None: 2 patches for each tomogram in one epoch (same as 8x)
KAGGLE_LIMIT_H = 11.5                  # Kaggle stops a run after 12 hours

STAGES = {
    "4x": dict(out="cnn_4x", start=None, epochs=30, lr=1e-3, seed=31, lr_schedule="cosine",
               max_hours=9.0, old_spots="hard_negatives_round2.json", old_factor=8,
               spots_out=None, val_csv="val_preds_4x_tta8.csv"),
    "4x-hn": dict(out="cnn_4x_hardneg", start="cnn_4x", epochs=10, lr=3e-4, seed=13,
                  lr_schedule=None, max_hours=6.0, old_spots="hard_negatives_round2.json",
                  old_factor=8, spots_out="hard_negatives_4x.json",
                  val_csv="val_preds_4x_hardneg_tta8.csv"),
    "4x-hn2": dict(out="cnn_4x_hardneg2", start="cnn_4x_hardneg", epochs=10, lr=3e-4, seed=14,
                   lr_schedule=None, max_hours=6.0, old_spots="hard_negatives_4x.json",
                   old_factor=4, spots_out="hard_negatives_4x_round2.json",
                   val_csv="val_preds_4x_hardneg2_tta8.csv"),
}
S = STAGES[STAGE]
OUT = Path(WORK) / S["out"]
EPOCHS, LR, SEED, MAX_HOURS = S["epochs"], S["lr"], S["seed"], S["max_hours"]
T0 = time.time()

if not os.path.exists(REPO):
    subprocess.run(["git", "clone", "-q", "-b", "salih-cnn",
                    "https://github.com/ceng313-2026/GROUP10_CENG313.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
sys.path.insert(0, REPO)
from src import data, models, train  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "GPU is not on: Settings -> Accelerator -> GPU"
print(f"stage {STAGE} -> {OUT}")

# ---------------------------------------------------------------------------
# 1) 4x data: check that everything is really 4x
# ---------------------------------------------------------------------------
csvs = glob.glob(f"{INPUT}/**/labels_downsampled.csv", recursive=True)
assert len(csvs) == 1, f"there must be one labels_downsampled.csv (only the 4x data), found: {csvs}"
DATA = Path(csvs[0]).parent
VOL = DATA / "downsampled"
labels = data.load_labels(DATA / "labels_downsampled.csv")
tomos = data.tomogram_table(labels)
val_ids = pd.read_csv(f"{REPO}/splits/val_ids.csv")["tomo_id"]
is_val = tomos.tomo_id.isin(val_ids)
val_tomos, val_labels = tomos[is_val], labels[labels.tomo_id.isin(val_ids)]
assert int(is_val.sum()) == 130 and int((~is_val).sum()) == 518
missing = [t for t in tomos.tomo_id if not (VOL / f"{t}.npz").exists()]
assert not missing, f"{len(missing)} tomogram files are missing, e.g. {missing[:3]}"
vol0, meta0 = data.load_downsampled(VOL / f"{tomos.tomo_id.iloc[0]}.npz")
assert meta0["factor"] == FACTOR, f"data factor is {meta0['factor']}, it must be 4"
r0 = tomos.iloc[0]
# z: only full blocks (rounded down); y, x: PIL reduce also takes the last half block (rounded up)
assert vol0.shape == (r0.shape_z // FACTOR, -(-r0.shape_y // FACTOR), -(-r0.shape_x // FACTOR)), vol0.shape
print(f"data: {DATA} | factor {meta0['factor']} | e.g. {r0.tomo_id} {vol0.shape} | "
      f"train {int((~is_val).sum())}, val {int(is_val.sum())}")

# ---------------------------------------------------------------------------
# 2) Start model of a hard negative round is loaded. Control: its val result without TTA
#    must be the same as the best epoch in its history.json
# ---------------------------------------------------------------------------
if S["start"] is not None:
    pts = glob.glob(f"{INPUT}/**/{S['start']}/best.pt", recursive=True)
    assert len(pts) == 1, f"there must be one {S['start']}/best.pt, found: {pts}"
    W1 = Path(pts[0]).parent
    run1 = json.load(open(W1 / "history.json"))
    assert tuple(run1["settings"]["patch"]) == PATCH, run1["settings"]["patch"]
    best1 = max(run1["history"], key=lambda r: r["val_f2"])
    model = models.UNet3D()
    model.load_state_dict(torch.load(pts[0], map_location=device))
    model = model.to(device).eval()
    print(f"start model: {pts[0]} | epoch {best1['epoch']} no TTA F2 {best1['val_f2']:.3f} "
          f"({best1['tp']}/{best1['fp']}/{best1['fn']})")
    start = time.time()
    rc = train.validate(model, val_tomos, val_labels, VOL, PATCH, device)
    print(f"control (no TTA): F2 {rc['val_f2']:.3f}, tp {rc['tp']} fp {rc['fp']} fn {rc['fn']}  "
          f"(expected {best1['val_f2']:.3f}, {best1['tp']}/{best1['fp']}/{best1['fn']})  "
          f"{time.time() - start:.0f}s")
    assert abs(rc["val_f2"] - best1["val_f2"]) <= 0.01, "control failed: wrong model or wrong data"

# ---------------------------------------------------------------------------
# 3) Hard negatives. Old spots are 8x round 2 spots moved to 4x ("4x", "4x-hn"), or the spots
#    of "4x-hn" (they are already 4x). In a hard negative round, new wrong spots of the start
#    model are found on the train tomograms (val is not used) and added to the old spots.
#    2 x PER_TOMO spots are searched, a new spot near a kept spot is not added, and at most
#    PER_TOMO new spots stay.
# ---------------------------------------------------------------------------
hn_files = glob.glob(f"{INPUT}/**/{S['old_spots']}", recursive=True)
assert len(hn_files) == 1, f"there must be one {S['old_spots']}, found: {hn_files}"
old = {k: np.array(v, dtype=float).reshape(-1, 3) for k, v in json.load(open(hn_files[0])).items()}
if S["old_factor"] != FACTOR:
    old = train.rescale_hard_negatives(old, S["old_factor"], FACTOR)
val_set = set(val_ids)
assert not any(len(old.get(k, [])) for k in val_set), "val tomograms must have no hard negatives"
n_old = sum(len(v) for v in old.values())
if S["start"] is None:
    hard = old
    print(f"hard negatives: {n_old} spots from {S['old_spots']} (x{S['old_factor']} -> x{FACTOR})")
else:
    start = time.time()
    mined = train.mine_hard_negatives(model, tomos[~is_val], labels, VOL, patch=PATCH,
                                      per_tomo=2 * PER_TOMO, device=device)
    assert not (set(mined) & val_set)
    hard = train.merge_hard_negatives(old, mined, min_gap=SAME_SPOT, max_new=PER_TOMO)
    n = np.array([len(v) for v in hard.values()])
    print(f"hard negatives: old {n_old}, new {int(n.sum()) - n_old}, merged {n.sum()} spots "
          f"({int((n > 0).sum())} tomograms)  {time.time() - start:.0f}s")
    json.dump({k: v.tolist() for k, v in hard.items()}, open(Path(WORK) / S["spots_out"], "w"))

# ---------------------------------------------------------------------------
# 4) Training set (all train volumes are loaded into RAM, ~2.5 GB)
# ---------------------------------------------------------------------------
start = time.time()
train_set = train.HardNegativePatchDataset(labels, tomos.tomo_id[~is_val], VOL, hard,
                                           hard_fraction=HARD_FRACTION, patch=PATCH,
                                           sigma=SIGMA, margin=MARGIN, length=LENGTH)
gb = sum(v.nbytes for v in train_set.vols) / 1e9
print(f"training set: {len(train_set.vols)} volumes, {gb:.2f} GB, {len(train_set.positives)} motors, "
      f"{len(train_set.hard)} hard spots, {len(train_set)} patches per epoch  {time.time() - start:.0f}s")

# ---------------------------------------------------------------------------
# 5) Only for "4x": speed test (10 batches forward + backward), and epoch time is estimated.
#    If 30 epochs do not fit into MAX_HOURS (with 25% room), the number of epochs is made
#    smaller, so the cosine lr still goes down until the end. After the test the model is
#    built again. The test uses the random generator, so it also changes the start weights
#    of the model. Because of this the order of these lines must not be changed.
# ---------------------------------------------------------------------------
per_val_tomo = None
if S["start"] is None:
    torch.manual_seed(SEED)
    probe = models.UNet3D().to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=LR)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    batch = [train_set[i] for i in range(4)]
    x = torch.stack([b[0] for b in batch]).to(device)
    y = torch.stack([b[1] for b in batch]).to(device)
    for i in range(11):
        if i == 1:
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()
        opt.zero_grad()
        loss = loss_fn(probe(x), y)
        loss.backward()
        opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    per_batch = (time.time() - t1) / 10
    start = time.time()
    probe.eval()
    with torch.no_grad():
        v, m = data.load_downsampled(VOL / f"{val_tomos.tomo_id.iloc[0]}.npz")
        models.predict_heatmap(probe, models.normalize_volume(v), patch=PATCH, overlap=0.5, device=device)
    per_val_tomo = time.time() - start
    est = per_batch * len(train_set) / 4 + per_val_tomo * len(val_tomos)
    gpu_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0
    print(f"speed test: batch {per_batch:.3f}s, val tomogram {per_val_tomo:.1f}s ({v.shape}) -> "
          f"estimated epoch ~{est / 60:.0f} min, GPU memory {gpu_gb:.1f} GB")
    del probe, opt, x, y, batch
    if device == "cuda":
        torch.cuda.empty_cache()
    fit = int(MAX_HOURS * 3600 / (est * 1.25))
    if fit < EPOCHS:
        print(f"WARNING: {EPOCHS} epochs do not fit into {MAX_HOURS} hours, lowered to {fit}")
        EPOCHS = fit
    assert EPOCHS >= 8, f"only {EPOCHS} epochs fit, too slow"
    model = models.UNet3D()

# ---------------------------------------------------------------------------
# 6) Training. "4x": from scratch with cosine lr. Rounds: from the start model, same lr in every epoch
# ---------------------------------------------------------------------------
print(f"model: {models.count_parameters(model)} parameters, patch {PATCH}, sigma {SIGMA}, "
      f"{EPOCHS} epochs, lr {LR}, seed {SEED}, at most {MAX_HOURS} hours")
history = train.train(model, train_set, val_tomos, val_labels, VOL, out_dir=OUT,
                      epochs=EPOCHS, lr=LR, patch=PATCH, seed=SEED,
                      lr_schedule=S["lr_schedule"], max_hours=MAX_HOURS)
best = max(history, key=lambda r: r["val_f2"])
print(f"BEST {STAGE} (no TTA): epoch {best['epoch']}, F2 {best['val_f2']:.3f}, "
      f"tp {best['tp']} fp {best['fp']} fn {best['fn']}")

# ---------------------------------------------------------------------------
# 7) Submit folder is made now, so if the TTA step stops, best.pt and src/ are still ready
# ---------------------------------------------------------------------------
shutil.copytree(Path(REPO) / "src", OUT / "src", dirs_exist_ok=True)
for junk in OUT.glob("src/**/__pycache__"):
    shutil.rmtree(junk)

# ---------------------------------------------------------------------------
# 8) Best epoch is predicted on val with 8-view TTA, and the threshold for submit_cnn.py is chosen.
#    "4x": this is skipped if it does not fit into the Kaggle time limit (about 8 x the time without TTA).
# ---------------------------------------------------------------------------
elapsed_h = (time.time() - T0) / 3600
tta_h = 8 * per_val_tomo * len(val_tomos) / 3600 * 1.3 if per_val_tomo is not None else 0.0
if elapsed_h + tta_h > KAGGLE_LIMIT_H:
    print(f"TTA SKIPPED: {elapsed_h:.1f} hours passed + estimated TTA {tta_h:.1f} hours > "
          f"{KAGGLE_LIMIT_H} hours. best.pt is saved, do the TTA in another notebook.")
else:
    best_model, _ = train.load_best(OUT, device=device)
    start = time.time()
    preds = models.HeatmapCNN(best_model, VOL, patch=PATCH, device=device, n_tta=8).predict(val_tomos)
    preds.to_csv(Path(WORK) / S["val_csv"], index=False)
    t, f2, c = train.best_threshold(preds, val_labels)
    tta_s = time.time() - start
    print(f"{STAGE} + TTA8: F2 {f2:.3f}, threshold {t!r}, tp {c['tp']} fp {c['fp']} fn {c['fn']}  "
          f"{tta_s:.0f}s = {tta_s / len(val_tomos):.1f}s per tomogram")
    json.dump({"threshold_tta8": t, "val_f2": f2, "factor": FACTOR, **c},
              open(OUT / "threshold_tta8.json", "w"))
print("submit folder:", sorted(p.name for p in OUT.iterdir()),
      f"| in submit_cnn.py FACTOR = {FACTOR} | total {(time.time() - T0) / 3600:.1f} hours")
