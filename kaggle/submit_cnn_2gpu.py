"""Kaggle submission of a 4x model with 2 GPUs (Kaggle "GPU T4 x2").

Owner: Salih (model and training).

kaggle/submit_cnn.py uses only one GPU. With the 4x model and 8-view TTA one test tomogram
takes about 25 s on the GPU, so the hidden test run (about 900 tomograms) takes 6-7 hours.
This file does the same calculation, only 2 GPUs predict different tomograms at the same time.
Every tomogram is predicted the same as submit_cnn.py (same model, 8 TTA views, overlap 0.5,
batch 4, same threshold), and the JPEGs are read in parallel with all CPU cores like there.
Because of this the submission is the same as submit_cnn.py's submission (tested on fake data:
submission.csv is byte by byte the same as submit_cnn.py with FACTOR = 4).

Check before the test: 3 val tomograms are predicted again from the competition JPEGs, at
least one on each GPU. Peak place and value must be the same as in the val CSV of the training
notebook, if not it stops. The threshold is written by hand and it must be the same as
threshold_tta8.json.

How to use:
  1. Kaggle -> competition page -> Code -> New Notebook
     Settings: Internet OFF, Accelerator GPU T4 x2
  2. Add Input -> Your Work -> Notebooks: only the training notebook of the model
     (e.g. "group10-cnn-4x-hardneg2-train", kaggle/train_cnn_4x.py). It has <MODEL_DIR>/best.pt,
     history.json, threshold_tta8.json, src/ and the val CSV.
  3. MODEL_DIR, VAL_CSV and THRESHOLD below are set for the final model (4x-hn). For another
     model they are changed (4x-hn2: "cnn_4x_hardneg2" / "val_preds_4x_hardneg2_tta8.csv"),
     and THRESHOLD is set to the full number in its threshold_tta8.json.
     The final model gave Kaggle private 0.436 / public 0.427 with this file.
  4. This whole file is pasted into one cell and Run All is done. The "devices" line must show
     2 GPUs and every "check" line must end with OK.
  5. "Save Version" -> "Save & Run All (Commit)", after that Output -> "Submit" (late submission)
"""

import json
import os
import queue
import sys
import threading
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/submission.csv")
MODEL_DIR = "cnn_4x_hardneg"                    # output folder of the training notebook (final model, 4x-hn)
VAL_CSV = "val_preds_4x_hardneg_tta8.csv"       # val predictions of the same notebook
THRESHOLD = 0.137479268014431                   # full number of "+ TTA8 ... threshold" in the training log (compared with threshold_tta8.json)
FACTOR, N_TTA, OVERLAP, BATCH = 4, 8, 0.5, 4    # the threshold was measured with these settings; do not change
N_CHECK = 3
RERUN = bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))     # is this the hidden run after Submit


# input files are listed one time; train/ and test/ folders (hundreds of thousands of JPEGs) are not entered
FILES = []
for root, dirs, names in os.walk(INPUT, followlinks=True):
    dirs[:] = [d for d in dirs if d not in ("train", "test")]
    FILES += [Path(root) / n for n in names]


def one(name, folder=None):
    hits = [p for p in FILES if p.name == name and folder in (None, p.parent.name)]
    hits = list({p.resolve(): p for p in hits}.values())     # the same file seen from two paths is counted once
    assert len(hits) == 1, f"{folder or ''}/{name}: there must be one, found {hits}"
    return hits[0]


DATA = one("train_labels.csv").parent
W = one("best.pt", MODEL_DIR).parent
one("best.pt")                                  # stops if another input has a best.pt too
CSV = one(VAL_CSV)
sys.path.insert(0, str(W))
import torch  # noqa: E402
from src import data, models  # noqa: E402

run = json.load(open(W / "history.json"))
thr_file = json.load(open(W / "threshold_tta8.json"))
best = max(run["history"], key=lambda r: r["val_f2"])
patch = tuple(run["settings"]["patch"])
assert THRESHOLD is not None and THRESHOLD == thr_file["threshold_tta8"], \
    f"THRESHOLD {THRESHOLD} != threshold_tta8.json {thr_file['threshold_tta8']!r}: write the number from the log"
assert thr_file.get("factor", FACTOR) == FACTOR and patch == (48, 128, 128), (thr_file, patch)
print("Competition data:", DATA, "\nWeights and code:", W)
print(f"best epoch {best['epoch']}: val F2 {best['val_f2']:.3f} (no TTA), patch {patch} | "
      f"TTA8 val F2 {thr_file['val_f2']:.3f}, threshold {THRESHOLD:.4f}")



def downsample(tomo_dir):
    return Path(tomo_dir).name, data.downsample_tomogram(tomo_dir, factor=FACTOR)


# CPU workers that read the JPEGs are opened at the start, before GPUs and threads, so fork is safe
pool = Pool()

n_gpu = torch.cuda.device_count()
assert RERUN or n_gpu == 2, f"{n_gpu} GPU seen: choose Accelerator = GPU T4 x2"
devices = [f"cuda:{i}" for i in range(n_gpu)] or ["cpu"]
nets = {}
for d in devices:
    m = models.UNet3D()
    m.load_state_dict(torch.load(W / "best.pt", map_location="cpu"))
    nets[d] = m.to(d).eval()
print(f"devices: {devices} | parameters: {models.count_parameters(nets[devices[0]])}")


def predict(vol, device):
    with torch.no_grad():
        heat = models.predict_heatmap_tta(nets[device], models.normalize_volume(vol), N_TTA, patch=patch,
                                          overlap=OVERLAP, batch_size=BATCH, device=device)
    (z, y, x), p = models.find_peak(heat)
    return models.to_original(z, y, x, FACTOR), p


def run_all(dirs, on_result):
    """CPU workers read the JPEGs; one thread per GPU takes the next volume and predicts it."""
    q, lock, errors = queue.Queue(maxsize=2 * len(devices)), threading.Lock(), []

    def gpu_worker(device):
        while True:
            item = q.get()
            if item is None:
                return
            try:
                zyx, p = predict(item[1], device)
                with lock:
                    on_result(item[0], zyx, p, device)
            except Exception as e:  # noqa: BLE001
                errors.append(e)

    threads = [threading.Thread(target=gpu_worker, args=(d,), daemon=True) for d in devices]
    for t in threads:
        t.start()
    try:
        for item in pool.imap(downsample, dirs):
            if errors:
                break
            q.put(item)
    finally:
        # GPU threads are stopped even if reading a JPEG fails, so the cell does not hang
        for _ in threads:
            q.put(None)
        for t in threads:
            t.join()
    if errors:
        raise errors[0]


# 1) Check: val tomograms predicted again from the JPEGs must be the same as the val CSV. It is done one by one
#    and the tomograms are given to the GPUs in turn, so every GPU is surely checked.
#    It is skipped in the hidden run after Submit: it already passed in the commit, and the hidden run
#    should not depend on the train/ folder.
val = pd.read_csv(CSV).set_index("tomo_id")
assert len(val) == 130
if RERUN:
    print("hidden test run: check skipped (it was done in the commit)")
else:
    start, seen = time.time(), set()
    check_ids = list(val.index[:max(N_CHECK, len(devices))])
    for i, (tomo_id, vol) in enumerate(pool.imap(downsample, [DATA / "train" / t for t in check_ids])):
        device = devices[i % len(devices)]
        zyx, p = predict(vol, device)
        ref = val.loc[tomo_id]
        d = np.abs(np.array(zyx) - ref[["z", "y", "x"]].to_numpy(float)).max()
        ok = d == 0 and abs(p - ref.prob) < 1e-3
        seen.add(device)
        print(f"check {tomo_id} ({device}): peak {p:.4f} (CSV {ref.prob:.4f}), place difference {d:.0f}  "
              f"{'OK' if ok else 'NOT SAME!'}", flush=True)
        assert ok, "prediction from the JPEGs is not the same as the val CSV"
    assert seen == set(devices), f"not every GPU was checked: {seen}"
    print(f"check done {time.time() - start:.0f}s")

# 2) Test
test_dirs = sorted(p for p in (DATA / "test").iterdir() if p.is_dir())
print(len(test_dirs), "test tomograms")
rows, start = [], time.time()


def collect(tomo_id, zyx, p, device):
    rows.append({"tomo_id": tomo_id, "z": zyx[0], "y": zyx[1], "x": zyx[2], "prob": p})
    print(f"{len(rows)}/{len(test_dirs)} {tomo_id} ({device}): peak {p:.3f} at {zyx}  "
          f"{time.time() - start:.0f}s", flush=True)


run_all(test_dirs, collect)
pool.close()
pool.join()
assert len(rows) == len(test_dirs)
preds = models.with_threshold(pd.DataFrame(rows).sort_values("tomo_id"), THRESHOLD)
submission = preds[["tomo_id", "z", "y", "x"]].rename(
    columns={"z": "Motor axis 0", "y": "Motor axis 1", "x": "Motor axis 2"})
submission.to_csv(OUT, index=False)
print(submission)
print(f"Wrote {len(submission)} rows to {OUT}; {int((submission['Motor axis 0'] >= 0).sum())} with a motor")
