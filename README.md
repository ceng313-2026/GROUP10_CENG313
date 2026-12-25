# GROUP10_CENG313: Locating Bacterial Flagellar Motors

CENG313 Introduction to Data Science (Gazi University), group project.

## Competition

- **Kaggle competition:** [BYU - Locating Bacterial Flagellar Motors 2025](https://www.kaggle.com/competitions/byu-locating-bacterial-flagellar-motors-2025)
- **Task:** For each cryo-ET tomogram (3D image of a bacterium), decide whether it contains a flagellar motor and, if so, predict the motor center as (z, y, x) voxel coordinates.
- **Metric:** F2 score. A prediction counts as correct if it lies within 1000 Å (Euclidean distance) of the true motor center.

## Dataset

### Competition data

- **648 training tomograms**, each stored as a folder of 2D JPEG slices along z (`train/<tomo_id>/slice_XXXX.jpg`), about 70 GB in total.
- `train_labels.csv`: one row per motor with the motor center (`Motor axis 0/1/2` = z, y, x in voxels), the tomogram shape, the voxel spacing (Å per voxel) and the number of motors. Tomograms without a motor appear once with coordinates -1.
- The test set is hidden; Kaggle re-runs the submission notebook on it.
- 362 of the 648 tomograms (56%) contain at least one motor, 286 contain none; 313 contain exactly one motor, 49 contain 2–10. The label file has 451 motor coordinates (`Number of motors` sums to 455, so 4 motors are counted but not labelled).
- Voxel spacing takes 10 values between 6.5 and 19.7 Å, so the 1000 Å threshold is 51–154 voxels. Sizes: 300–800 slices in z, 924–1912 voxels in y and x.

### Key EDA findings (notebook sections 2–7)

- Motors cluster around the middle in z but are spread over most of the y–x plane; a fixed guess is within 1000 Å of only 9 of 451 motors (median distance ≈ 4,250 Å). This is why B1 scores ≈ 0.01.
- Motors look different from tomogram to tomogram, and slice brightness does not separate tomograms with and without a motor, so a model has to learn local shape.
- After 8x downsampling the cell edge and the flagellum are still visible and 1000 Å is still about 8 voxels, so the downsampled data is fine enough for B2.

### Downsampled data (our preprocessing)

The raw data does not fit in Colab, so `kaggle/downsample_train.py` shrinks every training tomogram **8x on all three axes** by block averaging (each 8 consecutive slices are averaged in z, each slice is reduced 8x8 in y and x). Averaging instead of skipping slices also lowers the noise. Because the factor is the same on every axis, coordinates convert by a single division (`z_small = z / 8`).

The script ran on Kaggle (CPU) in about 20 minutes and produced **0.35 GB**, published as the public Kaggle Dataset [`yasunl/group10-byu-downsampled-8x`](https://www.kaggle.com/datasets/yasunl/group10-byu-downsampled-8x):

| File                        | Content                                                                                                                                           |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `downsampled/<tomo_id>.npz` | `volume` (uint8, Z/8 x Y/8 x X/8) plus `orig_z`, `orig_y`, `orig_x`, `voxel_spacing`, `factor`. Read with `src.data.load_downsampled()`           |
| `labels_downsampled.csv`    | `train_labels.csv` plus `z_s`, `y_s`, `x_s`: motor coordinates in the small volume (-1 = no motor)                                                |
| `examples/<tomo_id>.npz`    | Full-resolution motor slice and 9-slice crops around the motor for 12 tomograms with a motor; middle slice of 4 tomograms without one (image EDA) |

For Assignment 2 the same script with `FACTOR = 4` made a **4x** version (3.06 GB, same file layout), and the trained weights of the final model are a dataset too. Both are public:

- [`salihozcam/group10-byu-downsampled-4x`](https://www.kaggle.com/datasets/salihozcam/group10-byu-downsampled-4x)
- [`salihozcam/group10-cnn-4x-hardneg-weights`](https://www.kaggle.com/datasets/salihozcam/group10-cnn-4x-hardneg-weights)

## Approach

### Assignment 1: EDA and baselines

| Baseline | Idea                                                                                                                                                                           |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| B0       | Always predict "no motor" (-1, -1, -1)                                                                                                                                         |
| B1       | Always predict the mean normalized motor position from the training set                                                                                                        |
| B2       | Classical ML patch classifier (Random Forest) on the downsampled volumes; a sliding window picks the most likely location. Threshold 0 was best, so B2 always predicts a motor |

### Assignment 2: Proposed solution

A small **3D U-Net** (16-32-64 channels, 339,569 parameters) predicts a heatmap of the motor centre. The brightest voxel is the predicted position and its value is the confidence; below a threshold chosen on validation the tomogram gets "no motor".

| Part | What we did |
| ---- | ----------- |
| Data | 4x downsampled tomograms (a motor is about 8 voxels wide instead of about 4 on 8x data), crops of 48 x 128 x 128 voxels, Gaussian target with sigma 4 |
| Training | 30 epochs from scratch, then 10 epochs with new hard negatives: wrong bright spots of the earlier models on training tomograms (`kaggle/train_cnn_4x.py`) |
| Prediction | Overlapping windows over the whole tomogram, averaged over 8 turned/mirrored views (TTA) |

Why hard negatives: in the error analysis of our first CNN, 21 of the 23 missed validation motors were lost because another spot was brighter than the motor. All steps and experiments are in `assignment2_solution.ipynb`.

## Results

| Model | Validation F2 | Kaggle public | Kaggle private |
| ----- | ------------- | ------------- | -------------- |
| B0    | 0.0000        | 0.00000       | 0.00000        |
| B1    | 0.0426        | 0.01043       | 0.00801        |
| B2    | 0.2582        | 0.10245       | 0.07515        |
| **CNN (3D U-Net, 4x, hard negatives, 8-view TTA), final** | **0.8101** | **0.42746** | **0.43599** |

Validation: 518 train / 130 validation tomograms (`splits/val_ids.csv`). For Kaggle, B1 and B2 are trained on all 648 train tomograms; the CNN is trained only on the 518 train tomograms. The CNN's threshold and best epoch were chosen on the validation split, so its validation F2 is optimistic. Details: `assignment1_eda_baseline.ipynb`, sections 8–11 (baselines) and `assignment2_solution.ipynb`, sections 7–10 (CNN).

## Kaggle submission history

The competition is closed, so all scores are **late submissions** (public and private score, not placed on the leaderboard). B1 was submitted from Yasin's Kaggle account, all others from Salih's.

| B1 (Yasin) | B0, B2 (Salih) |
| --- | --- |
| ![B1 late submission](submissions/kaggle_b1.png) | ![B0 and B2 late submissions](submissions/kaggle_b0_b2.png) |

CNN submissions (Salih; the first score column is private, the second is public):

![CNN late submissions](submissions/kaggle_cnn.png)

Check run of the final model with 1 GPU (same score as with 2 GPUs):

![Check run with 1 GPU](submissions/kaggle_cnn_1gpu.png)

| Date       | Method                                                | Public score | Private score | Notes                                                                          |
| ---------- | ----------------------------------------------------- | ------------ | ------------- | ------------------------------------------------------------------------------ |
| 2026-11-02 | B1: mean normalized position                          | 0.01043      | 0.00801       | Every tomogram predicted as positive; almost no prediction falls within 1000 Å |
| 2026-11-09 | B2: patch classifier (Random Forest) + sliding window | 0.10245      | 0.07515       | Trained on all 648 tomograms; always predicts a motor                          |
| 2026-11-10 | B0: always no motor                                   | 0.00000      | 0.00000       | Lower bound                                                                    |
| 2026-12-20 | CNN v1: 3D U-Net heatmap, 8x data | 0.15243 | 0.18231 | Val F2 0.580, threshold 0.042 |
| 2026-12-20 | CNN v1 + 8-view TTA | 0.20080 | 0.24137 | Val F2 0.635, threshold 0.0333 |
| 2026-12-21 | CNN v1 + hard negative round 1 + TTA | 0.29002 | 0.28745 | Val F2 0.667, threshold 0.068 |
| 2026-12-21 | CNN 8x + hard negative round 2 + TTA | 0.31553 | 0.35872 | Val F2 0.681, threshold 0.0595 |
| 2026-12-22 | CNN 4x data + TTA | 0.29227 | 0.32549 | Val F2 0.701, threshold 0.1039 |
| 2026-12-22 | CNN 4x + hard negative round 2 + TTA (2 GPU) | 0.41322 | 0.42028 | Val F2 0.864, threshold 0.2165 |
| 2026-12-22 | CNN 4x + hard negative round 1 + TTA (2 GPU), **final model** | 0.42746 | 0.43599 | Val F2 0.810, threshold 0.1375. Chosen for the higher mean of public and private |
| 2026-12-23 | Final model again with 1 GPU (`kaggle/submit_cnn.py`) | 0.42746 | 0.43599 | Check run, same score as with 2 GPUs |

## Getting the data

The data is not committed (`data/` is in `.gitignore`). You need a Kaggle account and an API token (`kaggle.json`: Kaggle → Settings → API → Create New Token).

- **Downsampled data (used by the notebooks, 0.35 GB):** the notebook downloads it automatically. By hand:
  ```bash
  kaggle datasets download -d yasunl/group10-byu-downsampled-8x -p data --unzip
  ```
- **4x data and CNN weights (Assignment 2):** the Assignment 2 notebook downloads the weights and only the few 4x volumes it uses.
- **Raw competition data (about 70 GB, only needed to rebuild the downsampled data):** join the competition and accept its rules on the [competition page](https://www.kaggle.com/competitions/byu-locating-bacterial-flagellar-motors-2025), then
  ```bash
  kaggle competitions download -c byu-locating-bacterial-flagellar-motors-2025 -p data
  ```
  `kaggle/downsample_train.py` builds the downsampled dataset from it (run on Kaggle, about 20 minutes on CPU).

## How to run

### Assignment 2 (proposed solution)

1. Open `assignment2_solution.ipynb` in Google Colab: [open in Colab](https://colab.research.google.com/github/ceng313-2026/GROUP10_CENG313/blob/main/assignment2_solution.ipynb). A GPU runtime is faster (Runtime → Change runtime type → T4 GPU), a CPU also works.
2. "Run all", and upload your `kaggle.json` when the download cell asks for it.
3. Training is skipped by default (`TRAIN = False`): the trained weights are downloaded, and one to three validation tomograms are predicted again to check them against the saved predictions. Section 9 predicts four more for the heatmap images (about 2 minutes on a GPU, about 12 on a CPU). The full training is in `kaggle/train_cnn_4x.py`.

### Assignment 1 (EDA and baselines)

1. Open `assignment1_eda_baseline.ipynb` in Google Colab: [open in Colab](https://colab.research.google.com/github/ceng313-2026/GROUP10_CENG313/blob/main/assignment1_eda_baseline.ipynb) (or File → Open notebook → GitHub → `ceng313-2026/GROUP10_CENG313`).
2. Run the first cell: it clones this repository and adds `src/` to the Python path.
3. Run the data download cell and upload your `kaggle.json` (Kaggle → Settings → API → Create New Token). It downloads our downsampled dataset `yasunl/group10-byu-downsampled-8x` (0.35 GB). The dataset is public, so any Kaggle account works.
4. Run the remaining cells top to bottom ("Run all" takes about 15 minutes on a Colab CPU, mostly training B2).

Scripts in `kaggle/` run as Kaggle notebooks, with instructions at the top of each file: `downsample_train.py` builds the downsampled dataset, `submit_baseline.py` makes the B0/B1 submissions, `submit_b2.py` makes the B2 submission (it also needs our downsampled dataset as input), `train_cnn_4x.py` trains the 4x CNN, `submit_cnn.py` and `submit_cnn_2gpu.py` make the CNN submission with one or two GPUs.

## Repository structure

```
GROUP10_CENG313/
├── README.md
├── requirements.txt
├── assignment1_eda_baseline.ipynb   # Assignment 1: EDA + baselines (run in Colab)
├── assignment2_solution.ipynb       # Assignment 2: 3D U-Net solution (run in Colab)
├── src/
│   ├── data.py      # loading and downsampling tomograms, 3D training crops
│   ├── plots.py     # EDA and evaluation plots
│   ├── utils.py     # F2 metric, validation split, results table, error table
│   ├── models.py    # baselines B0, B1, B2; 3D U-Net and its prediction
│   └── train.py     # CNN training, threshold choice, hard negatives
├── kaggle/          # scripts run as Kaggle notebooks
│   ├── downsample_train.py   # builds the downsampled dataset
│   ├── submit_baseline.py    # B0 / B1 submission
│   ├── submit_b2.py          # B2 submission
│   ├── train_cnn_4x.py       # 4x CNN training and hard negative rounds
│   ├── submit_cnn.py         # CNN submission, 1 GPU
│   └── submit_cnn_2gpu.py    # CNN submission, 2 GPUs (used for the final model)
├── results/                  # saved validation predictions, training histories, threshold
├── splits/val_ids.csv        # fixed validation split (130 tomograms)
├── tests/test_utils.py       # hand-checked test of the F2 metric
├── submissions/              # screenshots of our Kaggle submission scores
├── data/                     # downloaded data, NOT committed (see .gitignore)
└── notebooks/drafts/         # each member's working notebooks (kaan_eda, kaan_eval, kaan_error_analysis, salih_baseline, salih_cnn)
```

## Team

| Name                    | Student ID  | GitHub                |
| ----------------------- | ----------- | --------------------- |
| Yasin Ünal              | 23118080001 | yasunl                |
| Abdullah Kaan Yurtseven | 23118080027 | AbdullahKaanYurtseven |
| Salih Özçam             | 23118080016 | ozcamm                |

## Progress log

| Date       | Member | Work                                                                                                 |
| ---------- | ------ | ---------------------------------------------------------------------------------------------------- |
| 2026-11-02 | Yasin  | Repository created, initial project structure                                                        |
| 2026-11-02 | Yasin  | First Kaggle late submission (B1); fixed data folder path on Kaggle                                  |
| 2026-11-04 | All    | Tasks split: Yasin data and integration, Kaan EDA, Salih baselines                                   |
| 2026-11-08 | Yasin  | Downsampled all 648 training tomograms 8x on Kaggle, published the dataset                   |
| 2026-11-08 | Salih  | F2 metric test, validation split saved (`splits/val_ids.csv`), B0/B1 validation scores               |
| 2026-11-09 | Yasin  | Notebook downloads the downsampled dataset; README dataset section                                   |
| 2026-11-09 | Salih  | B2 patch classifier + sliding window (`src/models.py`), B2 Kaggle submission (`kaggle/submit_b2.py`) |
| 2026-11-09 | Kaan   | EDA sections 1–4: problem, data description, metadata and motor location EDA (`src/plots.py`)        |
| 2026-11-10 | Salih  | Baseline notebook (`notebooks/drafts/salih_baseline.ipynb`), results in README                       |
| 2026-11-10 | Kaan   | Image EDA (full resolution vs 8x downsampled), summary of observations                               |
| 2026-11-11 | Yasin  | Merged all work into `assignment1_eda_baseline.ipynb`, README and requirements completed             |
| 2026-11-11 | Yasin  | Repository and downsampled dataset made public; setup cell clones without a token                    |
| 2026-11-11 | Yasin  | Moved the repository to the ceng313-2026 organization                                                |
| 2026-11-11 | Yasin  | Notebook: data overview (3.1), preprocessing decisions (8), Kaggle submissions section; README links |
| 2026-12-14 | Salih  | Small 3D U-Net (16-32-64 channels) for the motor heatmap (`src/models.py`) |
| 2026-12-18 | Salih  | Sliding window heatmap prediction for the whole tomogram |
| 2026-12-19 | Yasin  | 3D training crops with Gaussian heatmap targets (`MotorPatchDataset`), first CNN submission script, Assignment 2 notebook skeleton |
| 2026-12-19 | Salih  | Training loop with per-epoch validation F2 (`src/train.py`), CNN v1 trained on 8x data (val F2 0.580) |
| 2026-12-20 | Salih  | 8-view TTA, first CNN Kaggle submissions |
| 2026-12-21 | Salih  | Error analysis, hard negative fine-tuning (2 rounds), cosine lr and time limit in `src/train.py` |
| 2026-12-21 | Kaan   | Evaluation functions: results table and threshold curve (`src/utils.py`), `kaan_eval` notebook |
| 2026-12-22 | Kaan   | B2 and CNN rows in the validation results table |
| 2026-12-22 | Salih  | 4x model and its hard negative rounds (`kaggle/train_cnn_4x.py`), 2 GPU submission (`kaggle/submit_cnn_2gpu.py`) |
| 2026-12-23 | Salih  | Final model frozen (4x, hard negative round 1), results files and CNN draft notebook |
| 2026-12-23 | Yasin  | Merged the final model into `assignment2_solution.ipynb`, README for Assignment 2 |
| 2026-12-23 | Kaan   | Evaluation plots: threshold–F2, precision–recall and distance histograms (`src/plots.py`) |
| 2026-12-23 | Salih  | Augmentation on / off experiment, corrections in the CNN texts |
| 2026-12-24 | Kaan   | Interpretation of the results and error analysis of the final model (`notebooks/drafts/kaan_error_analysis.ipynb`) |
| 2026-12-24 | Yasin  | Merged the evaluation, experiments and error analysis into `assignment2_solution.ipynb` |
