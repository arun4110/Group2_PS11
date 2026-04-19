"""
testdataloader.py
=================
Data loading utilities for the two-stage bearing fault pipeline.

Two distinct loading functions are provided:

  load_train_dataset()
      Loads ALL samples from every folder's  train.mat  file.
      Used to train the Anomaly Detector (Stage 1).

  load_test_dataset()
      Loads ALL samples from every folder's  test.mat  file.
      Used for:
        * Anomaly Detector evaluation  (full test set, no split needed)
        * Classifier train/test split   (75 / 25 stratified split)

  stratified_split(X, PHYS, y, groups, test_size=0.25)
      Stratified split within the loaded set — keeps every label in
      both halves.  Used to create classifier train / eval partitions
      from the test.mat data.
"""

import os
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import StratifiedShuffleSplit

from dataprocessor import (
    preprocess_signal,
    envelope_spectrum,
    physics_features,
)

BASE_DIR   = "C:/Users/arunk/Downloads/files/SCA bearing dataset"
FOLDER_IDS = list(range(1, 8)) + [11]   # 1,2,3,4,5,6,7,11

# campaign_progress: 0.0 for folder 1 -> 1.0 for folder 11
_PROGRESS_MAP = {fid: i / (len(FOLDER_IDS) - 1)
                 for i, fid in enumerate(FOLDER_IDS)}


# ---------------------------------------------------------------------------
# LOW-LEVEL LOADER
# ---------------------------------------------------------------------------

def _load_folder(fid: int, split: str):
    path = os.path.join(BASE_DIR, str(fid), f"{split}.mat")

    if not os.path.exists(path):
        print(f"[WARN] Missing file: {path}")
        return None

    data = loadmat(path)
    if 'DS' not in data:
        print(f"[WARN] 'DS' key not found in folder {fid}/{split}")
        return None

    ds = data['DS'][0, 0]
    signals_raw = np.array(ds[3])
    if signals_raw.ndim == 1:
        signals_raw = signals_raw[np.newaxis, :]

    fs     = float(np.array(ds[4]).ravel()[0])
    rpm    = float(np.array(ds[5]).ravel()[0])
    labels = np.array(ds[7]).ravel()

    return signals_raw, fs, rpm, labels


# ---------------------------------------------------------------------------
# FEATURE EXTRACTION HELPER
# ---------------------------------------------------------------------------

def _build_from_split(split: str):
    X, PHYS, y, groups = [], [], [], []

    for fid in FOLDER_IDS:
        result = _load_folder(fid, split)
        if result is None:
            continue

        signals, fs, rpm, labels = result
        campaign_progress = _PROGRESS_MAP[fid]

        for i in range(len(signals)):
            label = int(labels[i])
            if label < 0:
                continue

            raw_sig = np.array(signals[i]).ravel()
            sig, new_fs = preprocess_signal(raw_sig, fs)
            if sig is None:
                continue

            freqs, spec = envelope_spectrum(sig, new_fs)
            phys = physics_features(
                sig, freqs, spec, rpm,
                bpfi_mult=5.415,
                bpfo_mult=3.585,
                bsf_mult=2.357,
                ftf_mult=0.398,
                campaign_progress=campaign_progress,
            )

            X.append(sig)
            PHYS.append(phys)
            y.append(label)
            groups.append(fid)

    return (
        np.array(X,      dtype=np.float32),
        np.array(PHYS,   dtype=np.float32),
        np.array(y,      dtype=int),
        np.array(groups, dtype=int),
    )


# ---------------------------------------------------------------------------
# PUBLIC LOADERS
# ---------------------------------------------------------------------------

def load_train_dataset():
    """
    Load ALL samples from every folder's train.mat file.
    Used exclusively to train the Anomaly Detector (Stage 1).
    """
    print("  [DataLoader] Loading train.mat files from all folders ...")
    X, PHYS, y, groups = _build_from_split("train")
    _print_summary("train.mat", y, groups)
    return X, PHYS, y, groups


def load_test_dataset():
    """
    Load ALL samples from every folder's test.mat file.
    Used for:
      1. Full-set evaluation of the Anomaly Detector.
      2. 75/25 stratified split -> classifier train / eval.
    """
    print("  [DataLoader] Loading test.mat files from all folders ...")
    X, PHYS, y, groups = _build_from_split("test")
    _print_summary("test.mat", y, groups)
    return X, PHYS, y, groups


# Legacy alias
def build_dataset(split: str = "train"):
    if split == "train":
        return load_train_dataset()
    else:
        return load_test_dataset()


# ---------------------------------------------------------------------------
# STRATIFIED SPLIT  (creates classifier train/eval from test.mat)
# ---------------------------------------------------------------------------

def stratified_split(X, PHYS, y, groups,
                     test_size: float = 0.25,
                     random_state: int = 42):
    """
    75/25 stratified split within the test.mat dataset.
    Every label is guaranteed to appear in both halves.

    Returns
    -------
    X_train, X_test, PHYS_train, PHYS_test, y_train, y_test
    """
    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(sss.split(X, y))

    y_train      = y[train_idx]
    y_test       = y[test_idx]
    groups_train = groups[train_idx]
    groups_test  = groups[test_idx]

    print(f"\n{'='*55}")
    print(f"  Stratified Split  (test.mat -> classifier train/eval)")
    print(f"  Train : {len(train_idx)} samples  |  Eval : {len(test_idx)} samples")

    for name, sy in [("Train", y_train), ("Eval", y_test)]:
        unique, counts = np.unique(sy, return_counts=True)
        dist = ", ".join(f"label {l}: {c}" for l, c in zip(unique, counts))
        print(f"  {name} label dist : {dist}")

    print(f"  Train folders : {sorted(np.unique(groups_train).tolist())}")
    print(f"  Eval  folders : {sorted(np.unique(groups_test).tolist())}")
    print(f"{'='*55}\n")

    unseen = set(np.unique(y_test).tolist()) - set(np.unique(y_train).tolist())
    if unseen:
        print(f"[WARN] Labels in eval but not in classifier train: {unseen}\n")

    return (
        X[train_idx],    X[test_idx],
        PHYS[train_idx], PHYS[test_idx],
        y_train,         y_test,
    )


# ---------------------------------------------------------------------------
# UTILITY
# ---------------------------------------------------------------------------

def _print_summary(name: str, y: np.ndarray, groups: np.ndarray):
    unique, counts = np.unique(y, return_counts=True)
    dist = ", ".join(f"label {l}: {c}" for l, c in zip(unique, counts))
    print(f"  [{name}] {len(y)} samples | {dist}")
    print(f"  [{name}] Folders present: {sorted(np.unique(groups).tolist())}")
