"""Loader for the UCI HAR Using Smartphones dataset.

Fixed raw-signal channel order (documented, not assumed anywhere downstream):
body_acc_x, body_acc_y, body_acc_z,
total_acc_x, total_acc_y, total_acc_z,
body_gyro_x, body_gyro_y, body_gyro_z.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ACTIVITY_NAMES = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}

CHANNEL_ORDER = (
    "body_acc_x", "body_acc_y", "body_acc_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
)


@dataclass
class Split:
    features: np.ndarray       # (n_windows, 561)
    raw: np.ndarray            # (n_windows, 128, 9)
    labels: np.ndarray         # (n_windows,) ints 1..6
    subjects: np.ndarray       # (n_windows,) ints


def _dataset_root(data_root: Path) -> Path:
    # accepts either the folder directly containing train/test, or the
    # download's doubled "UCI HAR Dataset/UCI HAR Dataset" layout.
    candidate = data_root / "UCI HAR Dataset"
    if (candidate / "train").exists():
        return candidate
    if (data_root / "train").exists():
        return data_root
    raise FileNotFoundError(
        f"Could not find a 'train' folder under {data_root} or {candidate}. "
        "See data/README.md for acquisition instructions."
    )


def _load_raw_signals(split_dir: Path, split_name: str) -> np.ndarray:
    channels = []
    for channel in CHANNEL_ORDER:
        path = split_dir / "Inertial Signals" / f"{channel}_{split_name}.txt"
        channels.append(np.loadtxt(path))
    # each entry is (n_windows, 128); stack along a new last axis -> (n_windows, 128, 9)
    return np.stack(channels, axis=-1)


def _load_split(root: Path, split_name: str) -> Split:
    split_dir = root / split_name
    features = np.loadtxt(split_dir / f"X_{split_name}.txt")
    labels = np.loadtxt(split_dir / f"y_{split_name}.txt", dtype=int)
    subjects = np.loadtxt(split_dir / f"subject_{split_name}.txt", dtype=int)
    raw = _load_raw_signals(split_dir, split_name)
    return Split(features=features, raw=raw, labels=labels, subjects=subjects)


def load_har(data_root: str | Path) -> tuple[Split, Split]:
    """Load the official train and test splits.

    Parameters
    ----------
    data_root:
        Path to the folder that contains (directly, or one level down inside
        a repeated "UCI HAR Dataset" folder) the official `train/` and
        `test/` subfolders.

    Returns
    -------
    (train, test) : tuple of Split
    """
    root = _dataset_root(Path(data_root))
    train = _load_split(root, "train")
    test = _load_split(root, "test")
    return train, test
