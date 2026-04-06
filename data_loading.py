"""
Data loading utilities for the vim-1 dataset.

The vim-1 dataset uses MATLAB v7.3 .mat files (HDF5 format).
This module handles loading stimuli, voxel responses, and ROI masks.
"""

import numpy as np
import h5py
from pathlib import Path
from typing import Optional


def load_responses(
    responses_path: str,
    subject: int = 1,
    roi_indices: Optional[list] = None,
) -> dict:
    """
    Load voxel response data from EstimatedResponses.mat.

    Parameters
    ----------
    responses_path : str
        Path to EstimatedResponses.mat
    subject : int
        Subject number (1 or 2)
    roi_indices : list of int, optional
        Which ROIs to include (1=V1, 2=V2, ..., 7=LO).
        If None, all voxels are included.

    Returns
    -------
    dict with keys:
        'train' : np.ndarray, shape (1750, n_voxels)
        'val'   : np.ndarray, shape (120, n_voxels)
        'roi'   : np.ndarray, shape (n_voxels,) — ROI label per voxel
        'vox_idx' : np.ndarray — indices for mapping into 3D volume
    """
    path = Path(responses_path)
    if not path.exists():
        raise FileNotFoundError(f"Response file not found: {path}")

    sfx = f"S{subject}"

    with h5py.File(path, "r") as f:
        print(f"Loading subject {subject} responses from {path.name}...")
        print(f"  Available keys: {list(f.keys())}")

        data_trn = np.array(f[f"dataTrn{sfx}"])  # (n_voxels, 1750) in HDF5
        data_val = np.array(f[f"dataVal{sfx}"])   # (n_voxels, 120) in HDF5
        roi = np.array(f[f"roi{sfx}"]).flatten()
        vox_idx = np.array(f[f"voxIdx{sfx}"])

        # HDF5/MATLAB stores as (voxels, samples) — transpose to (samples, voxels)
        # NOTE: Check actual shape and transpose only if needed
        if data_trn.shape[0] < data_trn.shape[1]:
            # Already (samples, voxels) — unlikely but handle it
            pass
        else:
            data_trn = data_trn.T
            data_val = data_val.T

    print(f"  Training data shape: {data_trn.shape}")
    print(f"  Validation data shape: {data_val.shape}")
    print(f"  ROI labels shape: {roi.shape}")
    print(f"  ROI distribution: { {i: int(np.sum(roi == i)) for i in range(8)} }")

    # Filter by ROI if requested
    if roi_indices is not None:
        mask = np.isin(roi, roi_indices)
        data_trn = data_trn[:, mask]
        data_val = data_val[:, mask]
        roi_filtered = roi[mask]
        print(f"  After ROI filter {roi_indices}: {data_trn.shape[1]} voxels")
    else:
        roi_filtered = roi

    return {
        "train": data_trn,
        "val": data_val,
        "roi": roi_filtered,
        "vox_idx": vox_idx,
    }


def load_stimuli(stimuli_path: str) -> dict:
    """
    Load stimulus images from Stimuli.mat.

    Parameters
    ----------
    stimuli_path : str
        Path to Stimuli.mat

    Returns
    -------
    dict with keys:
        'train' : np.ndarray, shape (1750, 128, 128) — training images
        'val'   : np.ndarray, shape (120, 128, 128) — validation images
    """
    path = Path(stimuli_path)
    if not path.exists():
        raise FileNotFoundError(f"Stimuli file not found: {path}")

    with h5py.File(path, "r") as f:
        print(f"Loading stimuli from {path.name}...")
        print(f"  Available keys: {list(f.keys())}")

        stim_trn = np.array(f["stimTrn"])
        stim_val = np.array(f["stimVal"])

    # Handle potential shape issues (MATLAB stores dimensions differently)
    # Expected: (n_images, 128, 128)
    if stim_trn.ndim == 3 and stim_trn.shape[0] != 1750:
        # Might be (128, 128, 1750) from MATLAB — transpose
        stim_trn = np.transpose(stim_trn, (2, 0, 1))
    if stim_val.ndim == 3 and stim_val.shape[0] != 120:
        stim_val = np.transpose(stim_val, (2, 0, 1))

    print(f"  Training stimuli shape: {stim_trn.shape}")
    print(f"  Validation stimuli shape: {stim_val.shape}")
    print(f"  Pixel value range: [{stim_trn.min():.3f}, {stim_trn.max():.3f}]")

    return {
        "train": stim_trn,
        "val": stim_val,
    }


def normalize_images_to_uint8(images: np.ndarray) -> np.ndarray:
    """
    Convert floating-point luminance images to 0-255 uint8.

    The vim-1 stimuli use mean-subtracted luminance values (approx -0.55 to +0.45).
    This rescales to standard image range.
    """
    img_min = images.min()
    img_max = images.max()
    normalized = ((images - img_min) / (img_max - img_min) * 255).astype(np.uint8)
    return normalized


if __name__ == "__main__":
    # Quick test — update paths as needed
    import yaml

    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    stim = load_stimuli(cfg["data"]["stimuli_path"])
    resp = load_responses(
        cfg["data"]["responses_path"],
        subject=cfg["data"]["subject"],
    )
