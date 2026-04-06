"""
01_load_data.py — Load and inspect the vim-1 dataset.

Run this first to verify data paths and inspect shapes/distributions.
"""

import sys
import yaml
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.data_loading import load_stimuli, load_responses, normalize_images_to_uint8


def main():
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    output_dir = Path(cfg["data"]["output_dir"]) / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load stimuli ---
    stim = load_stimuli(cfg["data"]["stimuli_path"])

    # --- Load responses ---
    roi_cfg = cfg["roi"]["use"]
    roi_indices = None if roi_cfg == "all" else roi_cfg
    resp = load_responses(
        cfg["data"]["responses_path"],
        subject=cfg["data"]["subject"],
        roi_indices=roi_indices,
    )

    # --- Visualize sample stimuli ---
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle("Sample Training Images", fontsize=14)
    for i, ax in enumerate(axes.flat):
        ax.imshow(stim["train"][i], cmap="gray")
        ax.set_title(f"Image {i}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_dir / "sample_stimuli.png", dpi=150)
    plt.close()
    print(f"Saved sample stimuli to {output_dir / 'sample_stimuli.png'}")

    # --- Voxel response distribution ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(resp["train"].flatten(), bins=100, alpha=0.7)
    axes[0].set_title("Training Voxel Response Distribution")
    axes[0].set_xlabel("Z-scored response")
    axes[1].hist(resp["val"].flatten(), bins=100, alpha=0.7, color="orange")
    axes[1].set_title("Validation Voxel Response Distribution")
    axes[1].set_xlabel("Z-scored response")
    plt.tight_layout()
    plt.savefig(output_dir / "voxel_distributions.png", dpi=150)
    plt.close()
    print(f"Saved voxel distributions to {output_dir / 'voxel_distributions.png'}")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("DATA SUMMARY")
    print("=" * 60)
    print(f"Training images:    {stim['train'].shape}")
    print(f"Validation images:  {stim['val'].shape}")
    print(f"Training voxels:    {resp['train'].shape}")
    print(f"Validation voxels:  {resp['val'].shape}")
    print(f"Pixel range:        [{stim['train'].min():.3f}, {stim['train'].max():.3f}]")
    print(f"Voxel range:        [{resp['train'].min():.3f}, {resp['train'].max():.3f}]")
    print("=" * 60)


if __name__ == "__main__":
    main()
