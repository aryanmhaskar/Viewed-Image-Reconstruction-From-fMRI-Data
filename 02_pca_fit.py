"""
02_pca_fit.py — Fit PCA on training voxel data.

Fits PCA on training voxels ONLY, transforms both train and val,
and saves the PCA model + transformed data + variance plots.
"""

import sys
import yaml
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.data_loading import load_responses
from utils.decoding import fit_pca, transform_pca


def main():
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    output_dir = Path(cfg["data"]["output_dir"])
    pca_dir = output_dir / "pca"
    fig_dir = output_dir / "figures"
    pca_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- Load voxel responses ---
    roi_cfg = cfg["roi"]["use"]
    roi_indices = None if roi_cfg == "all" else roi_cfg
    resp = load_responses(
        cfg["data"]["responses_path"],
        subject=cfg["data"]["subject"],
        roi_indices=roi_indices,
    )

    X_train = resp["train"]
    X_val = resp["val"]

    # --- Fit PCA (training data only!) ---
    pca_cfg = cfg["pca"]
    pca, X_train_pca = fit_pca(
        X_train,
        n_components=pca_cfg["n_components"],
        variance_threshold=pca_cfg.get("variance_threshold"),
    )

    # --- Transform validation data ---
    X_val_pca = transform_pca(pca, X_val)
    print(f"Validation PCA shape: {X_val_pca.shape}")

    # --- Save transformed data ---
    np.save(pca_dir / "X_train_pca.npy", X_train_pca)
    np.save(pca_dir / "X_val_pca.npy", X_val_pca)
    print(f"Saved PCA-transformed data to {pca_dir}")

    # --- Save PCA model ---
    import pickle
    with open(pca_dir / "pca_model.pkl", "wb") as f:
        pickle.dump(pca, f)

    # --- Plot explained variance ---
    cumvar = np.cumsum(pca.explained_variance_ratio_)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Scree plot
    axes[0].plot(pca.explained_variance_ratio_[:100], "b-o", markersize=3)
    axes[0].set_xlabel("Component")
    axes[0].set_ylabel("Explained Variance Ratio")
    axes[0].set_title("Scree Plot (first 100 components)")

    # Cumulative variance
    axes[1].plot(cumvar, "r-")
    axes[1].axhline(y=0.90, color="gray", linestyle="--", label="90%")
    axes[1].axhline(y=0.95, color="gray", linestyle=":", label="95%")

    # Mark how many components reach 90% and 95%
    n90 = np.searchsorted(cumvar, 0.90) + 1
    n95 = np.searchsorted(cumvar, 0.95) + 1
    axes[1].axvline(x=n90, color="blue", linestyle="--", alpha=0.5, label=f"90% @ {n90}")
    axes[1].axvline(x=n95, color="green", linestyle=":", alpha=0.5, label=f"95% @ {n95}")

    axes[1].set_xlabel("Number of Components")
    axes[1].set_ylabel("Cumulative Explained Variance")
    axes[1].set_title("Cumulative Variance Explained")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(fig_dir / "pca_variance.png", dpi=150)
    plt.close()
    print(f"Saved PCA variance plot to {fig_dir / 'pca_variance.png'}")

    # --- Report ---
    print(f"\n{'='*60}")
    print(f"PCA SUMMARY")
    print(f"{'='*60}")
    print(f"Input voxels:            {X_train.shape[1]}")
    print(f"Components retained:     {pca.n_components_}")
    print(f"Variance explained:      {cumvar[pca.n_components_-1]:.4f}")
    print(f"Components for 90%:      {n90}")
    print(f"Components for 95%:      {n95}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
