"""
06_evaluate.py — Evaluate reconstruction quality.

Computes pixel-level Pearson correlation and SSIM between reconstructed
and original images, compared against a shuffled baseline.
"""

import sys
import yaml
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.metrics import structural_similarity as ssim
from skimage.transform import resize
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.data_loading import load_stimuli


def compute_metrics(original: np.ndarray, reconstructed: np.ndarray) -> dict:
    """
    Compute reconstruction quality metrics for a single image pair.

    Parameters
    ----------
    original : np.ndarray, shape (H1, W1)
    reconstructed : np.ndarray, shape (H2, W2)

    Returns
    -------
    dict with 'pearson_r', 'pearson_p', 'ssim'
    """
    # Resize original to match reconstruction size
    if original.shape != reconstructed.shape:
        original_resized = resize(
            original, reconstructed.shape, anti_aliasing=True
        )
    else:
        original_resized = original

    # Normalize both to [0, 1]
    def norm01(x):
        mn, mx = x.min(), x.max()
        if mx - mn < 1e-10:
            return np.zeros_like(x)
        return (x - mn) / (mx - mn)

    orig_norm = norm01(original_resized)
    recon_norm = norm01(reconstructed)

    # Pearson correlation
    r, p = stats.pearsonr(orig_norm.flatten(), recon_norm.flatten())

    # SSIM
    ssim_val = ssim(orig_norm, recon_norm, data_range=1.0)

    return {"pearson_r": r, "pearson_p": p, "ssim": ssim_val}


def shuffled_baseline(
    originals: np.ndarray,
    reconstructions: np.ndarray,
    n_shuffles: int = 1000,
) -> dict:
    """
    Compute shuffled baseline: metrics when reconstructions are paired
    with wrong originals.
    """
    n_val = len(originals)
    baseline_rs = []
    baseline_ssims = []

    for _ in range(n_shuffles):
        # Random permutation that doesn't match any original index
        perm = np.random.permutation(n_val)
        # Pick a random pair from the shuffled assignment
        idx_orig = np.random.randint(n_val)
        idx_recon = perm[idx_orig]
        if idx_recon == idx_orig:
            idx_recon = (idx_recon + 1) % n_val

        metrics = compute_metrics(originals[idx_orig], reconstructions[idx_recon])
        baseline_rs.append(metrics["pearson_r"])
        baseline_ssims.append(metrics["ssim"])

    return {
        "pearson_r_mean": np.mean(baseline_rs),
        "pearson_r_std": np.std(baseline_rs),
        "pearson_r_dist": baseline_rs,
        "ssim_mean": np.mean(baseline_ssims),
        "ssim_std": np.std(baseline_ssims),
        "ssim_dist": baseline_ssims,
    }


def main():
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    output_dir = Path(cfg["data"]["output_dir"])
    recon_dir = output_dir / "reconstructions"
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    stim = load_stimuli(cfg["data"]["stimuli_path"])
    originals = stim["val"]  # (120, 128, 128)

    reconstructions = np.load(recon_dir / "reconstructions.npy")
    print(f"Originals shape: {originals.shape}")
    print(f"Reconstructions shape: {reconstructions.shape}")

    # --- Compute metrics for each image ---
    n_val = len(originals)
    all_metrics = []
    for i in range(n_val):
        m = compute_metrics(originals[i], reconstructions[i])
        all_metrics.append(m)

    rs = [m["pearson_r"] for m in all_metrics]
    ssims = [m["ssim"] for m in all_metrics]

    print(f"\n{'='*60}")
    print("RECONSTRUCTION QUALITY")
    print(f"{'='*60}")
    print(f"Pearson r:  mean = {np.mean(rs):.4f}, std = {np.std(rs):.4f}")
    print(f"SSIM:       mean = {np.mean(ssims):.4f}, std = {np.std(ssims):.4f}")

    # --- Shuffled baseline ---
    eval_cfg = cfg["evaluation"]
    print(f"\nComputing shuffled baseline ({eval_cfg['n_shuffles']} permutations)...")
    baseline = shuffled_baseline(originals, reconstructions, eval_cfg["n_shuffles"])

    print(f"Baseline r:    mean = {baseline['pearson_r_mean']:.4f}, "
          f"std = {baseline['pearson_r_std']:.4f}")
    print(f"Baseline SSIM: mean = {baseline['ssim_mean']:.4f}, "
          f"std = {baseline['ssim_std']:.4f}")

    # --- Statistical test ---
    # One-sample t-test: are actual correlations significantly above baseline mean?
    t_stat_r, p_val_r = stats.ttest_1samp(rs, baseline["pearson_r_mean"])
    t_stat_s, p_val_s = stats.ttest_1samp(ssims, baseline["ssim_mean"])

    print(f"\nt-test (r vs baseline):    t = {t_stat_r:.3f}, p = {p_val_r:.2e}")
    print(f"t-test (SSIM vs baseline): t = {t_stat_s:.3f}, p = {p_val_s:.2e}")

    sig = p_val_r < eval_cfg["significance_level"]
    print(f"\nReconstruction {'SIGNIFICANTLY' if sig else 'does NOT significantly'} "
          f"exceed baseline (α = {eval_cfg['significance_level']})")
    print(f"{'='*60}")

    # --- Figure: Side-by-side comparisons ---
    n_show = 10
    fig, axes = plt.subplots(2, n_show, figsize=(20, 5))
    fig.suptitle("Original (top) vs Reconstructed (bottom)", fontsize=14)
    for i in range(n_show):
        # Resize original for visual comparison
        orig_resized = resize(originals[i], reconstructions[i].shape, anti_aliasing=True)
        axes[0, i].imshow(orig_resized, cmap="gray")
        axes[0, i].set_title(f"r={rs[i]:.3f}", fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].imshow(reconstructions[i], cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_title(f"SSIM={ssims[i]:.3f}", fontsize=9)
        axes[1, i].axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "reconstruction_comparison.png", dpi=150)
    plt.close()

    # --- Figure: Metric distributions ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].hist(rs, bins=20, alpha=0.7, label="Actual", color="steelblue")
    axes[0].axvline(baseline["pearson_r_mean"], color="red", linestyle="--",
                    label=f"Baseline mean ({baseline['pearson_r_mean']:.3f})")
    axes[0].set_xlabel("Pearson r")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Pixel-level Pearson Correlation")
    axes[0].legend()

    axes[1].hist(ssims, bins=20, alpha=0.7, label="Actual", color="darkorange")
    axes[1].axvline(baseline["ssim_mean"], color="red", linestyle="--",
                    label=f"Baseline mean ({baseline['ssim_mean']:.3f})")
    axes[1].set_xlabel("SSIM")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Structural Similarity (SSIM)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(fig_dir / "metric_distributions.png", dpi=150)
    plt.close()

    print(f"\nFigures saved to {fig_dir}")

    # --- Save results ---
    results = {
        "pearson_r": rs,
        "ssim": ssims,
        "baseline_r_mean": baseline["pearson_r_mean"],
        "baseline_ssim_mean": baseline["ssim_mean"],
        "p_value_r": p_val_r,
        "p_value_ssim": p_val_s,
    }
    np.save(output_dir / "evaluation_results.npy", results, allow_pickle=True)


if __name__ == "__main__":
    main()
