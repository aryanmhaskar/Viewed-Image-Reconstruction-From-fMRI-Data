"""
05_reconstruct.py — Reconstruct images via gradient descent.

For each validation image, optimizes pixels to match decoded VGG19 features.
This is the GPU-intensive stage — run on Rivanna with a GPU allocation.
"""

import sys
import yaml
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.vgg19_features import VGG19FeatureExtractor
from utils.reconstruction import reconstruct_all_validation


def main():
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    output_dir = Path(cfg["data"]["output_dir"])
    decoder_dir = output_dir / "decoders"
    recon_dir = output_dir / "reconstructions"
    recon_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # --- Load decoded validation features ---
    layer_names = cfg["vgg19"]["layers"]
    decoded_features = {}
    for layer_name in layer_names:
        feat = np.load(decoder_dir / f"decoded_val_{layer_name}.npy")
        decoded_features[layer_name] = feat
        print(f"Loaded decoded {layer_name}: {feat.shape}")

    # --- Initialize VGG19 extractor ---
    extractor = VGG19FeatureExtractor(layer_names=layer_names, device=device)

    # --- Reconstruct all validation images ---
    recon_cfg = cfg["reconstruction"]
    recon_cfg["image_size"] = cfg["vgg19"]["image_size"]

    reconstructions, loss_histories = reconstruct_all_validation(
        decoded_features_all=decoded_features,
        extractor=extractor,
        config=recon_cfg,
        device=device,
    )

    # --- Save reconstructions ---
    np.save(recon_dir / "reconstructions.npy", reconstructions)
    np.save(recon_dir / "loss_histories.npy", np.array(loss_histories, dtype=object),
            allow_pickle=True)
    print(f"\nSaved {reconstructions.shape[0]} reconstructions to {recon_dir}")
    print(f"Reconstruction shape: {reconstructions.shape}")

    # --- Save individual reconstruction images for quick inspection ---
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle("First 10 Reconstructions", fontsize=14)
    for i, ax in enumerate(axes.flat):
        ax.imshow(reconstructions[i], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Val {i}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(recon_dir / "sample_reconstructions.png", dpi=150)
    plt.close()
    print(f"Saved sample reconstructions preview")


if __name__ == "__main__":
    main()
