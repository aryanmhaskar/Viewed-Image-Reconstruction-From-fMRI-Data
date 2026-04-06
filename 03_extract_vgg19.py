"""
03_extract_vgg19.py — Extract VGG19 features from training images.

Runs training images through a pretrained VGG19 and saves flattened
feature activations at each target layer. These become the regression
targets for the ridge decoders.
"""

import sys
import yaml
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.data_loading import load_stimuli
from utils.vgg19_features import VGG19FeatureExtractor, extract_features_batch


def main():
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    output_dir = Path(cfg["data"]["output_dir"]) / "vgg19_features"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # --- Load stimuli ---
    stim = load_stimuli(cfg["data"]["stimuli_path"])

    # --- Initialize VGG19 extractor ---
    layer_names = cfg["vgg19"]["layers"]
    print(f"Extracting features from layers: {layer_names}")
    extractor = VGG19FeatureExtractor(layer_names=layer_names, device=device)

    # --- Extract training features ---
    print("\n--- Training images ---")
    train_features = extract_features_batch(
        stim["train"], extractor, batch_size=32, flatten=True
    )

    # --- Extract validation features (ground truth for evaluation) ---
    print("\n--- Validation images ---")
    val_features = extract_features_batch(
        stim["val"], extractor, batch_size=32, flatten=True
    )

    # --- Save features ---
    for layer_name in layer_names:
        np.save(output_dir / f"train_{layer_name}.npy", train_features[layer_name])
        np.save(output_dir / f"val_{layer_name}.npy", val_features[layer_name])
        print(f"Saved {layer_name}: train {train_features[layer_name].shape}, "
              f"val {val_features[layer_name].shape}")

    # --- Summary ---
    print(f"\n{'='*60}")
    print("VGG19 FEATURE EXTRACTION SUMMARY")
    print(f"{'='*60}")
    for layer_name in layer_names:
        n_features = train_features[layer_name].shape[1]
        print(f"  {layer_name:10s}: {n_features:>8,} features")
    total = sum(f.shape[1] for f in train_features.values())
    print(f"  {'TOTAL':10s}: {total:>8,} features")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
