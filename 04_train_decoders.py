"""
04_train_decoders.py — Train ridge regression decoders.

For each VGG19 layer, trains a RidgeCV model:
    PCA-compressed voxels → VGG19 feature activations

Saves fitted models to disk.
"""

import sys
import yaml
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.decoding import train_all_decoders, decode_features, save_decoder_artifacts


def main():
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    output_dir = Path(cfg["data"]["output_dir"])
    pca_dir = output_dir / "pca"
    vgg_dir = output_dir / "vgg19_features"
    decoder_dir = output_dir / "decoders"
    decoder_dir.mkdir(parents=True, exist_ok=True)

    # --- Load PCA-transformed voxel data ---
    X_train_pca = np.load(pca_dir / "X_train_pca.npy")
    X_val_pca = np.load(pca_dir / "X_val_pca.npy")
    print(f"Training PCA data: {X_train_pca.shape}")
    print(f"Validation PCA data: {X_val_pca.shape}")

    # --- Load VGG19 training features ---
    layer_names = cfg["vgg19"]["layers"]
    vgg_features_train = {}
    for layer_name in layer_names:
        feat = np.load(vgg_dir / f"train_{layer_name}.npy")
        vgg_features_train[layer_name] = feat
        print(f"Loaded {layer_name} training features: {feat.shape}")

    # --- Train decoders ---
    decoder_cfg = cfg["decoder"]
    decoders = train_all_decoders(
        X_train_pca=X_train_pca,
        vgg_features_train=vgg_features_train,
        alphas=decoder_cfg["alphas"],
        cv_folds=decoder_cfg["cv_folds"],
    )

    # --- Save decoders ---
    import pickle
    for layer_name, model in decoders.items():
        with open(decoder_dir / f"decoder_{layer_name}.pkl", "wb") as f:
            pickle.dump(model, f)
        print(f"Saved decoder for {layer_name}")

    # --- Decode validation features (preview) ---
    print("\n--- Decoding validation features ---")
    decoded_val = decode_features(X_val_pca, decoders)

    # --- Compare decoded vs. actual (quick R² check) ---
    print(f"\n{'='*60}")
    print("DECODER PERFORMANCE (Validation R²)")
    print(f"{'='*60}")
    for layer_name in layer_names:
        actual = np.load(vgg_dir / f"val_{layer_name}.npy")
        predicted = decoded_val[layer_name]

        # Per-sample correlation (more informative than R² for high-dim outputs)
        correlations = []
        for i in range(actual.shape[0]):
            r = np.corrcoef(actual[i], predicted[i])[0, 1]
            correlations.append(r)
        mean_r = np.mean(correlations)
        print(f"  {layer_name:10s}: mean r = {mean_r:.4f}")
    print(f"{'='*60}")

    # --- Save decoded validation features ---
    for layer_name, feat in decoded_val.items():
        np.save(decoder_dir / f"decoded_val_{layer_name}.npy", feat)
    print(f"Saved decoded validation features to {decoder_dir}")


if __name__ == "__main__":
    main()
