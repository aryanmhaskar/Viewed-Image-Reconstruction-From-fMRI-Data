"""
Decoding utilities: PCA dimensionality reduction and ridge regression.

Stage 1 of the pipeline:
  1. PCA on voxel data (fit on training set ONLY)
  2. Ridge regression from PCA-compressed voxels to VGG19 features (per layer)
"""

import numpy as np
import pickle
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from typing import Optional


def fit_pca(
    X_train: np.ndarray,
    n_components: Optional[int] = None,
    variance_threshold: Optional[float] = None,
) -> tuple:
    """
    Fit PCA on training voxel data.

    IMPORTANT: Only fit on training data to avoid data leakage.

    Parameters
    ----------
    X_train : np.ndarray, shape (n_samples, n_voxels)
        Training voxel responses
    n_components : int, optional
        Fixed number of components to keep
    variance_threshold : float, optional
        Keep enough components to explain this fraction of variance (e.g. 0.95).
        If set, overrides n_components.

    Returns
    -------
    pca : fitted PCA object
    X_train_pca : np.ndarray, shape (n_samples, n_components)
    """
    if variance_threshold is not None:
        pca = PCA(n_components=variance_threshold)
        print(f"Fitting PCA with variance threshold = {variance_threshold}")
    elif n_components is not None:
        pca = PCA(n_components=n_components)
        print(f"Fitting PCA with n_components = {n_components}")
    else:
        pca = PCA()
        print("Fitting PCA with all components (for inspection)")

    pca.fit(X_train)

    # Report variance explained
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_kept = pca.n_components_
    print(f"  Kept {n_kept} components")
    print(f"  Variance explained: {cumvar[-1]:.4f}")
    print(f"  Variance at 50 components: {cumvar[min(49, len(cumvar)-1)]:.4f}")
    print(f"  Variance at 100 components: {cumvar[min(99, len(cumvar)-1)]:.4f}")

    X_train_pca = pca.transform(X_train)
    print(f"  Transformed training data shape: {X_train_pca.shape}")

    return pca, X_train_pca


def transform_pca(pca, X: np.ndarray) -> np.ndarray:
    """Apply fitted PCA transform (e.g., to validation data)."""
    return pca.transform(X)


def train_ridge_decoder(
    X_train_pca: np.ndarray,
    Y_train: np.ndarray,
    alphas: list,
    cv_folds: int = 5,
) -> RidgeCV:
    """
    Train a ridge regression decoder from PCA-voxels to VGG19 features.

    Parameters
    ----------
    X_train_pca : np.ndarray, shape (n_samples, n_pca_components)
        PCA-transformed training voxel data
    Y_train : np.ndarray, shape (n_samples, n_features)
        VGG19 feature activations for training images
    alphas : list of float
        Regularization strengths to search over
    cv_folds : int
        Number of cross-validation folds

    Returns
    -------
    model : fitted RidgeCV model
    """
    print(f"  Training RidgeCV: {X_train_pca.shape} → {Y_train.shape}")
    print(f"  Alpha search: {alphas}")

    model = RidgeCV(
        alphas=alphas,
        cv=cv_folds,
        scoring="r2",
    )
    model.fit(X_train_pca, Y_train)

    # Report fit quality
    train_score = model.score(X_train_pca, Y_train)
    print(f"  Best alpha: {model.alpha_}")
    print(f"  Training R²: {train_score:.4f}")

    return model


def train_all_decoders(
    X_train_pca: np.ndarray,
    vgg_features_train: dict,
    alphas: list,
    cv_folds: int = 5,
) -> dict:
    """
    Train one ridge decoder per VGG19 layer.

    Parameters
    ----------
    X_train_pca : np.ndarray, shape (n_samples, n_pca_components)
    vgg_features_train : dict
        {layer_name: np.ndarray of shape (n_samples, n_features)}
    alphas : list of float
    cv_folds : int

    Returns
    -------
    decoders : dict {layer_name: fitted RidgeCV model}
    """
    decoders = {}
    for layer_name, Y_train in vgg_features_train.items():
        print(f"\nTraining decoder for {layer_name}:")
        decoders[layer_name] = train_ridge_decoder(
            X_train_pca, Y_train, alphas, cv_folds
        )
    return decoders


def decode_features(
    X_val_pca: np.ndarray,
    decoders: dict,
) -> dict:
    """
    Predict VGG19 features from validation voxel activity.

    Parameters
    ----------
    X_val_pca : np.ndarray, shape (n_val, n_pca_components)
    decoders : dict {layer_name: fitted ridge model}

    Returns
    -------
    decoded : dict {layer_name: np.ndarray of shape (n_val, n_features)}
    """
    decoded = {}
    for layer_name, model in decoders.items():
        decoded[layer_name] = model.predict(X_val_pca)
        print(f"  Decoded {layer_name}: {decoded[layer_name].shape}")
    return decoded


def save_decoder_artifacts(
    output_dir: str,
    pca,
    decoders: dict,
):
    """Save PCA and decoder models to disk."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pca_path = out / "pca_model.pkl"
    with open(pca_path, "wb") as f:
        pickle.dump(pca, f)
    print(f"Saved PCA model to {pca_path}")

    for layer_name, model in decoders.items():
        decoder_path = out / f"decoder_{layer_name}.pkl"
        with open(decoder_path, "wb") as f:
            pickle.dump(model, f)
        print(f"Saved decoder for {layer_name} to {decoder_path}")


def load_decoder_artifacts(output_dir: str) -> tuple:
    """Load PCA and decoder models from disk."""
    out = Path(output_dir)

    pca_path = out / "pca_model.pkl"
    with open(pca_path, "rb") as f:
        pca = pickle.load(f)
    print(f"Loaded PCA model ({pca.n_components_} components)")

    decoders = {}
    for decoder_file in sorted(out.glob("decoder_*.pkl")):
        layer_name = decoder_file.stem.replace("decoder_", "")
        with open(decoder_file, "rb") as f:
            decoders[layer_name] = pickle.load(f)
        print(f"Loaded decoder for {layer_name}")

    return pca, decoders
