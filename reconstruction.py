"""
Image reconstruction via gradient descent optimization.

Stage 2 of the pipeline:
  Given decoded VGG19 features (from ridge regression), optimize an image
  in pixel space so that its VGG19 activations match the decoded targets.

This is the core of the Shen et al. (2019) approach.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from tqdm import tqdm
from typing import Optional

from .vgg19_features import VGG19FeatureExtractor


def total_variation_loss(x: torch.Tensor) -> torch.Tensor:
    """
    Total variation regularization to encourage spatial smoothness.

    Parameters
    ----------
    x : torch.Tensor, shape (1, 3, H, W)

    Returns
    -------
    tv_loss : scalar tensor
    """
    diff_h = torch.sum(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
    diff_w = torch.sum(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
    return diff_h + diff_w


def reconstruct_image(
    decoded_features: dict,
    extractor: VGG19FeatureExtractor,
    layer_weights: dict,
    n_iterations: int = 500,
    learning_rate: float = 0.02,
    optimizer_name: str = "adam",
    tv_weight: float = 0.001,
    l2_weight: float = 0.0,
    init: str = "gray",
    image_size: int = 224,
    device: str = "cpu",
    verbose: bool = True,
) -> tuple:
    """
    Reconstruct an image by optimizing pixels to match decoded VGG19 features.

    Parameters
    ----------
    decoded_features : dict
        {layer_name: np.ndarray of shape (n_features,)} — decoded target features
    extractor : VGG19FeatureExtractor
        VGG19 feature extractor (same layers used in decoding)
    layer_weights : dict
        {layer_name: float} — loss weight per layer
    n_iterations : int
        Number of gradient descent steps
    learning_rate : float
    optimizer_name : str
        "adam", "sgd", or "lbfgs"
    tv_weight : float
        Total variation regularization weight
    l2_weight : float
        L2 pixel norm weight
    init : str
        How to initialize the image: "gray", "random", or "mean_image"
    image_size : int
        Target image size (224 for VGG19)
    device : str
    verbose : bool

    Returns
    -------
    reconstructed : np.ndarray, shape (image_size, image_size) — grayscale
    loss_history : list of float
    """
    # --- Initialize the image to optimize ---
    if init == "gray":
        # Start from ImageNet-normalized gray (roughly 0.5 in each channel after norm)
        img = torch.full((1, 3, image_size, image_size), 0.0, device=device)
    elif init == "random":
        img = torch.randn(1, 3, image_size, image_size, device=device) * 0.01
    else:
        img = torch.zeros(1, 3, image_size, image_size, device=device)

    img.requires_grad = True

    # --- Convert decoded features to tensors ---
    target_features = {}
    for layer_name, feat in decoded_features.items():
        # Need to un-flatten features back to spatial dims
        # We'll match flattened representations in the loss
        target_features[layer_name] = torch.tensor(
            feat, dtype=torch.float32, device=device
        )

    # --- Set up optimizer ---
    if optimizer_name == "adam":
        optimizer = optim.Adam([img], lr=learning_rate)
    elif optimizer_name == "sgd":
        optimizer = optim.SGD([img], lr=learning_rate, momentum=0.9)
    elif optimizer_name == "lbfgs":
        optimizer = optim.LBFGS([img], lr=learning_rate, max_iter=20)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    # --- Optimization loop ---
    loss_history = []
    iterator = tqdm(range(n_iterations), desc="Reconstructing") if verbose else range(n_iterations)

    for i in iterator:
        def closure():
            optimizer.zero_grad()

            # Forward pass through VGG19
            current_features = extractor(img)

            # Feature matching loss (MSE between current and decoded features)
            total_loss = torch.tensor(0.0, device=device)
            for layer_name in decoded_features:
                current_flat = current_features[layer_name].flatten()
                target_flat = target_features[layer_name]

                # Normalize by number of features for scale invariance
                layer_loss = nn.functional.mse_loss(current_flat, target_flat)
                weight = layer_weights.get(layer_name, 1.0)
                total_loss = total_loss + weight * layer_loss

            # Regularization
            if tv_weight > 0:
                total_loss = total_loss + tv_weight * total_variation_loss(img)
            if l2_weight > 0:
                total_loss = total_loss + l2_weight * torch.sum(img ** 2)

            total_loss.backward()
            return total_loss

        if optimizer_name == "lbfgs":
            loss = optimizer.step(closure)
        else:
            loss = closure()
            optimizer.step()

        loss_val = loss.item()
        loss_history.append(loss_val)

        if verbose and (i % 50 == 0 or i == n_iterations - 1):
            tqdm.write(f"  Iter {i:4d} | Loss: {loss_val:.6f}")

    # --- Convert to grayscale output ---
    with torch.no_grad():
        result = img.detach().cpu().squeeze(0)  # (3, H, W)
        # Undo ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        result = result * std + mean
        result = result.clamp(0, 1)
        # Convert to grayscale (average across channels)
        result_gray = result.mean(dim=0).numpy()  # (H, W)

    return result_gray, loss_history


def reconstruct_all_validation(
    decoded_features_all: dict,
    extractor: VGG19FeatureExtractor,
    config: dict,
    device: str = "cpu",
) -> tuple:
    """
    Reconstruct all 120 validation images.

    Parameters
    ----------
    decoded_features_all : dict
        {layer_name: np.ndarray of shape (120, n_features)}
    extractor : VGG19FeatureExtractor
    config : dict
        Reconstruction config section
    device : str

    Returns
    -------
    reconstructions : np.ndarray, shape (120, image_size, image_size)
    all_loss_histories : list of lists
    """
    n_val = list(decoded_features_all.values())[0].shape[0]
    image_size = config.get("image_size", 224)

    reconstructions = np.zeros((n_val, image_size, image_size))
    all_loss_histories = []

    for i in range(n_val):
        print(f"\n=== Reconstructing validation image {i+1}/{n_val} ===")

        # Get decoded features for this single image
        single_decoded = {
            layer_name: feat[i] for layer_name, feat in decoded_features_all.items()
        }

        recon, loss_hist = reconstruct_image(
            decoded_features=single_decoded,
            extractor=extractor,
            layer_weights=config.get("layer_weights", {}),
            n_iterations=config.get("n_iterations", 500),
            learning_rate=config.get("learning_rate", 0.02),
            optimizer_name=config.get("optimizer", "adam"),
            tv_weight=config.get("tv_weight", 0.001),
            l2_weight=config.get("l2_weight", 0.0),
            init=config.get("init", "gray"),
            image_size=image_size,
            device=device,
        )

        reconstructions[i] = recon
        all_loss_histories.append(loss_hist)

    return reconstructions, all_loss_histories
