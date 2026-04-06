"""
VGG19 feature extraction for the reconstruction pipeline.

Extracts intermediate feature activations from a pretrained VGG19 network
at specified convolutional layers. These features serve as the decoding
targets for the ridge regression stage.
"""

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from tqdm import tqdm
from typing import Optional


# Map readable layer names to VGG19 feature module indices
VGG19_LAYER_MAP = {
    "conv1_1": 0,   "conv1_2": 2,
    "conv2_1": 5,   "conv2_2": 7,
    "conv3_1": 10,  "conv3_2": 12,  "conv3_3": 14,  "conv3_4": 16,
    "conv4_1": 19,  "conv4_2": 21,  "conv4_3": 23,  "conv4_4": 25,
    "conv5_1": 28,  "conv5_2": 30,  "conv5_3": 32,  "conv5_4": 34,
}


class VGG19FeatureExtractor(nn.Module):
    """
    Extract intermediate features from a pretrained VGG19.

    Parameters
    ----------
    layer_names : list of str
        Names of layers to extract (e.g., ["conv1_1", "conv3_1", "conv5_1"])
    device : str
        "cuda" or "cpu"
    """

    def __init__(self, layer_names: list, device: str = "cpu"):
        super().__init__()
        self.device = device
        self.layer_names = layer_names

        # Load pretrained VGG19
        vgg19 = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        vgg19.eval()

        # Get the feature indices we need
        self.layer_indices = {
            name: VGG19_LAYER_MAP[name] for name in layer_names
        }
        max_idx = max(self.layer_indices.values())

        # Only keep layers up to the deepest one we need
        self.features = nn.Sequential(*list(vgg19.features.children())[:max_idx + 1])
        self.features.to(device)

        # Freeze all parameters
        for param in self.features.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> dict:
        """
        Forward pass extracting features at specified layers.

        Parameters
        ----------
        x : torch.Tensor, shape (batch, 3, 224, 224)
            Preprocessed input images

        Returns
        -------
        dict : {layer_name: torch.Tensor} with feature activations
        """
        activations = {}
        for idx, layer in enumerate(self.features):
            x = layer(x)
            # Check if this index matches any of our target layers
            for name, target_idx in self.layer_indices.items():
                if idx == target_idx:
                    activations[name] = x
        return activations


def get_preprocessing_transform(image_size: int = 224) -> transforms.Compose:
    """
    Get the preprocessing transform for VGG19.

    Handles conversion from grayscale vim-1 images (128x128, float luminance)
    to the format VGG19 expects (224x224, 3-channel, ImageNet-normalized).
    """
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((image_size, image_size)),
        transforms.Grayscale(num_output_channels=3),  # Replicate to 3 channels
        transforms.ToTensor(),  # Converts to [0, 1]
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet means
            std=[0.229, 0.224, 0.225],   # ImageNet stds
        ),
    ])


def normalize_luminance_to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert vim-1 float luminance image to uint8 for PIL compatibility."""
    img_min, img_max = image.min(), image.max()
    return ((image - img_min) / (img_max - img_min) * 255).astype(np.uint8)


def extract_features_batch(
    images: np.ndarray,
    extractor: VGG19FeatureExtractor,
    batch_size: int = 32,
    flatten: bool = True,
) -> dict:
    """
    Extract VGG19 features for a set of images.

    Parameters
    ----------
    images : np.ndarray, shape (n_images, 128, 128)
        Grayscale luminance images from vim-1
    extractor : VGG19FeatureExtractor
        Initialized feature extractor
    batch_size : int
        Batch size for processing
    flatten : bool
        If True, flatten spatial dims so each layer gives (n_images, n_features)

    Returns
    -------
    dict : {layer_name: np.ndarray} where each array is (n_images, n_features)
    """
    device = extractor.device
    transform = get_preprocessing_transform()
    n_images = len(images)

    # Initialize storage after we know feature shapes
    all_features = {name: [] for name in extractor.layer_names}

    for start in tqdm(range(0, n_images, batch_size), desc="Extracting VGG19 features"):
        end = min(start + batch_size, n_images)
        batch_images = images[start:end]

        # Preprocess batch
        batch_tensors = []
        for img in batch_images:
            img_uint8 = normalize_luminance_to_uint8(img)
            tensor = transform(img_uint8)
            batch_tensors.append(tensor)

        batch = torch.stack(batch_tensors).to(device)

        # Extract features
        with torch.no_grad():
            features = extractor(batch)

        for name in extractor.layer_names:
            feat = features[name].cpu().numpy()
            if flatten:
                feat = feat.reshape(feat.shape[0], -1)  # (batch, C*H*W)
            all_features[name].append(feat)

    # Concatenate all batches
    for name in extractor.layer_names:
        all_features[name] = np.concatenate(all_features[name], axis=0)
        print(f"  {name}: {all_features[name].shape}")

    return all_features


if __name__ == "__main__":
    # Quick test with random data
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    extractor = VGG19FeatureExtractor(
        layer_names=["conv1_1", "conv3_1", "conv5_1"],
        device=device,
    )

    # Simulate 5 vim-1 images
    fake_images = np.random.randn(5, 128, 128).astype(np.float32)
    features = extract_features_batch(fake_images, extractor, batch_size=2)

    for name, feat in features.items():
        print(f"{name}: {feat.shape}")
