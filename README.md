# VIM-1 Deep Image Reconstruction

**PSYC 5720 — Computational Neuroscience — Data Exploration 4**

Reconstructing viewed natural images from fMRI voxel activity in early visual cortex,
using the Kay et al. (2008) vim-1 dataset and a Shen et al. (2019)-inspired pipeline.

**Team:** Grace Hwang, Sejal Mohapatra, Tapan Sapre, Aryan Mhasker

---

## Pipeline Overview

```
┌─────────────┐     ┌──────────────┐     ┌──────────────────┐     ┌──────────────┐
│  Load Data   │ ──▶ │  PCA on      │ ──▶ │  Ridge Regression │ ──▶ │  Gradient    │
│  (vim-1)     │     │  Voxel Data  │     │  Voxel → VGG19    │     │  Descent     │
│              │     │  (fit train) │     │  (per layer)      │     │  Reconstruct │
└─────────────┘     └──────────────┘     └──────────────────┘     └──────────────┘
                                                                         │
                                                                         ▼
                                                                  ┌──────────────┐
                                                                  │  Evaluate    │
                                                                  │  (SSIM, r)   │
                                                                  └──────────────┘
```

### Stage 1: Decoding (CPU-friendly)
1. **Data loading** — Load voxel responses and stimuli from vim-1 `.mat` files
2. **PCA** — Fit on training voxels, transform both train and val
3. **VGG19 feature extraction** — Extract activations from training images at multiple conv layers
4. **Ridge regression** — Train one decoder per VGG19 layer: PCA-voxels → VGG19 features

### Stage 2: Reconstruction (GPU required)
5. **Feature decoding** — Predict VGG19 features from held-out voxel activity
6. **Image optimization** — Gradient descent on pixel space to match decoded features
7. **Evaluation** — Pearson correlation, SSIM, shuffled baseline comparison

---

## Project Structure

```
vim1-reconstruction/
├── README.md
├── requirements.txt
├── configs/
│   └── config.yaml          # All hyperparameters in one place
├── scripts/
│   ├── 01_load_data.py       # Load and inspect vim-1 data
│   ├── 02_pca_fit.py         # Fit PCA on training voxels
│   ├── 03_extract_vgg19.py   # Extract VGG19 features from training images
│   ├── 04_train_decoders.py  # Train ridge regression decoders
│   ├── 05_reconstruct.py     # Gradient descent image reconstruction
│   ├── 06_evaluate.py        # Compute metrics and generate figures
│   └── run_pipeline.py       # Run all stages sequentially
├── utils/
│   ├── __init__.py
│   ├── data_loading.py       # vim-1 data loading utilities
│   ├── vgg19_features.py     # VGG19 feature extraction
│   ├── decoding.py           # PCA + ridge regression
│   └── reconstruction.py     # Gradient descent optimization
├── notebooks/
│   └── exploration.ipynb     # Interactive exploration and visualization
├── rivanna/
│   ├── setup_env.sh          # Conda environment setup for Rivanna
│   └── submit_recon.slurm    # SLURM job script for GPU reconstruction
└── outputs/                  # Created at runtime
    ├── pca/
    ├── decoders/
    ├── reconstructions/
    └── figures/
```

---

## Setup

### Local Development
```bash
# Clone the repo
git clone <your-repo-url>
cd vim1-reconstruction

# Create conda environment
conda create -n vim1 python=3.10
conda activate vim1
pip install -r requirements.txt

# Place vim-1 data files in a directory and update configs/config.yaml
```

### Rivanna (UVA HPC)
```bash
# On Rivanna, run the setup script
bash rivanna/setup_env.sh

# Submit GPU reconstruction job
sbatch rivanna/submit_recon.slurm
```

---

## Data

Download the vim-1 dataset from [CRCNS](https://crcns.org/data-sets/vc/vim-1/about-vim-1).

Required files:
- `Stimuli.mat` — Training (1750) and validation (120) images at 128×128
- `EstimatedResponses.mat` — Voxel responses (~25,000 voxels per subject)

---

## References

- Kay, K. N. et al. (2008). Identifying natural images from human brain activity. *Nature*, 452, 352–355.
- Shen, G. et al. (2019). Deep image reconstruction from human brain activity. *PLOS Computational Biology*.
- Naselaris, T. et al. (2009). Bayesian reconstruction of natural images from human brain activity. *Neuron*, 63(6), 902–915.
