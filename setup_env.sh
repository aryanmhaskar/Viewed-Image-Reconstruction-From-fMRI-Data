#!/bin/bash
# ============================================================================
# setup_env.sh — Set up conda environment on UVA Rivanna
# ============================================================================
# Run this once on Rivanna to create the project environment.
#
# Usage:
#   bash rivanna/setup_env.sh
# ============================================================================

set -e

echo "=== Setting up vim1 environment on Rivanna ==="

# Load Anaconda module (Rivanna-specific)
module load anaconda

# Create conda environment
conda create -n vim1 python=3.10 -y
conda activate vim1

# Install PyTorch with CUDA support (Rivanna has A100s)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
pip install -r requirements.txt

echo ""
echo "=== Environment setup complete ==="
echo "Activate with: conda activate vim1"
echo ""
echo "To verify GPU access:"
echo "  python -c \"import torch; print(torch.cuda.is_available())\""
