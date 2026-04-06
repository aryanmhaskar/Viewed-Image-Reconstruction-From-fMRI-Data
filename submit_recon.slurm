#!/bin/bash
# ============================================================================
# submit_recon.slurm — SLURM job for GPU reconstruction on Rivanna
# ============================================================================
# Runs Stage 5 (gradient descent reconstruction) on a GPU node.
# Stages 1-4 can run on CPU and should be completed first.
#
# Usage:
#   # First run stages 1-4 locally or on a CPU node:
#   python scripts/run_pipeline.py --stage 1-4
#
#   # Then submit the GPU job:
#   sbatch rivanna/submit_recon.slurm
# ============================================================================

#SBATCH --job-name=vim1-recon
#SBATCH --output=outputs/slurm/recon_%j.out
#SBATCH --error=outputs/slurm/recon_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --account=psyc5720          # Update with your allocation

# --- Setup ---
module load anaconda
conda activate vim1

# Create slurm output directory
mkdir -p outputs/slurm

echo "Job started at $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"

# --- Run reconstruction (Stage 5) ---
python scripts/05_reconstruct.py

# --- Run evaluation (Stage 6) ---
python scripts/06_evaluate.py

echo "Job finished at $(date)"
