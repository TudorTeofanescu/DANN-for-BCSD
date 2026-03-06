#!/bin/bash
#SBATCH -p NvidiaAll
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH -o ~/BinAI/slurm-logs/train_baseline_%j.out
#SBATCH -e ~/BinAI/slurm-logs/train_baseline_%j.err
#SBATCH --job-name=bert_baseline_v2

# Create log directory if it doesn't exist
mkdir -p ~/BinAI/slurm-logs

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate binai

# Navigate to training directory
cd ~/BinAI/server_deployment/training

# Run training
python3 train_baseline.py

echo "Training completed at $(date)"
