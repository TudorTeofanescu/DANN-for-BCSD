#!/bin/bash
#SBATCH -p NvidiaAll
#SBATCH --time=72:00:00
#SBATCH --cpus-per-task=4
#SBATCH -o ~/BinAI/slurm-logs/train_adversarial_%j.out
#SBATCH -e ~/BinAI/slurm-logs/train_adversarial_%j.err
#SBATCH --job-name=bert_adv

# Create log directory if it doesn't exist
mkdir -p ~/BinAI/slurm-logs

# Fix TMPDIR issues
export TMPDIR=/tmp
export PYTORCH_TMPDIR=/tmp

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate binai

# Navigate to training directory
cd ~/BinAI/server_deployment/training

# Run adversarial training
if python3 train_adversarial.py; then
    echo "Adversarial training completed successfully at $(date)"
else
    echo "Adversarial training FAILED with exit code $? at $(date)"
    exit 1
fi
