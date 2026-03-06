#!/bin/bash
#SBATCH -p NvidiaAll
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH -o ~/BinAI/slurm-logs/evaluate_recall_%j.out
#SBATCH -e ~/BinAI/slurm-logs/evaluate_recall_%j.err
#SBATCH --job-name=eval_recall

# Create log directory if it doesn't exist
mkdir -p ~/BinAI/slurm-logs

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate binai

# Navigate to evaluation directory
cd ~/BinAI/server_deployment/evaluation

# Run evaluation
python3 evaluate_recall.py

echo "Evaluation completed at $(date)"
