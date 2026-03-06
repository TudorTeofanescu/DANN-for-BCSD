#!/bin/bash
#SBATCH -p NvidiaAll
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH -o ~/BinAI/slurm-logs/evaluation_filtered_%j.out
#SBATCH -e ~/BinAI/slurm-logs/evaluation_filtered_%j.err
#SBATCH --job-name=eval_filt

echo "============================================================"
echo "FILTERED EVALUATION STARTED AT: $(date)"
echo "============================================================"

# Create log directory if it doesn't exist
mkdir -p ~/BinAI/slurm-logs

# Fix TMPDIR issues
export TMPDIR=/tmp
export PYTORCH_TMPDIR=/tmp

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate binai

# Navigate to evaluation directory
cd ~/BinAI/server_deployment/evaluation

# Disable Python output buffering so logs appear immediately
export PYTHONUNBUFFERED=1

# Run filtered evaluation
python3 evaluate_recall_filtered.py

echo ""
echo "============================================================"
echo "FILTERED EVALUATION COMPLETED AT: $(date)"
echo "============================================================"
