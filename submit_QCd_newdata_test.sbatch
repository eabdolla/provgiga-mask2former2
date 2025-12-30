#!/bin/bash

#SBATCH --account=bienkows_1550
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=a40:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --job-name=QCd_newdata_test
#SBATCH --output=outputs/train_%j.out
#SBATCH --error=outputs/train_%j.err

# Print job information
echo "Job started at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Running on node: $(hostname)"
echo "Using GPU: $CUDA_VISIBLE_DEVICES"

# Load modules
module purge
module load legacy/CentOS7
module load gcc/11.3.0
module load cuda/11.8.0
module load conda

# Activate conda environment
source ~/.bashrc
conda deactivate
conda activate gigapath

# Set environment variables
# HF_TOKEN should be set in ~/.bashrc or via: export HF_TOKEN=your_token_here
export PYTHONPATH="${PYTHONPATH}:${HOME}/Oct31_project/Mask2Former"

# Print environment info
echo "Python version: $(python --version)"
echo "PyTorch CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"

# Create output directory if it doesn't exist
mkdir -p outputs

# Navigate to working directory
cd $SLURM_SUBMIT_DIR

# Run training
echo "Starting Mask2Former training with 3-class QCd data and RepeatFactorSampler..."
python segmentation/train_mask2former.py \
  --annotations data/QCd_data.json \
  --images-root data/extracted_patches \
  --val-slides val_slides.txt \
  --output outputs/QCd_newdata_test \
  --epochs 10 \
  --batch-size 2 \
  --num-gpus 1

# Print completion
echo "Job completed at: $(date)"
