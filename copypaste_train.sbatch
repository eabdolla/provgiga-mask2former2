#!/bin/bash

#SBATCH --account=bienkows_1550
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=a40:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --job-name=copypaste_train
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Base output directory on project storage
BASE_OUTPUT_DIR="/project2/bienkows_1550/prov-gigapath-outputs"
mkdir -p "$BASE_OUTPUT_DIR"

# Determine next available run number for copypaste runs
NUM=1
while [[ -d "${BASE_OUTPUT_DIR}/run_${NUM}_copypaste" ]]; do
    ((NUM++))
done

# Create the run directory with copypaste suffix
RUN_DIR="${BASE_OUTPUT_DIR}/run_${NUM}_copypaste"
mkdir -p "$RUN_DIR"

# Redirect stdout and stderr to the run directory
exec > "${RUN_DIR}/train.out" 2> "${RUN_DIR}/train.err"

# Print job information
echo "Job started at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Running on node: $(hostname)"
echo "Using GPU: $CUDA_VISIBLE_DEVICES"
echo "Output directory: $RUN_DIR"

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

# Navigate to working directory
cd ~/Oct31_project/prov-gigapath

# Run training with copy-paste augmentation
echo "Starting Mask2Former training with CAA copy-paste augmentation..."
python segmentation/train_mask2former.py \
  --annotations data/annotations_final.json \
  --images-root data/extracted_patches \
  --val-slides val_slides.txt \
  --output "$RUN_DIR" \
  --epochs 10 \
  --batch-size 2 \
  --num-gpus 1 \
  --copy-paste

# Print completion
echo "Job completed at: $(date)"
