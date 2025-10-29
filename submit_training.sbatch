#!/bin/bash

#SBATCH --account=bienkows_1550
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=a40:1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --job-name=plaque_mask2former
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
export HF_TOKEN=YOUR_HUGGING_FACE_TOKEN_HERE
export PYTHONPATH="${PYTHONPATH}:${HOME}/Oct31_project/Mask2Former"

# Print environment info
echo "Python version: $(python --version)"
echo "PyTorch CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"

# Create output directory if it doesn't exist
mkdir -p outputs

# Navigate to working directory
cd $SLURM_SUBMIT_DIR

# Run training
echo "Starting Mask2Former training..."
python segmentation/train_mask2former.py \
  --annotations data/annotations_final.json \
  --images-root data/extracted_patches \
  --val-slides val_slides.txt \
  --output outputs/plaque_segmentation_run1 \
  --epochs 10 \
  --batch-size 2 \
  --num-gpus 1 \
  --resume

# Print completion
echo "Job completed at: $(date)"