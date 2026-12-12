#!/bin/bash
#SBATCH --job-name=copy_suppression
#SBATCH --output=logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_mem:80gb|gpu_mem:40gb|gpu_mem:48gb"
# Submit from the repository root:  mkdir -p logs && sbatch experiments/slurm/copy_suppression.sbatch
source experiments/slurm/common.sh
cd src/toy_model
srun python run_copy_suppression.py --steps 5000 --seed 1000 \
     --out ../../outputs/copy_suppression
