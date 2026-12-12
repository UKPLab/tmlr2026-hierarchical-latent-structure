#!/bin/bash
#SBATCH --job-name=branch_recoverability
#SBATCH --output=logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_mem:80gb|gpu_mem:40gb|gpu_mem:48gb"
# Submit from the repository root:  mkdir -p logs && sbatch experiments/slurm/branch_recoverability.sbatch
source experiments/slurm/common.sh
cd src/toy_model
srun python run_branch_recoverability.py --steps 5000 --seed 0 \
     --out ../../outputs/branch_recoverability
