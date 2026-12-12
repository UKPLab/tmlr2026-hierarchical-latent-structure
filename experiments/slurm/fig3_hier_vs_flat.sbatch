#!/bin/bash
#SBATCH --job-name=fig3_hier_vs_flat
#SBATCH --output=logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --time=3-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_mem:80gb|gpu_mem:40gb|gpu_mem:48gb"
# Submit from the repository root:  mkdir -p logs && sbatch experiments/slurm/fig3_hier_vs_flat.sbatch
source experiments/slurm/common.sh
cd src/toy_model
srun python significance_test.py --contrast flat --n_seeds 10 --base_seed 115 \
     --out_dir ../../outputs/fig3_hier_vs_flat
