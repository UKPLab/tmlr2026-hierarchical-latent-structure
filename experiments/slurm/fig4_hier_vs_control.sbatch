#!/bin/bash
#SBATCH --job-name=fig4_hier_vs_control
#SBATCH --output=logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --time=2-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_mem:80gb|gpu_mem:40gb|gpu_mem:48gb"
# Submit from the repository root:  mkdir -p logs && sbatch experiments/slurm/fig4_hier_vs_control.sbatch
# The control model is evaluated on held-out control data (default). Add
# --control_test hierarchical to reproduce the original run, which evaluated it
# on the hierarchical test set.
source experiments/slurm/common.sh
cd src/toy_model
srun python significance_test.py --contrast control --n_seeds 5 --base_seed 115 \
     --out_dir ../../outputs/fig4_hier_vs_control
