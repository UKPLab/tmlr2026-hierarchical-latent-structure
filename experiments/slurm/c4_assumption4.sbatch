#!/bin/bash
#SBATCH --job-name=c4_assumption4
#SBATCH --output=logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00

# Submit from the repository root:  mkdir -p logs && sbatch experiments/slurm/c4_assumption4.sbatch
source experiments/slurm/common.sh
mkdir -p data outputs/c4_assumption4
# data/c4-0000.json.gz: first shard of C4 (en) as distributed with Dolma; see README.
[ -f data/corpus_a4.txt ] || srun python src/c4_assumption4/make_corpus.py \
     --input data/c4-0000.json.gz --output data/corpus_a4.txt \
     --num_docs 20000 --min_words 200 --max_words 1000
srun python src/c4_assumption4/a4_real_text.py --text data/corpus_a4.txt \
     --K0 10 --K1 10 --S 8 --bootstrap 200 --grid \
     --out outputs/c4_assumption4/a4_real_results.json
srun python src/c4_assumption4/plot_a4.py --results outputs/c4_assumption4/a4_real_results.json \
     --out outputs/c4_assumption4/a4_result.svg
