## Hierarchical Latent Structures in Data Generation Process Unify Mechanistic Phenomena across Scale
[![TMLR](https://img.shields.io/badge/TMLR-under%20review-lightgrey)](https://openreview.net/group?id=TMLR)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python Versions](https://img.shields.io/badge/Python-3.12-blue.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)

This repository contains the code and experimental pipelines for the paper **"Hierarchical Latent Structures in Data
Generation Process Unify Mechanistic Phenomena across Scale"** (under review at TMLR).

> **Abstract:** Contemporary studies in mechanistic interpretability have uncovered many puzzling phenomena in the
> neural information processing of Transformer-based language models, such as induction heads, function vectors, and
> the Hydra effect. Some of these individual phenomena have been independently tied to different data distributional
> properties, while some have been loosely associated with model architecture and how Transformers process
> information. However, a unified understanding of the relationship between data, model architecture, and
> optimization remains lacking, failing to answer the fundamental question: why do these three phenomena (induction
> heads, function vectors, the Hydra effect) appear universally across different model families and scales, despite
> their seeming disconnect? In this work, we answer this question by unifying these three phenomena as consequences
> of hierarchical latent structures in the data generation process. We validate our theoretical results in the toy
> model regime, alongside concrete evidence of hierarchical structures in natural language data used in pretraining
> large-scale language models.

Contact person: Subhabrata Dutta

[UKP Lab](https://www.ukp.tu-darmstadt.de/) | [TU Darmstadt](https://www.tu-darmstadt.de/)

Don't hesitate to send us an e-mail or report an issue, if something is broken (and it shouldn't be) or if you have
further questions.

### Project Overview

- **Toy model of hierarchy (Section 4, Figures 1, 3 and 4).** Small Transformers (6 layers, 8 heads, d = 64, RoPE)
  are trained on a hierarchical data generation process (DGP), on a flat DGP with the same surface statistics, and
  on a non-hierarchical control matched on mutual information. Induction heads, function vectors and the head-wise
  Hydra effect are measured over training and compared with paired significance tests across seeds. Two further
  probes test the theory: branch recoverability and copy suppression.
- **Assumption 4 on natural language (Figure 2).** A test of redundancy and conditional independence of
  segment-level latents on 20,000 C4 documents, using TF-IDF/k-means proxies and a segment-shuffle null.

### What This Repo Provides

**Code**

| Directory | Contents |
| --- | --- |
| [src/toy_model/](src/toy_model/) | DGPs, Transformer, training loop, mechanistic metrics, significance tests and probe drivers. |
| [src/c4_assumption4/](src/c4_assumption4/) | Corpus extraction from C4, MI/CMI estimators and the Assumption 4 test. |

**Experiments**

| Directory | Contents |
| --- | --- |
| [experiments/slurm/](experiments/slurm/) | One Slurm job script per paper result. |
| [results/](results/) | Outputs of the original runs behind the numbers in the paper. |
| [docs/PROVENANCE.md](docs/PROVENANCE.md) | Maps every number and figure in the paper to the script, command and original output it came from. |

<details>
<summary>File overview</summary>

```
src/toy_model/
  config.py                      all hyperparameters (Table 1)
  dgp.py                         HierarchicalDGP, FlatDGP, Bayes-optimal reference losses
  control_dgp.py                 matched-MI copy-channel control DGP, fitted to a hierarchical DGP
  Transformer.py                 pre-LN Transformer with RoPE
  train.py                       training loop; logs the metrics at every eval step
  metrics.py                     Hydra (layer- and head-wise), induction score, function-vector score
  assumption5.py                 diagnostic probe logged during training (not reported in the paper)
  significance_test.py           multi-seed paired tests: --contrast flat (Fig. 3) | control (Fig. 4)
  plot_emergence.py              Fig. 1: overlays hierarchical / flat / control curves
  branch_recoverability.py       Z(0) linear probe under branch ablation
  run_branch_recoverability.py   driver for the branch-recoverability result (Sec. 4.3)
  hydra_mechanism_tests.py       per-head direct projection <o_k, a> and the Hydra/copy-suppression correlation
  run_copy_suppression.py        driver: hierarchical vs matched-MI control (Sec. 4.3)
  experiment.py                  single hierarchical-vs-flat run with plots (for quick inspection)
src/c4_assumption4/
  make_corpus.py                 extracts documents from a C4 JSONL(.gz) shard
  data_assumptions.py            plug-in MI / CMI (Miller-Madow) estimators and the recoverability probe
  a4_real_text.py                Assumption 4 test, shuffle null, bootstrap CIs, robustness grid
  plot_a4.py                     Figure 2
```
</details>

---

## Installation and Setup

```bash
# 1) Clone the repository
git clone https://github.com/UKPLab/tmlr2026-hierarchical-latent-structure
cd tmlr2026-hierarchical-latent-structure

# 2) Create and activate a fresh virtual environment (Python 3.12)
python -m venv .venv
source .venv/bin/activate

# 3) Install the dependencies
pip install -r requirements.txt
```

**Notes**:

- The toy experiments need one GPU. Any GPU with at least 16 GB is enough: the models are tiny, and run time comes
  from the metric evaluations. Our runs used single A100 / A6000-class GPUs.
- The C4 experiment is CPU-only.
- Training on GPU is not bit-exact across runs, so reruns reproduce the effect sizes closely but not to the last
  digit.

---

## How to Use This Project

Run the toy scripts from inside `src/toy_model/`, because they use flat imports. The job scripts in
`experiments/slurm/` do this for you. Submit them from the repository root, with `ENV_ACTIVATE` set to your
environment's activate script:

```bash
mkdir -p logs
ENV_ACTIVATE=$PWD/.venv/bin/activate sbatch --export=ALL experiments/slurm/fig3_hier_vs_flat.sbatch
```

### 1. Hierarchical vs flat DGP (Figure 3)

```bash
cd src/toy_model
python significance_test.py --contrast flat --n_seeds 10 --base_seed 115 --out_dir ../../outputs/fig3
```

### 2. Hierarchical vs matched-MI control (Figure 4)

```bash
python significance_test.py --contrast control --n_seeds 5 --base_seed 115 --out_dir ../../outputs/fig4
```

### 3. Emergence curves (Figure 1)

```bash
python plot_emergence.py --flat ../../outputs/fig3/curves.json --control ../../outputs/fig4/curves.json \
       --out ../../outputs/fig1.pdf
```

**Expected results** (1-3): each significance run writes `significance_summary.csv` (one row per metric x window,
with Cohen's d, paired t and Wilcoxon p-values, and Bonferroni decisions over 12 tests), `pvalue_heatmap.svg`,
`effect_sizes.svg`, `training_curves_mean.svg` and `curves.json`. For the flat contrast, the head-wise Hydra,
induction and function-vector tests (9 of 12) are significant after Bonferroni correction, with Cohen's d between
1.8 (head-wise Hydra, final) and 4.5 (FV, AUC); layer-wise Hydra is not (d = 0.5-0.7). See
[results/fig3_hier_vs_flat/](results/fig3_hier_vs_flat/) and
[results/fig4_hier_vs_control/](results/fig4_hier_vs_control/) for the original outputs.

### 4. Branch recoverability and copy suppression (Section 4.3)

```bash
python run_branch_recoverability.py --steps 5000 --seed 0
python run_copy_suppression.py --steps 5000 --seed 1000
```

**Expected results**: probe accuracy for Z(0) stays near 1.0 up to 8 of 16 ablated branches and halves at about 14;
29% of heads in the hierarchical model are copy-suppressing vs 0% in the control, with Spearman 0.57 between a
head's Hydra compensation and its copy suppression.

### 5. Assumption 4 on C4 (Figure 2)

The original input was `c4-0000.json.gz`, the first shard of English C4 as distributed in Dolma. Any C4 shard in
JSONL form works:

```bash
python src/c4_assumption4/make_corpus.py --input c4-0000.json.gz --output data/corpus_a4.txt \
       --num_docs 20000 --min_words 200 --max_words 1000
python src/c4_assumption4/a4_real_text.py --text data/corpus_a4.txt --K0 10 --K1 10 --S 8 \
       --bootstrap 200 --grid --out outputs/a4_real_results.json
python src/c4_assumption4/plot_a4.py --results outputs/a4_real_results.json --out outputs/a4_result.svg
```

**Expected results**: even/odd segment accuracy 0.789/0.781 against a shuffle null of about 0.55, and 78/87/84% of
the inter-segment dependence explained by the global proxy at distances 1/4/7. A rerun with this code reproduces
these numbers exactly ([results/c4_assumption4/](results/c4_assumption4/)).

### Parameter description

`significance_test.py`:

* `--contrast {flat,control}`: comparison DGP. In the outputs, the "flat" / `f_` columns refer to whichever DGP
  was selected.
* `--control_test {control,hierarchical}`: with `--contrast control`, the test set the control model is evaluated
  on (default: held-out control data).
* `--n_seeds`, `--base_seed`: number of paired runs and the first seed. DGP instances whose Bayes-optimal query
  entropy drops by less than 0.08 nats across context are rejected, and the seed is advanced by 100 (Section 4.1).
* `--fast`: short runs for a smoke test.
* `--out_dir`, `--alpha`: output directory and family-wise significance level.

`a4_real_text.py`:

* `--K0`, `--K1`: number of k-means clusters for the global and segment-level proxies.
* `--S`: number of segments per document.
* `--bootstrap`: number of bootstrap resamples for confidence intervals.
* `--grid`: also run the robustness grid over proxy resolutions.

### Notes on the code and the submitted paper

The code here is the code that produced the paper's numbers. Where the paper's description differs from it, the
code is what was run. The following points differ from the submitted version of the paper:

- **Prior over Z(0).** Section 4.1 says Z(0) is drawn from a *uniform* prior. `dgp.py` draws π0 once per DGP
  instance from Dirichlet(1, …, 1), so it is non-uniform and differs across seeds.
- **Chance level in branch recoverability.** The paper reports "chance 1/4". The probe sets its number of classes to
  `max(z0) + 1` over the test set. In the original run that was 3, so the highest Z(0) state never appeared among
  the 512 test sequences (probably because the Dirichlet prior made it rare). The probe therefore had 3 classes,
  and the script reported chance as 0.333.
- **Table 1 vs `config.py`.** The runs used `warmup_batches = 50` (Table 1: 500) and `eval_every = 100`
  (Table 1: 200). The branch-recoverability and copy-suppression runs used batch size 256 and evaluated every 250
  steps (Table 1: 64).
- **Control-model evaluation set.** In the original Fig. 4 run (`results/fig4_hier_vs_control/`), the control model
  was evaluated on the *hierarchical* test set. `--contrast control` now evaluates it on held-out control data by
  default; add `--control_test hierarchical` to reproduce the original behaviour.
- **Robustness grid.** The grid run in `results/c4_assumption4/log.txt` includes K0 = 10, K1 = 50, where only 0.8%
  of the inter-segment dependence is explained by the global proxy. Fig. 2c plots the real-vs-null marginal MI,
  which stays well separated, but the sentence "all effects are stable across proxy resolution" does not hold for
  the fraction-explained statistic at K1 = 50.

---

## Third-Party Resources

| Resource | Used for | Source | License |
| --- | --- | --- | --- |
| **C4** (English) | Natural-language corpus for the Assumption 4 test (Figure 2). | [allenai/c4](https://huggingface.co/datasets/allenai/c4), shard as distributed in [Dolma](https://huggingface.co/datasets/allenai/dolma) | ODC-BY |

No C4 text is included in this repository; `make_corpus.py` extracts the documents from a shard you download.

## Institutional Links

- **UKP Lab** (Ubiquitous Knowledge Processing Lab): [https://www.ukp.tu-darmstadt.de/](https://www.ukp.tu-darmstadt.de/)
- **Technische Universität Darmstadt**: [https://www.tu-darmstadt.de/](https://www.tu-darmstadt.de/)

---

## Cite

The paper is under review at TMLR. Please use the following citation until it is published:

```
@article{hierarchical-latent-structures-2026,
  title   = {Hierarchical Latent Structures in Data Generation Process Unify Mechanistic Phenomena across Scale},
  author  = {TBD},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  note    = {Under review}
}
```

---

## Disclaimer

> This repository contains experimental software and is published for the sole purpose of giving additional
> background details on the respective publication.
