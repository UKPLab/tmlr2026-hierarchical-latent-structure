# Provenance: where each paper result came from

Source tree: the authors' cluster work directory, surveyed 2026-12-11; paths below are relative to it. Every number below was checked
against the original log or output file, which is copied into `results/`.

## Result → original script → this repo

| Paper result | Original location (run date) | Original output | In this repo |
| --- | --- | --- | --- |
| Fig. 3, Sec. 4.3: hier vs flat, 10 seeds (seeds 115–124), d = 1.82 (head-wise Hydra, final) … 4.46 (FV, AUC), 12 tests, Bonferroni 0.00417 | `jupyter_test/DGP/Code3/significance_test.py --n_seeds 10` (2026-05-28) | `jupyter_test/DGP/results/`, log `jupyter_test/DGP/res.txt` | `src/toy_model/significance_test.py --contrast flat`; `results/fig3_hier_vs_flat/` |
| Fig. 4: hier vs matched-MI control, 5 seeds from 115 | `Control_multi_run/significance_test.py --n_seeds 5 --base_seed 115` (job `run_control_toy.sh`, 2026-08-07) | `Control_multi_run/results/` | `src/toy_model/significance_test.py --contrast control`; `results/fig4_hier_vs_control/` |
| Fig. 1 | Not produced by a script. Assembled from the two `training_curves_mean.svg` above | — | `src/toy_model/plot_emergence.py` (new; needs `curves.json`, which the original runs did not save) |
| Branch recoverability: acc 1.00 → 0.94 at k = 8, half-collapse k ≈ 14/16; negative single-ablation deltas of Hydra heads | `toy_recover/run_branch_recoverability.py --steps 5000 --seed 0` (job `run_recovery.sh`, 2026-08-07) | `toy_recover/recov_results/recoverability_results.json`, log `toy_recover.txt` | `src/toy_model/run_branch_recoverability.py`; `results/branch_recoverability/` |
| Copy suppression: 29% CS heads (hier) vs 0% (control); Spearman 0.570, Pearson 0.532, p = 9.97e-05 | `toy_test/run_strictness_test.py --steps 5000 --seed 1000` (job `run_strictness.sh`, 2026-08-08) | `toy_test/strictness_contrast/strictness_contrast.json` | `src/toy_model/run_copy_suppression.py` (renamed); `results/copy_suppression/` |
| Fig. 2, Sec. 4.3: A4 on 20k C4 docs; even/odd accuracy 0.789/0.781, null 0.55; 78/87/84% explained at δ = 1/4/7; robustness grid | `TMLR_exp/a4_real_text.py --K0 10 --K1 10 --S 8 --bootstrap 200 --grid`, then `plot_a4.py` (job `run_a4_real.sh`, 2026-08-10) | `TMLR_exp/a4_real_results.json`, `a4_result.svg`, log `a4_res.txt` | `src/c4_assumption4/`; `results/c4_assumption4/` |
| C4 corpus | `TMLR_exp/make_corpus.py` on `TMLR_exp/c4-0000.json.gz` (2026-07-20) | `TMLR_exp/corpus_a4.txt` (20,000 docs, 200–1000 words) | `src/c4_assumption4/make_corpus.py`. The arguments `--num_docs 20000 --min_words 200 --max_words 1000` were not recorded. They are inferred from the corpus file, whose document lengths span exactly 200–1000 words |

## How the code was consolidated

The toy-model code was copied from directory to directory between experiments. The core modules, checked by MD5
and by comparing ASTs, are related as follows:

- `jupyter_test/DGP/Code3` was used for Fig. 3. The later shared core differs from it only in comments and in a
  commented-out duplicate of `measure_induction_score`. The shared core is the copy in `toy_control/`,
  `toy_recover/`, `toy_test/` and `supplementary_root/toy_model_hierarchy/`, and also the supplementary material
  submitted with the paper. `dgp.py`, `metrics.py`, `train.py`, `Transformer.py`, `experiment.py` and
  `significance_test.py` are functionally identical across all of these. This repo starts from the `toy_test/`
  copy.
- `Control_multi_run` (Fig. 4) is a fork of `Code_TMLR_v3`. That fork adds the "revised-theory" probes (A5′, A6′,
  pairwise Hydra), which are switched off and not reported. Its baseline metric functions are AST-identical to the
  core. Its `train()` differs only by skipping the A5/A6 probes. Its `significance_test.py` differs by building the
  control DGP with `fit_markov_copy_to_hierarchical(h_dgp, n_fit=2000)` and evaluating both models on the
  hierarchical test set.
  These differences are now in the core, behind flags:
  - `train(..., run_assumption_probes=True|False)`.
  - `significance_test.py --contrast flat|control`. `control` turns the probes off, as in the original run. The A5
    probe draws `torch.randn` on the device, so turning it off is kept for exactness.
- `control_dgp.py`, `hydra_mechanism_tests.py` and `branch_recoverability.py` were byte-identical in every
  directory that contained them.

## Changes made in this repo, beyond copying

- `train.py`: added the `run_assumption_probes` flag (default `True`, which is the original behaviour).
- `significance_test.py`: added `--contrast`, made the plot legend label follow the contrast, and added saving
  `curves.json`.
- `plot_emergence.py`: new.
- `run_strictness_test.py` was renamed to `run_copy_suppression.py`.
- Slurm scripts were rewritten: relative paths, no mail directives.

- `significance_test.py`: `ax.boxplot(labels=...)` was replaced by `ax.set_xticks(...)`. Matplotlib 3.11 removed
  the `labels` argument, and the cluster env now has 3.11.0, so the original script crashes at the plotting step.

Verification (2026-12-11):

- **C4 / Fig. 2:** rerun with the repo code at full scale (20,000 docs, no bootstrap or grid). It reproduces the
  headline numbers exactly: 0.789/0.781, null 0.551/0.559, and 0.784/0.868/0.837 explained.
- **Toy model:** GPU smoke test (Slurm job 511825, 30 min). It ran `--fast` with 3 seeds for both contrasts, the
  Fig. 1 overlay, and both probe drivers at 60 steps. Every step completed. This checks only that the code runs; it
  does not reproduce the paper's numbers. Two identical `--fast` runs on the same node gave slightly different
  values (FV final d = 6.72 vs 5.60). GPU training is not bit-exact, so a full rerun will match the paper closely
  but not to the last digit.
- The full-scale toy runs (Fig. 3/4, recoverability, copy suppression) have not been rerun.

## Not part of this paper (left out)

| Directory | What it is |
| --- | --- |
| `supplementary_root/`, `corpus_generator/`, `configs/`, `analysis/`, `pcsg_large_ablation/`, `pcsg_multilevel/` | PCFG / n-gram corpus generator (Rust) and training pipeline, plus OLMo checkpoint evaluation. They are in the earlier supplementary zip, but the current paper has no PCFG, n-gram or OLMo results |
| `Code_TMLR_v3/` | Revised-theory probes (A5′, Lemma 2, A6′, Theorem 4′; 8 seeds). Not reported |
| `M-sweep/` | Hydra vs number of branches m (`run_hydra_vs_m.py`). Not reported. With 1 seed per m the result was flat (Spearman(m, Hyd) = −0.1) |
| `toy_control/` (`run_mechanism_tests.py`, `run_control_experiment.py`), `toy_test/run_redundancy_tests.py` | Exploratory mechanism and redundancy tests. Not reported |
| `TMLR_exp/olmo_assumptions.py`, `data_assumptions.py` (main), `plot_results.py` | Earlier assumption probes on OLMo. Only the MI/CMI and probe helpers of `data_assumptions.py` are used |
| `jupyter_test/DGP/Code`, `Code2`, notebooks | Earlier iterations of the toy model |
| `SPIT/`, `co-factchecker-openrouter-migration/`, `faithful_abstraction/` | Other projects |
