"""
run_copy_suppression.py  —  is copy-suppression (and value-dependent weighting)
                               hierarchy-induced, or generic?
─────────────────────────────────────────────────────────────────────────────────
Trains identical models on the HierarchicalDGP and the matched-MI Control A, then
runs the UNCHANGED test_strictness (hydra_mechanism_tests) on each. Reports, side
by side:
  * copy-suppression: Spearman/Pearson correlation between per-head Hydra and
    -<o_k,a>  (the direct-projection copy-suppression score), and frac of heads
    with <o_k,a> < 0;
  * value-dependent weighting: aggregator_weight_cv.

Decision rule (this is the number that fixes the theory framing):
  If copy-suppression correlation is POSITIVE in the hierarchical model and ~0 in
  the control, then copy-suppression is HIERARCHY-INDUCED -> the chain
  "hierarchy -> copy-suppression -> Hydra" has empirical backing.
  Same logic for the CV (value-dependent weighting): drop in the control => it too
  is hierarchy-induced; stays high => it is generic (not a real second mechanism).

Both identifications are reported (gradient-cosine and mechanism-grounded), since
the CV is identification-sensitive.

    python run_copy_suppression.py --steps 5000 --seed 0 --out strictness_contrast
    python run_copy_suppression.py --self-test        # no torch: import check only
"""
from __future__ import annotations
import argparse, json
from pathlib import Path


def _default(o):
    import numpy as np
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.integer,)):  return int(o)
    if isinstance(o, np.ndarray):     return o.tolist()
    if isinstance(o, tuple):          return list(o)
    return str(o)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--n-fit", type=int, default=2000)
    ap.add_argument("--subset-size", type=int, default=2)
    ap.add_argument("--out", default="strictness_contrast")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        import hydra_mechanism_tests, control_dgp   # noqa: F401
        print("imports OK; test_strictness + fit_markov_copy_to_hierarchical available.")
        return

    import torch
    from dgp import build_hierarchical_test_set, build_flat_test_set, _bayes_ce_hierarchical
    from config import cfg
    from experiment import make_model, make_hierarchical_dgp
    from control_dgp import fit_markov_copy_to_hierarchical
    from train import train
    import hydra_mechanism_tests as H
    import metrics

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = cfg.data.num_segments
    tk = dict(num_batches=args.steps, batch_size=args.batch_size, lr=cfg.experiment.lr,
              warmup_batches=cfg.experiment.warmup_batches,
              use_cosine_decay=cfg.experiment.use_cosine_decay,
              eval_every=args.eval_every, log_every=0)

    seed = args.seed
    while True:
        hier  = make_hierarchical_dgp(seed)
        delta = _bayes_ce_hierarchical(hier, 0)["H_query"] - _bayes_ce_hierarchical(hier, hier.num_segments-1)["H_query"]
        if delta < 0.08:
            print('Insufficeint improvment from context, trying new seed...')
            seed += 100
        else:
            break
    fit = fit_markov_copy_to_hierarchical(hier, n_fit=2000)
    ctrl = fit["dgp"]


    results = {}
    for name, dgp in [("hierarchical", hier), ("control_A", ctrl)]:
        print(f"\n=== Training on {name} ({args.steps} steps) ===")
        test = dgp.sample(cfg.experiment.test_size)
        torch.manual_seed(args.seed)                       # identical init
        model = make_model().to(device)
        train(model, dgp, test_sets=test, **tk)

        block = {"test_loss": float(metrics.evaluate(model, test, device))}
        print(f"  [{name}] test_loss={block['test_loss']:.3f}")
        # strictness under BOTH identifications (CV is identification-sensitive)
        for tag, ident_fn in [
            ("gradient_cosine",
             lambda: H.identify_redundant_and_aggregator(model, test, device, m, args.subset_size)),
            ("mechanism_grounded",
             lambda: H.identify_mechanism_grounded(model, test, device, m,
                                                   n_estimators=max(args.subset_size, 6))),
        ]:
            ident = ident_fn()
            s = H.test_strictness(model, test, device, ident)
            block[tag] = s
            print(f"  [{name}/{tag}] copy-suppr spearman={s['spearman_r']:.3f} "
                  f"(pearson={s['pearson_r']:.3f}, p={s['pearson_p']:.3g}); "
                  f"frac_cs={s['frac_copy_suppression']:.2f}; CV={s['aggregator_weight_cv']:.3f}")
        results[name] = block

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "strictness_contrast.json", "w") as f:
        json.dump(results, f, indent=2, default=_default)

    print("\n=== CONTRAST (hierarchical vs matched-MI control) ===")
    for tag in ("gradient_cosine", "mechanism_grounded"):
        h = results["hierarchical"][tag]; c = results["control_A"][tag]
        print(f"[{tag}]")
        print(f"  copy-suppression spearman :  hier={h['spearman_r']:+.3f}   control={c['spearman_r']:+.3f}")
        print(f"  frac copy-suppression     :  hier={h['frac_copy_suppression']:.2f}    control={c['frac_copy_suppression']:.2f}")
        print(f"  aggregator weight CV      :  hier={h['aggregator_weight_cv']:.3f}   control={c['aggregator_weight_cv']:.3f}")
    print(f"\nWrote {out/'strictness_contrast.json'}")
    print("Read: copy-suppression positive in hier & ~0 in control => hierarchy-induced")
    print("      (the missing 'hierarchy -> copy-suppression' link). Same logic for CV.")


if __name__ == "__main__":
    main()
