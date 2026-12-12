"""
run_branch_recoverability.py  —  V11 probe entry point
Trains a toy model on the HierarchicalDGP, then runs:
  Arm A: branch-input ablation -> Z^(0) recoverability curve (Theorem 2 premise)
  Arm B: Hydra self-repair supplied by the other branches' readers (head<->branch)

    python run_branch_recoverability.py --steps 5000 --seed 0 --out recov_results
    python run_branch_recoverability.py --self-test        # no torch: cores only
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
    ap.add_argument("--probe-layer", type=int, default=-1)
    ap.add_argument("--n-hydra", type=int, default=4)
    ap.add_argument("--out", default="recov_results")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        import branch_recoverability as B
        B._self_test(); return

    import torch
    from config import cfg
    from experiment import make_model, make_hierarchical_dgp, build_hierarchical_test_set
    from train import train
    import branch_recoverability as B

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    dgp = make_hierarchical_dgp(args.seed)
    test_set = build_hierarchical_test_set(dgp, cfg.experiment.test_size)
    model = make_model().to(device)
    print(f"Training on HierarchicalDGP ({args.steps} steps)...")
    train(model, dgp, test_sets=test_set, num_batches=args.steps,
          batch_size=args.batch_size, lr=cfg.experiment.lr,
          warmup_batches=cfg.experiment.warmup_batches,
          use_cosine_decay=cfg.experiment.use_cosine_decay,
          eval_every=args.eval_every, log_every=0)

    m = cfg.data.num_segments
    layer = None if args.probe_layer < 0 else args.probe_layer

    print("Arm A: branch-input ablation -> Z^(0) recoverability...")
    A = B.arm_A_recoverability(model, test_set, device, m, layer=layer, seed=args.seed)
    print(f"  clean acc={A['clean_acc']:.3f} (chance {1/A['K0']:.3f})  "
          f"half-collapse k={A['half_collapse_k']:.1f}/{m}  graceful={A['graceful']}")
    print(f"  accuracy(k): {[round(a,3) for a in A['z0_decode_accuracy']]}")

    print("Arm B: is Hydra self-repair supplied by other-branch readers?")
    Bres = B.arm_B_hydra_needs_branches(model, test_set, device, m, n_hydra=args.n_hydra)
    if Bres.get("status") == "DEGENERATE_BRANCH_MAP":
        print(f"  [!] {Bres['message']}")
    else:
        print(f"  Hydra heads read {Bres['n_distinct_branches_read']} distinct branches; "
              f"mean repair supplied by others={Bres['mean_repair_supplied_by_other_branches']:.4f}")
        for pd in Bres["per_head"]:
            print(f"    head {pd['head']} branch {pd['branch']}: drop_single={pd['drop_single']:.4f} "
                  f"drop_double={pd['drop_double']:.4f} supplied={pd['repair_supplied_by_other_branches']:.4f}")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "recoverability_results.json", "w") as f:
        json.dump({"arm_A_recoverability": A, "arm_B_hydra_branches": Bres}, f,
                  indent=2, default=_default)
    print(f"\nWrote {out/'recoverability_results.json'}")
    print("\nInterpretation:")
    print("  Arm A graceful degradation  -> Theorem 2's additive branch redundancy holds.")
    print("  Arm B supplied>0 & multi-branch -> Hydra heads ARE the redundant-branch readers,")
    print("        i.e. the self-repair draws on the other branches (Theorem 2 -> Hydra link).")


if __name__ == "__main__":
    main()
