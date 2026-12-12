"""
branch_recoverability.py  —  V11 probe: Theorem 2's premise, and its link to Hydra
─────────────────────────────────────────────────────────────────────────────────
Directly tests the redundancy premise that makes self-repair possible, and ties
the Hydra-active heads to the redundant branches.

Arm A — branch recoverability (Theorem 2, posterior form):
  Ablate the INPUT evidence of k branches (splice k segments from independent
  sequences, i.e. fresh Z^(0)); decode Z^(0) from the model's residual and read
  the target logit. Theorem 2 says the Z^(0) posterior pools ADDITIVELY across
  branches, so removing a few branches degrades it gracefully (the rest recover
  it) and it only collapses as k -> m. The degradation curve is the empirical
  signature of additive branch evidence.

Arm B — Hydra self-repair is supplied by the OTHER branches' readers:
  Map each head to the branch it reads (attention). For a Hydra-active head h*
  reading branch b(h*): ablating h* alone is self-repaired (Hydra); ablating h*
  PLUS the Hydra-active heads that read *other* branches removes the redundant
  sources and the repair should collapse. This makes "Hydra heads <-> redundant
  branches" causal, not correlational.

Built on the toy interfaces; reuses helpers from hydra_mechanism_tests. torch
paths syntax-checked only here; numpy analysis cores unit-tested via --self-test.
"""
from __future__ import annotations
from typing import Optional
import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None; nn = None


# ═════════════════════════════════════════════════════════════════════════════
# pure-numpy analysis cores (unit-tested)
# ═════════════════════════════════════════════════════════════════════════════

def _recoverability_stats(k_vals, accuracy, chance) -> dict:
    """Graceful (additive-evidence) degradation: accuracy stays well above chance
    for small k and only approaches chance as k -> m. Report the half-collapse k
    and the area above chance (normalized), higher = more redundant recovery."""
    k_vals = np.asarray(k_vals, float); acc = np.asarray(accuracy, float)
    m = k_vals.max()
    span = acc[0] - chance
    if span <= 1e-9:
        return {"area_above_chance": 0.0, "half_collapse_k": float("nan"),
                "graceful": False}
    _yy = np.clip(acc - chance, 0, None)
    _area = float(np.sum((_yy[1:] + _yy[:-1]) / 2.0 * np.diff(k_vals)))
    norm_area = _area / (span * m)
    half = chance + 0.5 * span
    below = np.where(acc <= half)[0]
    half_k = float(k_vals[below[0]]) if below.size else float(m)
    graceful = bool(half_k >= 0.3 * m)          # keeps >half accuracy past 30% removed
    return {"area_above_chance": norm_area, "half_collapse_k": half_k,
            "graceful": graceful, "chance": float(chance)}


def _repair_attribution(drop_single: float, drop_double: float) -> dict:
    """drop_single = logit drop when only h* ablated (≈0 if self-repaired);
    drop_double = drop when h* AND the other-branch Hydra readers ablated.
    supplied_by_others = drop_double - drop_single > 0 means the repair of h* was
    supplied by the other-branch readers (branch redundancy)."""
    supplied = float(drop_double - drop_single)
    return {"drop_single": float(drop_single), "drop_double": float(drop_double),
            "repair_supplied_by_other_branches": supplied,
            "repaired_alone": bool(drop_single < 0.5 * max(drop_double, 1e-9))}


# ═════════════════════════════════════════════════════════════════════════════
# torch helpers
# ═════════════════════════════════════════════════════════════════════════════

def _seg_slice(s: int, seg_len: int):
    return slice(s * seg_len, (s + 1) * seg_len)


def branch_ablate(tokens: np.ndarray, branches, seg_len: int, rng) -> np.ndarray:
    """Remove branches' Z^(0) evidence by splicing those segments from an
    independent shuffle of the batch (partners carry independent Z^(0))."""
    out = tokens.copy()
    N = tokens.shape[0]
    for b in branches:
        partner = rng.permutation(N)
        out[:, _seg_slice(b, seg_len)] = tokens[partner][:, _seg_slice(b, seg_len)]
    return out


def _residual_at(model, x, layer: int):
    """Residual after `layer` (post-block), via forward hook."""
    store = {}
    h = model.layers[layer].register_forward_hook(
        lambda m, i, o: store.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
    model(x); h.remove()
    return store["h"]


def fit_z0_probe(model, test_set, device, layer: int, epochs: int = 300):
    """Linear probe: residual[last] at `layer` -> Z^(0). Returns (probe, clean_acc)."""
    tokens = test_set["tokens"]; z0 = np.asarray(test_set["z0"])
    x = torch.tensor(tokens[:, :-1], dtype=torch.long, device=device)
    y = torch.tensor(z0, dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        feats = _residual_at(model, x, layer)[:, -1, :]           # (N, D)
    K0 = int(z0.max()) + 1
    probe = nn.Linear(feats.shape[1], K0).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2)
    lossf = nn.CrossEntropyLoss()
    for _ in range(epochs):
        opt.zero_grad(); loss = lossf(probe(feats), y); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (probe(feats).argmax(-1) == y).float().mean().item()
    return probe, acc, K0


def arm_A_recoverability(model, test_set, device, num_segments: int,
                         layer: Optional[int] = None, seed: int = 0) -> dict:
    """Ablate k=0..m branch inputs; decode Z^(0) from the residual; report the
    degradation curve (Theorem 2's additive-evidence signature)."""
    if layer is None:
        layer = len(model.layers) - 1
    probe, clean_acc, K0 = fit_z0_probe(model, test_set, device, layer)
    tokens = test_set["tokens"]; z0 = np.asarray(test_set["z0"])
    y = torch.tensor(z0, dtype=torch.long, device=device)
    seg_len = (tokens.shape[1]) // num_segments
    rng = np.random.default_rng(seed)
    m = num_segments
    ks = list(range(0, m + 1, max(1, m // 8)))
    if ks[-1] != m: ks.append(m)
    accs = []
    model.eval()
    with torch.no_grad():
        for k in ks:
            if k == 0:
                toks = tokens
            else:
                branches = rng.choice(m, size=k, replace=False)
                toks = branch_ablate(tokens, branches, seg_len, rng)
            x = torch.tensor(toks[:, :-1], dtype=torch.long, device=device)
            feats = _residual_at(model, x, layer)[:, -1, :]
            acc = (probe(feats).argmax(-1) == y).float().mean().item()
            accs.append(acc)
    stats = _recoverability_stats(ks, accs, chance=1.0 / K0)
    return {"k": ks, "z0_decode_accuracy": accs, "clean_acc": clean_acc,
            "K0": K0, **stats,
            "note": "graceful degradation (accuracy held above chance until most "
                    "branches removed) = additive branch redundancy (Theorem 2)."}


def _downstream_target_influence(model, test_set, device, ablate_heads, read_layer):
    """E[<h^{read_layer}[last], W_U[y]>] under the given head ablation."""
    tokens = test_set["tokens"]
    x = torch.tensor(tokens[:, :-1], dtype=torch.long, device=device)
    y = torch.tensor(tokens[:, -1], dtype=torch.long, device=device)
    W_U = model.unembed.weight
    store = {}
    h = model.layers[read_layer].register_forward_hook(
        lambda m, i, o: store.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
    model(x, ablate_heads=ablate_heads) if ablate_heads else model(x)
    h.remove()
    infl = (store["h"][:, -1, :] * W_U[y]).sum(-1).mean().item()
    return infl


def _head_branch_map(model, x, num_segments: int) -> dict:
    """Branch each head reads, attributed from LATE query positions (which can
    attend to all branches under the causal mask) over each segment's FULL span.
    Avoids the early-branch bias of averaging over all query rows."""
    import hydra_mechanism_tests as H
    attn = H._all_layer_attn(model, x)                      # per layer (B,H,T,T)
    T = x.shape[1]; seg = T // num_segments
    n_layers = len(model.layers); n_heads = model.layers[0].attn.nhead
    q_lo = (num_segments - 1) * seg                         # last-segment queries
    spans = [slice(s * seg, (s + 1) * seg) for s in range(num_segments)]
    hb, branch_mass = {}, {}
    for l in range(n_layers):
        for h in range(n_heads):
            a = attn[l][:, h, q_lo:, :]                     # (B, q, T)
            mass = np.array([float(a[:, :, spans[s]].sum(dim=(1, 2)).mean().item())
                             for s in range(num_segments)])
            hb[(l, h)] = int(np.argmax(mass))
            branch_mass[(l, h)] = mass
    return hb, branch_mass


def arm_B_hydra_needs_branches(model, test_set, device, num_segments: int,
                               n_hydra: int = 4) -> dict:
    """For each top-Hydra head h* (reading branch b(h*)), compare the target-logit
    drop when ablating h* alone vs h* plus the other-branch Hydra readers."""
    from metrics import calculate_headwise_hydra
    import hydra_mechanism_tests as H

    hyd = calculate_headwise_hydra(model, test_set, device)
    n_layers = len(model.layers); n_heads = model.layers[0].attn.nhead
    x = torch.tensor(test_set["tokens"][:, :-1], dtype=torch.long, device=device)

    # map every head to the branch it reads (late queries, full spans — fixed)
    head_branch, branch_mass = _head_branch_map(model, x, num_segments)
    n_distinct_all = len(set(head_branch.values()))

    # top Hydra-active heads
    order = np.argsort(hyd.matrix.flatten())[::-1]
    hydra_heads = [H._lh(int(i), n_heads) for i in order[:max(n_hydra, 2)]]
    read_layer = n_layers - 1

    if n_distinct_all <= 1:
        return {"status": "DEGENERATE_BRANCH_MAP",
                "n_distinct_branches_all_heads": n_distinct_all,
                "message": ("head->branch attention map is degenerate (all heads map "
                            "to one branch). Arm B not run. Inspect attention extraction "
                            "before trusting this result — do NOT read it as a null."),
                "hydra_heads": [list(x) for x in hydra_heads]}
    I_full = _downstream_target_influence(model, test_set, device, {}, read_layer)

    per = []
    for (l, h) in hydra_heads:
        b = head_branch[(l, h)]
        # other-branch Hydra readers (the redundant sources)
        others = {}
        for (l2, h2) in hydra_heads:
            if (l2, h2) == (l, h): continue
            if head_branch[(l2, h2)] != b:
                others.setdefault(l2, []).append(h2)
        I_single = _downstream_target_influence(model, test_set, device, {l: [h]}, read_layer)
        abl = {l: [h]}
        for l2, hs in others.items():
            abl.setdefault(l2, []).extend(hs)
        I_double = _downstream_target_influence(model, test_set, device, abl, read_layer)
        attr = _repair_attribution(I_full - I_single, I_full - I_double)
        attr.update({"head": (l, h), "branch": b,
                     "other_branch_readers": {k: v for k, v in others.items()}})
        per.append(attr)

    mean_supplied = float(np.mean([p["repair_supplied_by_other_branches"] for p in per])) if per else float("nan")
    return {"head_branch_map": {f"{k[0]},{k[1]}": v for k, v in head_branch.items()},
            "hydra_heads": [list(x) for x in hydra_heads],
            "n_distinct_branches_read": len({head_branch[hh] for hh in hydra_heads}),
            "per_head": per, "mean_repair_supplied_by_other_branches": mean_supplied,
            "note": "n_distinct_branches_read > 1 and positive "
                    "repair_supplied_by_other_branches ⇒ Hydra self-repair is "
                    "carried by the redundant branches' readers."}


# ═════════════════════════════════════════════════════════════════════════════
def _self_test() -> None:
    print(">>> SELF-TEST: branch-recoverability analysis cores\n")
    # Arm A core: graceful (additive) degradation vs sharp collapse
    m = 16; ks = list(range(0, m + 1, 2)); chance = 0.25
    graceful = [1.0 - 0.75 * (k / m) ** 2 for k in ks]      # holds, then falls
    sharp    = [1.0 if k == 0 else chance for k in ks]      # collapses at k=1
    ga = _recoverability_stats(ks, graceful, chance)
    sa = _recoverability_stats(ks, sharp, chance)
    print("graceful:", {k: round(v,3) if isinstance(v,float) else v for k,v in ga.items()})
    print("sharp:   ", {k: round(v,3) if isinstance(v,float) else v for k,v in sa.items()})
    assert ga["graceful"] and not sa["graceful"], "recoverability discrimination failed"
    assert ga["area_above_chance"] > sa["area_above_chance"]

    # Arm B core: repair supplied by others when double-drop >> single-drop
    r = _repair_attribution(drop_single=0.05, drop_double=0.9)
    print("repair_attribution:", {k: round(v,3) if isinstance(v,float) else v for k,v in r.items()})
    assert r["repair_supplied_by_other_branches"] > 0 and r["repaired_alone"]

    print("\n>>> SELF-TEST PASSED (cores correct; torch paths syntax-checked only).")


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        _self_test()
    else:
        print("Use run_branch_recoverability.py, or --self-test for the analysis cores.")
