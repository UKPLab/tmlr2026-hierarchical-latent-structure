"""
hydra_mechanism_tests.py
════════════════════════
Discriminating tests for the *rewritten* Hydra construction (Proposition 6).
The submitted draft already establishes that the Hydra effect occurs (head/layer
self-repair >= 0), that Assumption 5 heads decorrelate, and that induction/FV
exist. These tests verify the parts the theory REWRITE introduced, which the
submitted experiments do not cover:

  Test 1  Renormalization (Prop 6, Remark 3): ablating a redundant branch
          estimator RAISES the downstream aggregator's attention mass on the
          surviving branches (1/m -> 1/(m-1)) and lowers it on the ablated
          branch. Turns "Hydra occurs" into "Hydra occurs by attention
          renormalization".

  Test 2  Strictness decomposition (Prop 6 proof): strict Hydra (>0) tracks the
          two named sources -- copy-suppression (the ablated head's direct target
          projection <o_k,a> < 0) and value-dependent aggregator weighting -- not
          a (false) Jensen effect. Correlates per-head Hydra with per-head
          direct projection; reports aggregator weight non-uniformity.

  Test 4  Redundancy-witness overlap (localized Assumption 5 -> Prop 6): the
          DECORRELATED subset R (low gradient cosine) COINCIDES with the
          Hydra-active heads (high compensation on ablation). Shows the
          decorrelation the draft measures is the *redundancy* Prop 6 consumes.

All three share one identification procedure (`identify_redundant_and_aggregator`)
so "which heads" is decided once. Built on the toy interfaces:
  model.layers[l].attn(x, ablate_heads=[...], return_attn=True) -> (out, probs)
  model(x, ablate_heads={l:[h]}) ; forward hook on model.layers[l] -> residual
  model.unembed.weight ; assumption5.measure_gradient_decorrelation

NOTE: torch is unavailable in the authoring environment, so the torch paths are
syntax-checked only. The pure-numpy analysis cores (`_renorm_shift`,
`_strictness_corr`, `_overlap_stats`) are unit-tested via `--self-test`.
"""
from __future__ import annotations

from collections import namedtuple
from typing import Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception:                       # allow --self-test without torch
    torch = None
    nn = None

Identification = namedtuple(
    "Identification",
    ["R", "aggregator", "branch_positions", "hydra_matrix", "cosine_matrix",
     "n_layers", "n_heads"],
)


# ═════════════════════════════════════════════════════════════════════════════
# Pure-numpy analysis cores  (unit-tested; no torch)
# ═════════════════════════════════════════════════════════════════════════════

def _renorm_shift(mass_full: np.ndarray, mass_abl: np.ndarray,
                  own_branch: int) -> dict:
    """
    mass_full, mass_abl : (n_branches,) aggregator attention mass over branches,
                          full vs. ablated pass. own_branch : index fed by the
                          ablated estimator. Returns the ablated-branch drop, the
                          mean survivor rise, and the uniform-renormalization
                          reference 1/(m-1) - 1/m.
    """
    m = len(mass_full)
    surv = [b for b in range(m) if b != own_branch]
    d_own = float(mass_abl[own_branch] - mass_full[own_branch])
    d_surv = float(np.mean(mass_abl[surv] - mass_full[surv])) if surv else float("nan")
    uniform_pred = (1.0 / (m - 1) - 1.0 / m) if m > 1 else float("nan")
    return {"delta_own": d_own, "delta_surv_mean": d_surv,
            "uniform_prediction": uniform_pred, "n_branches": m}


def _strictness_corr(hydra_flat: np.ndarray, direct_flat: np.ndarray) -> dict:
    """
    Correlate per-head Hydra with copy-suppression = (-direct projection).
    Positive correlation ⇒ heads that suppress the target (direct<0) show the
    strongest self-repair when removed — the proposition's mechanism.
    """
    from scipy import stats
    cs = -direct_flat                       # copy-suppression score
    finite = np.isfinite(hydra_flat) & np.isfinite(cs)
    h, c = hydra_flat[finite], cs[finite]
    if h.size < 3 or np.allclose(h.std(), 0) or np.allclose(c.std(), 0):
        return {"pearson_r": float("nan"), "pearson_p": float("nan"),
                "spearman_r": float("nan"), "n": int(h.size),
                "frac_copy_suppression": float("nan")}
    pr, pp = stats.pearsonr(c, h)
    sr, _ = stats.spearmanr(c, h)
    frac_cs = float(np.mean(direct_flat[finite] < 0))
    return {"pearson_r": float(pr), "pearson_p": float(pp),
            "spearman_r": float(sr), "n": int(h.size),
            "frac_copy_suppression": frac_cs}


def _overlap_stats(hydra_flat: np.ndarray, decorr_flat: np.ndarray,
                   k: int) -> dict:
    """
    hydra_flat  : (N,) per-head compensation on ablation (higher = more Hydra-active)
    decorr_flat : (N,) per-head decorrelation witness = min |cos| with others
                  (lower = more decorrelated)
    Overlap of the top-k Hydra heads with the k most-decorrelated heads (Jaccard),
    plus the (expected negative) correlation between decorrelation and Hydra.
    """
    from scipy import stats
    N = len(hydra_flat)
    k = max(1, min(k, N))
    top_hydra = set(np.argsort(hydra_flat)[::-1][:k].tolist())
    most_decorr = set(np.argsort(decorr_flat)[:k].tolist())     # lowest cosine
    inter = top_hydra & most_decorr
    union = top_hydra | most_decorr
    jacc = len(inter) / len(union) if union else float("nan")
    finite = np.isfinite(hydra_flat) & np.isfinite(decorr_flat)
    if finite.sum() >= 3 and hydra_flat[finite].std() > 0 and decorr_flat[finite].std() > 0:
        sr, sp = stats.spearmanr(decorr_flat[finite], hydra_flat[finite])
    else:
        sr, sp = float("nan"), float("nan")
    return {"k": k, "jaccard_topk": float(jacc),
            "overlap_count": int(len(inter)),
            "spearman_decorr_vs_hydra": float(sr),
            "spearman_p": float(sp),
            "top_hydra_idx": sorted(top_hydra),
            "most_decorr_idx": sorted(most_decorr)}


def _mutual_decorrelation(C: np.ndarray, hydra_flat: np.ndarray, k: int,
                          n_perm: int = 2000, seed: int = 0) -> dict:
    """Flipped Test 4: are the top-k Hydra-active heads MUTUALLY decorrelated?
    Compares their mean pairwise |cos| to random k-subsets (permutation p).
    Low within-set mean + small p  ⇒  the redundant (Hydra-active) subset is
    decorrelated, i.e. Assumption-5 decorrelation IS a property of the redundancy
    Prop 6 uses. Otherwise the two are unrelated."""
    absC = np.abs(C).astype(float).copy()
    N = absC.shape[0]
    np.fill_diagonal(absC, np.nan)
    def mean_pairwise(idx):
        sub = absC[np.ix_(idx, idx)]
        vals = sub[~np.isnan(sub)]
        return float(vals.mean()) if vals.size else float("nan")
    k = max(2, min(k, N))
    top = np.argsort(hydra_flat)[::-1][:k]
    within = mean_pairwise(top)
    allpairs = float(np.nanmean(absC))
    rng = np.random.default_rng(seed)
    rand = np.array([mean_pairwise(rng.choice(N, size=k, replace=False))
                     for _ in range(n_perm)])
    p = float(np.mean(rand <= within))
    return {"within_set_mean_cos": within, "all_pairs_mean_cos": allpairs,
            "perm_p_decorrelated": p, "k": int(k),
            "top_hydra_idx": sorted(int(i) for i in top)}


def _lh(idx: int, n_heads: int) -> tuple[int, int]:
    """flat layer-major index -> (layer, head)."""
    return idx // n_heads, idx % n_heads


def _flat(l: int, h: int, n_heads: int) -> int:
    return l * n_heads + h


# ═════════════════════════════════════════════════════════════════════════════
# torch helpers  (mirror the toy forward; syntax-checked only here)
# ═════════════════════════════════════════════════════════════════════════════

def _branch_positions(T: int, num_segments: int) -> list[int]:
    """Segment-end key positions the aggregator pools (exclude the final segment,
    which contains the readout/query position T-1)."""
    seg = T // num_segments
    return [ (s + 1) * seg - 1 for s in range(num_segments - 1) ]


def _forward_capture_attn(model, x, capture_layer: int,
                          ablate_heads: Optional[dict] = None):
    """Replicate Transformer.forward manually, returning the attn_probs (B,H,T,T)
    at `capture_layer`, with optional head ablation applied per layer. Mirrors
    TransformerLayer.forward exactly (x + attn(ln1 x); x + ff(ln2 x))."""
    ablate_heads = ablate_heads or {}
    h = model.embed(x)
    captured = None
    for i, layer in enumerate(model.layers):
        heads = ablate_heads.get(i, [])
        h_ln = layer.ln1(h)
        if i == capture_layer:
            attn_out, probs = layer.attn(h_ln, ablate_heads=heads, return_attn=True)
            captured = probs.detach()
        else:
            attn_out = layer.attn(h_ln, ablate_heads=heads)
        h = h + attn_out
        h = h + layer.ff(layer.ln2(h))
    return captured


def _direct_projections(model, test_set, device) -> np.ndarray:
    """<o_{l,h}, a> for every head: the head's DIRECT contribution to the target
    logit at its own layer. Negative = copy-suppression. Shape (L, H)."""
    tokens = test_set["tokens"]
    x = torch.tensor(tokens[:, :-1], dtype=torch.long, device=device)
    y = torch.tensor(tokens[:, -1],  dtype=torch.long, device=device)
    n_layers = len(model.layers); n_heads = model.layers[0].attn.nhead
    W_U = model.unembed.weight
    acts: dict[int, torch.Tensor] = {}
    def _hook(idx):
        def hook(m, i, o): acts[idx] = o.detach()
        return hook
    def _proj(hh): return (hh[:, -1, :] * W_U[y]).sum(dim=-1)

    handles = [model.layers[l].register_forward_hook(_hook(l)) for l in range(n_layers)]
    model.eval()
    with torch.no_grad():
        model(x); full = {l: _proj(acts[l]) for l in range(n_layers)}
        direct = np.zeros((n_layers, n_heads), dtype=np.float32)
        for l in range(n_layers):
            for h in range(n_heads):
                acts.clear(); model(x, ablate_heads={l: [h]})
                # layer-l residual change = -o_{l,h}; direct proj = full - ablated
                direct[l, h] = (full[l] - _proj(acts[l])).mean().item()
    for hd in handles: hd.remove()
    model.train()
    return direct


def _aggregator_branch_mass(model, x, a_layer: int, a_head: int,
                            branch_positions: list[int], query_pos: int,
                            ablate_heads: Optional[dict] = None) -> np.ndarray:
    """Aggregator head's attention mass from `query_pos` onto each branch
    position; returns (n_branches,) averaged over the batch."""
    probs = _forward_capture_attn(model, x, a_layer, ablate_heads)   # (B,H,T,T)
    m = probs[:, a_head, query_pos, :]                               # (B, T)
    mass = torch.stack([m[:, p] for p in branch_positions], dim=1)   # (B, n_branches)
    return mass.mean(dim=0).cpu().numpy()


def _head_own_branch(model, x, r_layer: int, r_head: int,
                     branch_positions: list[int], query_pos: int) -> int:
    """Which branch the redundant head r attends to most (its 'own' branch)."""
    mass = _aggregator_branch_mass(model, x, r_layer, r_head, branch_positions, query_pos)
    return int(np.argmax(mass))


# ═════════════════════════════════════════════════════════════════════════════
# Shared identification
# ═════════════════════════════════════════════════════════════════════════════

def _gradient_cosine_matrix(model, test_set, device, max_samples: int = 256) -> np.ndarray:
    """Full (L*H, L*H) activation-gradient cosine matrix, layer-major. Replicates
    the internals of assumption5.measure_gradient_decorrelation, which computes but
    does not return the matrix (it only returns min/mean scalars)."""
    from assumption5 import _forward_collecting_head_contribs, _get_head_dims
    n = min(max_samples, len(test_set["tokens"]))
    tokens = test_set["tokens"][:n]; loss_mask = test_set["loss_mask"][:n]
    x = torch.tensor(tokens[:, :-1], dtype=torch.long, device=device)
    y = torch.tensor(tokens[:, 1:],  dtype=torch.long, device=device)
    mmask = torch.tensor(loss_mask,  dtype=torch.float, device=device)
    model.eval()
    with torch.enable_grad():
        logits, head_leaves = _forward_collecting_head_contribs(model, x)
        B, T, V = logits.shape
        crit = nn.CrossEntropyLoss(reduction="none")
        per_token = crit(logits.reshape(B * T, V), y.reshape(B * T)).reshape(B, T)
        loss = (per_token * mmask).sum() / mmask.sum()
        loss.backward()
    n_layers, n_heads, _ = _get_head_dims(model)
    grads = []
    for l in range(n_layers):
        for h in range(n_heads):
            leaf = head_leaves[l][h]
            g = leaf.grad.detach() if leaf.grad is not None else torch.zeros_like(leaf)
            grads.append(g.mean(dim=0).reshape(-1))
    for prm in model.parameters():
        if prm.grad is not None:
            prm.grad.zero_()
    model.train()
    flat = torch.stack(grads)
    normed = flat / flat.norm(dim=1, keepdim=True).clamp(min=1e-10)
    return (normed @ normed.T).cpu().numpy()


def _all_layer_attn(model, x, ablate_heads: Optional[dict] = None) -> list:
    """Per-layer attn_probs (B,H,T,T) via a manual forward mirroring
    Transformer.forward, with optional per-layer head ablation."""
    ablate_heads = ablate_heads or {}
    h = model.embed(x)
    out = []
    for i, layer in enumerate(model.layers):
        heads = ablate_heads.get(i, [])
        h_ln = layer.ln1(h)
        attn_out, probs = layer.attn(h_ln, ablate_heads=heads, return_attn=True)
        out.append(probs.detach())
        h = h + attn_out
        h = h + layer.ff(layer.ln2(h))
    return out


def _branch_profile(attn_layer, head: int, branch_positions: list,
                    query_pos: Optional[int] = None) -> np.ndarray:
    """Read-mass of `head` on each branch position. If query_pos is None, average
    over all query rows (how much the head reads each branch overall); else use
    that single query row."""
    a = attn_layer[:, head]                       # (B, T, T)
    if query_pos is None:
        rows = a.mean(dim=1)                       # (B, T) mean over queries
    else:
        rows = a[:, query_pos, :]                  # (B, T)
    mass = torch.stack([rows[:, p] for p in branch_positions], dim=1)  # (B, n_branches)
    return mass.mean(dim=0).cpu().numpy()


def identify_redundant_and_aggregator(model, test_set, device,
                                      num_segments: int,
                                      subset_size: int = 2) -> Identification:
    """
    R          = the `subset_size` most mutually-decorrelated heads (lowest
                 pairwise |cos| of activation gradients) — the localized
                 Assumption-5 witness.
    aggregator = the downstream head, at the layer where R's ablation compensates
                 most, whose full-pass attention pools the branch positions most
                 strongly (an independent 'pooling' criterion, not chosen to
                 maximize the Test-1 effect).
    """
    from metrics import calculate_headwise_hydra            # HydraResult(matrix, full_tensor)
    hyd = calculate_headwise_hydra(model, test_set, device)
    C = np.abs(_gradient_cosine_matrix(model, test_set, device))   # (L*H, L*H)
    n_layers = len(model.layers); n_heads = model.layers[0].attn.nhead
    T = test_set["tokens"].shape[1]
    bpos = _branch_positions(T, num_segments)

    # R = the min-cosine pair, greedily extended to subset_size.
    off = C.copy(); np.fill_diagonal(off, np.inf)
    i0, j0 = np.unravel_index(np.argmin(off), off.shape)
    members = {int(i0), int(j0)}
    while len(members) < subset_size:
        # add the head with lowest max-cosine to current members
        best, best_val = None, np.inf
        for cand in range(C.shape[0]):
            if cand in members: continue
            v = max(C[cand, mm] for mm in members)
            if v < best_val: best_val, best = v, cand
        if best is None: break
        members.add(int(best))
    R = [_lh(idx, n_heads) for idx in sorted(members)]

    # aggregator layer = where R's heads' ablation compensates most (peak j)
    ft = hyd.full_tensor                                            # (L,H,L)
    peak_js = []
    for (l, h) in R:
        row = ft[l, h, :]
        if l + 1 < n_layers:
            peak_js.append(int(l + 1 + np.argmax(row[l + 1:])))
    a_layer = int(max(set(peak_js), key=peak_js.count)) if peak_js else n_layers - 1

    # aggregator head = pooling head at a_layer: max full-pass branch mass from T-1
    x = torch.tensor(test_set["tokens"][:, :-1], dtype=torch.long, device=device)
    query_pos = x.shape[1] - 1
    pool = []
    for hh in range(n_heads):
        mass = _aggregator_branch_mass(model, x, a_layer, hh, bpos, query_pos)
        pool.append(mass.sum())
    a_head = int(np.argmax(pool))

    return Identification(R=R, aggregator=(a_layer, a_head), branch_positions=bpos,
                          hydra_matrix=hyd.matrix, cosine_matrix=C,
                          n_layers=n_layers, n_heads=n_heads)


# ═════════════════════════════════════════════════════════════════════════════
# Test 1 — renormalization / attention-mass shift
# ═════════════════════════════════════════════════════════════════════════════

def test_renormalization(model, test_set, device, ident: Identification) -> dict:
    x = torch.tensor(test_set["tokens"][:, :-1], dtype=torch.long, device=device)
    query_pos = x.shape[1] - 1
    a_layer, a_head = ident.aggregator
    bpos = ident.branch_positions
    per_head = []
    for (l, h) in ident.R:
        if l >= a_layer:                       # estimator must be upstream of aggregator
            continue
        own = _head_own_branch(model, x, l, h, bpos, query_pos)
        mass_full = _aggregator_branch_mass(model, x, a_layer, a_head, bpos, query_pos)
        mass_abl  = _aggregator_branch_mass(model, x, a_layer, a_head, bpos, query_pos,
                                            ablate_heads={l: [h]})
        shift = _renorm_shift(mass_full, mass_abl, own)
        shift.update({"estimator": (l, h), "own_branch": own})
        per_head.append(shift)
    d_own = float(np.mean([s["delta_own"] for s in per_head])) if per_head else float("nan")
    d_surv = float(np.mean([s["delta_surv_mean"] for s in per_head])) if per_head else float("nan")
    return {"aggregator": (a_layer, a_head), "per_estimator": per_head,
            "mean_delta_own": d_own, "mean_delta_surv": d_surv,
            "prediction": "delta_own < 0 < delta_surv (renormalization)"}


# ═════════════════════════════════════════════════════════════════════════════
# Test 2 — strictness decomposition
# ═════════════════════════════════════════════════════════════════════════════

def test_strictness(model, test_set, device, ident: Identification) -> dict:
    direct = _direct_projections(model, test_set, device)          # (L,H)
    hydra = ident.hydra_matrix                                     # (L,H)
    res = _strictness_corr(hydra.flatten(), direct.flatten())
    # value-dependent-weighting diagnostic: aggregator weight non-uniformity
    x = torch.tensor(test_set["tokens"][:, :-1], dtype=torch.long, device=device)
    a_layer, a_head = ident.aggregator
    mass = _aggregator_branch_mass(model, x, a_layer, a_head, ident.branch_positions,
                                   x.shape[1] - 1)
    cv = float(np.std(mass) / (np.mean(mass) + 1e-12))
    res.update({"aggregator_weight_cv": cv,
                "note": "pearson_r>0: strict Hydra tracks copy-suppression; "
                        "cv>>0 indicates value-dependent weighting also contributes"})
    return res


# ═════════════════════════════════════════════════════════════════════════════
# Test 4 — redundancy-witness overlap
# ═════════════════════════════════════════════════════════════════════════════

def test_redundancy_overlap(model, test_set, device, ident: Identification,
                            k: Optional[int] = None) -> dict:
    C = ident.cosine_matrix
    N = C.shape[0]
    off = C.copy(); np.fill_diagonal(off, np.inf)
    decorr = off.min(axis=1)                          # per-head min |cos| (low=decorrelated)
    hydra = ident.hydra_matrix.flatten()
    if k is None:
        k = max(2, N // 4)
    res = _overlap_stats(hydra, decorr, k)
    # is the identified R subset among the top-Hydra heads?
    R_idx = [_flat(l, h, ident.n_heads) for (l, h) in ident.R]
    top_hydra = set(np.argsort(hydra)[::-1][:k].tolist())
    res.update({"R_idx": R_idx,
                "R_in_top_hydra": [int(i in top_hydra) for i in R_idx],
                "note": "jaccard>0 and negative spearman ⇒ decorrelated subset is "
                        "the redundant (Hydra-active) subset Prop 6 consumes"})
    return res


# ═════════════════════════════════════════════════════════════════════════════
def identify_mechanism_grounded(model, test_set, device, num_segments: int,
                                n_estimators: int = 6) -> Identification:
    """Mechanism-grounded identification (contrast with the gradient-cosine one).
    aggregator  = downstream head whose query-position attention pools the branch
                  positions most (high total branch mass x spread).
    estimators  = top-Hydra heads UPSTREAM of the aggregator that read DISTINCT
                  branches (own_branch = argmax read-mass), so ablating one removes
                  one branch's contribution.
    """
    from metrics import calculate_headwise_hydra
    hyd = calculate_headwise_hydra(model, test_set, device)
    n_layers = len(model.layers); n_heads = model.layers[0].attn.nhead
    T = test_set["tokens"].shape[1]
    bpos = _branch_positions(T, num_segments)
    x = torch.tensor(test_set["tokens"][:, :-1], dtype=torch.long, device=device)
    query_pos = x.shape[1] - 1

    attn = _all_layer_attn(model, x)               # full pass, per-layer (B,H,T,T)

    # aggregator: max (total branch mass from query) * spread(entropy over branches)
    best, best_score = None, -1.0
    for l in range(1, n_layers):
        for h in range(n_heads):
            mass = _branch_profile(attn[l], h, bpos, query_pos)
            tot = float(mass.sum())
            pdist = mass / (mass.sum() + 1e-12)
            ent = float(-(pdist * np.log(pdist + 1e-12)).sum())   # spread
            score = tot * ent
            if score > best_score:
                best_score, best = score, (l, h)
    a_layer, a_head = best

    # estimators: top-Hydra heads upstream of a_layer, reading distinct branches
    order = np.argsort(hyd.matrix.flatten())[::-1]
    R, used_branches = [], set()
    for idx in order:
        l, h = _lh(int(idx), n_heads)
        if l >= a_layer or hyd.matrix[l, h] <= 0:
            continue
        own = int(np.argmax(_branch_profile(attn[l], h, bpos)))   # mean over queries
        if own in used_branches:
            continue
        used_branches.add(own); R.append((l, h))
        if len(R) >= n_estimators:
            break

    C = np.abs(_gradient_cosine_matrix(model, test_set, device))
    return Identification(R=R, aggregator=(a_layer, a_head), branch_positions=bpos,
                          hydra_matrix=hyd.matrix, cosine_matrix=C,
                          n_layers=n_layers, n_heads=n_heads)


def test_redundancy_mutual_decorrelation(model, test_set, device,
                                         ident: Identification,
                                         k: Optional[int] = None) -> dict:
    """Flipped Test 4: are the Hydra-active heads mutually decorrelated?"""
    if k is None:
        k = max(2, len(ident.R))
    res = _mutual_decorrelation(ident.cosine_matrix, ident.hydra_matrix.flatten(), k)
    res["note"] = ("within_set_mean_cos << all_pairs_mean_cos and small "
                   "perm_p_decorrelated  ⇒  Hydra-active heads are mutually "
                   "decorrelated (Assumption 5 relates to Hydra). Otherwise not.")
    return res


# self-test (numpy analysis cores only; no torch, no model)
# ═════════════════════════════════════════════════════════════════════════════

def _self_test() -> None:
    print(">>> SELF-TEST: numpy analysis cores\n")
    rng = np.random.default_rng(0)

    # Test 1 core: uniform full mass 1/m; ablation drops own to ~0, survivors renormalize
    m = 4
    mass_full = np.full(m, 1.0 / m)
    mass_abl = np.array([0.0] + [1.0 / (m - 1)] * (m - 1))
    r = _renorm_shift(mass_full, mass_abl, own_branch=0)
    print("renorm_shift:", {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    assert r["delta_own"] < 0 < r["delta_surv_mean"], "renormalization sign wrong"
    assert abs(r["delta_surv_mean"] - r["uniform_prediction"]) < 1e-9, "survivor rise != 1/(m-1)-1/m"

    # Test 2 core: make Hydra correlate with copy-suppression (direct<0)
    N = 24
    direct = rng.normal(size=N)
    hydra = np.clip(-direct, 0, None) + 0.05 * rng.normal(size=N)   # higher when direct<0
    s = _strictness_corr(hydra, direct)
    print("strictness_corr:", {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()})
    assert s["pearson_r"] > 0.5, "expected positive Hydra~copy-suppression correlation"

    # Test 4 core: decorrelated heads (low cosine) are the Hydra-active ones
    decorr = rng.uniform(0, 1, size=N)
    hydra4 = (1 - decorr) + 0.05 * rng.normal(size=N)               # low cosine -> high hydra
    o = _overlap_stats(hydra4, decorr, k=6)
    print("overlap_stats:", {k: (round(v, 3) if isinstance(v, float) else v)
                             for k, v in o.items() if k not in ("top_hydra_idx", "most_decorr_idx")})
    assert o["jaccard_topk"] > 0.3, "expected top-Hydra to overlap most-decorrelated"
    assert o["spearman_decorr_vs_hydra"] < -0.5, "expected negative decorr-vs-Hydra correlation"

    # Test 4 (flipped) core: make the top-Hydra heads a mutually-decorrelated block
    Nh = 12
    C = rng.uniform(0.4, 0.9, size=(Nh, Nh)); C = (C + C.T) / 2; np.fill_diagonal(C, 1.0)
    block = [0, 1, 2, 3]
    for a in block:
        for b in block:
            if a != b: C[a, b] = 0.05
    hydra_md = np.zeros(Nh); hydra_md[block] = 1.0                 # block = Hydra-active
    md = _mutual_decorrelation(C, hydra_md, k=4, n_perm=1000)
    print("mutual_decorrelation:", {kk: (round(v, 3) if isinstance(v, float) else v)
          for kk, v in md.items() if kk != "top_hydra_idx"})
    assert md["within_set_mean_cos"] < md["all_pairs_mean_cos"], "block should be more decorrelated"
    assert md["perm_p_decorrelated"] < 0.05, "block decorrelation should be significant"

    print("\n>>> SELF-TEST PASSED (analysis math correct; torch paths syntax-checked only).")


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        _self_test()
    else:
        print("Import this module and call run via run_mechanism_tests.py, "
              "or pass --self-test to check the analysis cores without torch.")
