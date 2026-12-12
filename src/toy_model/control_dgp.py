"""
control_dgp.py  —  Control A: matched-MI, non-hierarchical DGP (reviewer control)
─────────────────────────────────────────────────────────────────────────────────
A copy-based process with NO global latent and NO conditionally-independent
segments (Assumption 4 is false), fitted so its mutual-information-vs-distance
curve I(x_t; x_{t-d}) matches the HierarchicalDGP's. Reproduces the reviewer's two
named factors -- long-range mutual information and *repeated evidence* (tokens
literally recur) -- while removing hierarchy.

Two copy components (fit to match the full MI curve):
  * global : with prob cg, copy a UNIFORMLY random PAST position. Propagating
             lineages give a FLAT long-range MI plateau -- the common-cause-like
             signature -- but via many lineage sources and token-copying, with no
             explicit latent variable and no segment factorization.
  * local  : with prob cl, copy a recent position at lag 1+Geometric(decay) --
             supplies the extra short-range MI the hierarchical DGP has from its
             within-segment structure.
  * else   : sample fresh from the matched marginal.

`fit_markov_copy_to_hierarchical(hier_dgp)` returns a fitted control DGP + a match
report. Subclasses the toy `_BaseDGP`, so it drops into train.py / metrics.py
unchanged (same seq_len/num_segments/seg_len; the FV metric runs identically --
the point being FV/Hydra should NOT emerge here if they need hierarchy).
"""
from __future__ import annotations
import numpy as np
from dgp import _BaseDGP


def mi_vs_distance(tokens, distances, vocab_size, max_pairs=2_000_000, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros(len(distances), dtype=np.float64)
    for i, d in enumerate(distances):
        a = tokens[:, d:].reshape(-1).astype(np.int64)
        b = tokens[:, :-d].reshape(-1).astype(np.int64)
        if a.size > max_pairs:
            sel = rng.integers(0, a.size, size=max_pairs); a, b = a[sel], b[sel]
        n = a.size
        pa = np.bincount(a, minlength=vocab_size) / n
        pb = np.bincount(b, minlength=vocab_size) / n
        _, cnt = np.unique(a * vocab_size + b, return_counts=True)
        pab = cnt / n
        H = lambda p: float(-(p[p > 0] * np.log(p[p > 0])).sum())
        out[i] = max(0.0, H(pa) + H(pb) - H(pab))
    return out


def _entropy(p): return float(-(p[p > 0] * np.log(p[p > 0])).sum())


def _js(p, q):
    m = 0.5 * (p + q)
    kl = lambda x, y: float((x[x > 0] * (np.log(x[x > 0]) - np.log(y[x > 0] + 1e-300))).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


class MarkovCopyDGP(_BaseDGP):
    def __init__(self, vocab_size, seq_len, num_segments, marginal,
                 copy_global, copy_local, local_decay, seed=None):
        self._marginal = np.asarray(marginal, dtype=np.float64)
        self._marginal /= self._marginal.sum()
        self._cg, self._cl, self._decay = float(copy_global), float(copy_local), float(local_decay)
        super().__init__(vocab_size, seq_len, num_segments, seed)

    def _build_cpts(self): pass

    def _sample_sequence(self, rng):
        T, V = self.seq_len, self.vocab_size
        toks = np.empty(T, dtype=np.int32)
        marg, cg, cl, decay = self._marginal, self._cg, self._cl, self._decay
        for t in range(T):
            r = rng.random()
            if t == 0 or r >= cg + cl:
                toks[t] = rng.choice(V, p=marg)
            elif r < cg:
                toks[t] = toks[rng.integers(0, t)]           # global uniform-past
            else:
                d = min(max(1, rng.geometric(decay)), t)      # local recent lag
                toks[t] = toks[t - d]
        return toks, None, np.zeros(self.num_segments, dtype=np.int32)


def build_control_test_set(train_ctrl_dgp: MarkovCopyDGP, test_size: int) -> dict:
    """In-distribution test set for a fitted MarkovCopyDGP: same copy parameters
    and marginal, fresh sampling RNG (seed+50), as for the other DGPs' test sets."""
    d = train_ctrl_dgp
    dgp = MarkovCopyDGP(d.vocab_size, d.seq_len, d.num_segments, d._marginal,
                        d._cg, d._cl, d._decay, seed=d.seed)
    dgp._rng_sample = np.random.default_rng(None if d.seed is None else d.seed + 50)
    data = dgp.sample(test_size)
    data["meta"] = {"name": "Matched-MI control — in-distribution", "dgp_type": "control"}
    return data


def fit_markov_copy_to_hierarchical(hier_dgp, distances=None, n_fit=2000, seed=7,
                                    cg_grid=(0.5, 0.6, 0.65, 0.72, 0.8),
                                    cl_grid=(0.0, 0.08, 0.15, 0.22),
                                    decay_grid=(0.4, 0.6)):
    """Grid-search the two-component copy params to minimise max|ΔMI| against the
    hierarchical MI curve (robust; the greedy proportional fit oscillates)."""
    V, T, seg = hier_dgp.vocab_size, hier_dgp.seq_len, hier_dgp.seg_len
    Vfull = hier_dgp.model_vocab_size
    if distances is None:
        distances = [d for d in [1, 2, 3, 5, 7, 11, 13, 19, 23, 31, 47, 63]
                     if d < T and d % seg != 0]
    distances = list(distances)
    hs = hier_dgp.sample(n_fit)["tokens"]
    target = mi_vs_distance(hs, distances, Vfull)
    marg = np.bincount(hs[hs < V].reshape(-1), minlength=V).astype(np.float64); marg /= marg.sum()

    best = None
    for cg in cg_grid:
        for cl in cl_grid:
            if cg + cl > 0.97:
                continue
            for decay in decay_grid:
                ctrl = MarkovCopyDGP(V, T, hier_dgp.num_segments, marg, cg, cl, decay, seed=seed)
                mi = mi_vs_distance(ctrl.sample(n_fit)["tokens"], distances, Vfull)
                dev = float(np.max(np.abs(mi - target)))
                if best is None or dev < best["max_abs_dev_nats"]:
                    best = {"copy_global": cg, "copy_local": cl, "local_decay": decay,
                            "control_mi": [float(x) for x in mi], "max_abs_dev_nats": dev}

    cg, cl, decay = best["copy_global"], best["copy_local"], best["local_decay"]
    ctrl = MarkovCopyDGP(V, T, hier_dgp.num_segments, marg, cg, cl, decay, seed=seed + 999)
    cs = ctrl.sample(n_fit)["tokens"]
    cmarg = np.bincount(cs[cs < V].reshape(-1), minlength=V).astype(np.float64); cmarg /= cmarg.sum()
    best.update({"dgp": ctrl, "distances": distances,
                 "target_mi": [float(x) for x in target],
                 "unigram_js": float(_js(marg, cmarg))})
    return best


if __name__ == "__main__":
    from dgp import HierarchicalDGP
    from config import cfg
    dc = cfg.data
    hd = HierarchicalDGP(vocab_size=dc.vocab_size, seq_len=dc.seq_len, num_segments=dc.num_segments,
                         alpha_query=dc.alpha_query, k0=dc.K0, k1=dc.K1, seed=0,
                         pi1_concentration=dc.pi1_concentration, embedding_noise=dc.embedding_noise)
    print(f"hierarchical: seq_len={hd.seq_len} num_segments={hd.num_segments} seg_len={hd.seg_len} vocab={hd.vocab_size}")
    rep = fit_markov_copy_to_hierarchical(hd, n_fit=3000)
    print(f"\ncg={rep['copy_global']:.3f} cl={rep['copy_local']:.3f}  "
          f"max|dMI|={rep['max_abs_dev_nats']:.4f} nats  unigram_JS={rep['unigram_js']:.4f}")
    print("\n  d    target   control    |d|")
    for d, t, c in zip(rep["distances"], rep["target_mi"], rep["control_mi"]):
        print(f"  {d:3d}   {t:7.4f}  {c:7.4f}   {abs(t-c):.4f}")
    assert rep["max_abs_dev_nats"] < 0.12 and rep["unigram_js"] < 0.01, "MI/marginal match failed"
    print("\nMATCH OK: non-hierarchical copy DGP reproduces the hierarchical MI curve.")
