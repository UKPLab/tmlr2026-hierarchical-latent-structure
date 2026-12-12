"""
Assumption 4 verification on real text (C4), with a segment-shuffle negative control.

Assumption 4 (multiple evidence streams): disjoint context chunks X_{S_i} each inform a
shared global latent Z0 through distinct local latents Z1_i, with Z1_i _|_ Z1_j | Z0
(marginally dependent through Z0, conditionally independent given it).

We verify two measurable consequences on real documents:
  (A4a) Redundancy: Z0 is recoverable from DISJOINT halves of a document's context
        (even-indexed vs odd-indexed segments), each above chance.
  (A4b) Conditional-independence signature: for two segments' local latents,
        I(Z1_i; Z1_j) > 0  but  I(Z1_i; Z1_j | Z0) is much smaller
        (the shared global latent explains away the inter-segment dependence).

PROXIES (real text has no ground-truth latents):
  Z0 = cluster label of the whole document (TF-IDF -> KMeans, K0 clusters).
  Z1 = cluster label of a segment (TF-IDF -> KMeans, K1 clusters).

CIRCULARITY CONTROL (segment-shuffle null):
  Proxies are functions of the tokens, so a spurious "shared structure" could be a
  pipeline artifact. We rebuild pseudo-documents by independently permuting each segment
  position across documents -- same token distribution, same fitted proxy models, only the
  within-document coupling destroyed. If A4a/A4b survive the shuffle they are artifacts;
  if they collapse, the structure is real. The fitted KMeans models are shared between the
  real and shuffled conditions so the ONLY difference is cross-segment coupling.

Note on interpretation: on real text, conditioning on the coarse Z0 proxy is not expected
to drive inter-segment MI exactly to zero -- adjacent segments carry local coherence beyond
the global topic. We therefore report the FRACTION of inter-segment dependence explained by
Z0, and its growth with segment separation, as the honest quantitative form of A4b.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from data_assumptions import mutual_info, cond_mutual_info, probe_recoverability


_WORD = re.compile(r"[A-Za-z0-9]+")


@dataclass
class A4Config:
    S: int = 8                 # segments per document
    min_tokens: int = 32       # drop docs with fewer whitespace tokens than this
    K0: int = 10               # global (document) clusters
    K1: int = 10               # local (segment) clusters
    max_features: int = 5000   # TF-IDF vocabulary cap
    max_docs: int = 20000
    pool_pairs: bool = True    # pool same-separation segment pairs for robust MI at moderate M
    seed: int = 0

    @property
    def pair_distances(self):
        return tuple(sorted({1, max(1, self.S // 2), self.S - 1}))


# ---------------------------------------------------------------------------------------
# Tokenize + segment
# ---------------------------------------------------------------------------------------
def load_corpus(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def segment_documents(docs: list[str], cfg: A4Config) -> np.ndarray:
    """Return chunk_text: object array [M, S] of segment strings. Each doc is split into
    S contiguous equal token-spans (variable absolute length). Short docs are dropped."""
    rows = []
    for d in docs:
        toks = _WORD.findall(d.lower())
        if len(toks) < max(cfg.min_tokens, cfg.S):
            continue
        parts = np.array_split(np.array(toks, dtype=object), cfg.S)
        rows.append([" ".join(p.tolist()) for p in parts])
        if len(rows) >= cfg.max_docs:
            break
    if not rows:
        raise RuntimeError("No documents long enough; lower --min_tokens or --S.")
    return np.array(rows, dtype=object)


# ---------------------------------------------------------------------------------------
# Fit proxies on REAL data, then assign to any chunk_text with the SAME fitted models
# ---------------------------------------------------------------------------------------
class ProxyModels:
    def __init__(self, cfg: A4Config):
        self.cfg = cfg
        self.doc_vec = TfidfVectorizer(max_features=cfg.max_features, min_df=2,
                                       token_pattern=r"(?u)\b\w+\b")
        self.seg_vec = TfidfVectorizer(max_features=cfg.max_features, min_df=2,
                                       token_pattern=r"(?u)\b\w+\b")
        self.doc_km = KMeans(n_clusters=cfg.K0, n_init=10, random_state=cfg.seed)
        self.seg_km = KMeans(n_clusters=cfg.K1, n_init=10, random_state=cfg.seed)

    def fit(self, chunk_text: np.ndarray):
        M, S = chunk_text.shape
        doc_text = [" ".join(chunk_text[m]) for m in range(M)]
        seg_text = [chunk_text[m, s] for m in range(M) for s in range(S)]
        self.doc_km.fit(self.doc_vec.fit_transform(doc_text))
        self.seg_km.fit(self.seg_vec.fit_transform(seg_text))
        return self

    def assign_z0(self, chunk_text: np.ndarray) -> np.ndarray:
        doc_text = [" ".join(chunk_text[m]) for m in range(chunk_text.shape[0])]
        return self.doc_km.predict(self.doc_vec.transform(doc_text))

    def assign_z1(self, chunk_text: np.ndarray) -> np.ndarray:
        M, S = chunk_text.shape
        flat = [chunk_text[m, s] for m in range(M) for s in range(S)]
        lab = self.seg_km.predict(self.seg_vec.transform(flat))
        return lab.reshape(M, S)

    def half_features(self, chunk_text: np.ndarray, seg_ids):
        text = [" ".join(chunk_text[m, s] for s in seg_ids)
                for m in range(chunk_text.shape[0])]
        return self.doc_vec.transform(text)


# ---------------------------------------------------------------------------------------
# Segment-shuffle null: independently permute each segment column across documents
# ---------------------------------------------------------------------------------------
def shuffle_segments(chunk_text: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    M, S = chunk_text.shape
    out = np.empty_like(chunk_text)
    for s in range(S):
        out[:, s] = chunk_text[rng.permutation(M), s]
    return out


# ---------------------------------------------------------------------------------------
# A4a and A4b
# ---------------------------------------------------------------------------------------
def a4a_redundancy(models: ProxyModels, chunk_text: np.ndarray, z0: np.ndarray,
                   cfg: A4Config) -> dict:
    S = cfg.S
    even = [s for s in range(S) if s % 2 == 0]
    odd = [s for s in range(S) if s % 2 == 1]
    r_even = probe_recoverability(models.half_features(chunk_text, even),
                                  z0, cfg.K0, seed=cfg.seed)
    r_odd = probe_recoverability(models.half_features(chunk_text, odd),
                                 z0, cfg.K0, seed=cfg.seed + 1)
    return {"z0_from_even": r_even, "z0_from_odd": r_odd, "chance": 1.0 / cfg.K0}


def a4b_conditional_independence(z0: np.ndarray, z1: np.ndarray, cfg: A4Config) -> dict:
    S = cfg.S
    out = []
    for dist in cfg.pair_distances:
        pairs = [(i, i + dist) for i in range(S - dist)]
        if cfg.pool_pairs:
            # Pool all same-separation pairs into one estimate (M*(S-dist) samples),
            # assuming the joint depends on separation not absolute position. This is
            # what lets moderate M support larger K0/K1.
            zi = np.concatenate([z1[:, i] for i, _ in pairs])
            zj = np.concatenate([z1[:, j] for _, j in pairs])
            z0p = np.concatenate([z0 for _ in pairs])
            m = mutual_info(zi, zj, cfg.K1, cfg.K1)
            c = cond_mutual_info(zi, zj, z0p, cfg.K1, cfg.K1, cfg.K0)
            n_samples = len(zi)
        else:
            ms, cs = [], []
            for i, j in pairs:
                ms.append(mutual_info(z1[:, i], z1[:, j], cfg.K1, cfg.K1))
                cs.append(cond_mutual_info(z1[:, i], z1[:, j], z0, cfg.K1, cfg.K1, cfg.K0))
            m, c = float(np.mean(ms)), float(np.mean(cs))
            n_samples = z1.shape[0]
        out.append({
            "separation": dist,
            "marginal_MI": float(m),
            "conditional_MI": float(c),
            # fraction of inter-segment dependence explained by z0; undefined when there
            # is essentially no marginal dependence to explain (m ~ 0).
            "frac_explained_by_z0": float((m - c) / m) if m > 1e-3 else float("nan"),
            "n_pairs": len(pairs),
            "n_samples": int(n_samples),
        })
    return {"by_separation": out}


def run_a4(chunk_text: np.ndarray, cfg: A4Config) -> dict:
    models = ProxyModels(cfg).fit(chunk_text)

    def evaluate(ct):
        z0 = models.assign_z0(ct)
        z1 = models.assign_z1(ct)
        return {"a4a_redundancy": a4a_redundancy(models, ct, z0, cfg),
                "a4b_conditional_independence": a4b_conditional_independence(z0, z1, cfg)}

    real = evaluate(chunk_text)
    shuffled = evaluate(shuffle_segments(chunk_text, cfg.seed))
    return {"real": real, "shuffled": shuffled,
            "meta": {"M": int(chunk_text.shape[0]), **dataclasses.asdict(cfg)}}


# ---------------------------------------------------------------------------------------
# Bootstrap CIs over documents (clustering fixed; captures document-sampling variance)
# ---------------------------------------------------------------------------------------
def _mi_by_sep(z0, z1, cfg):
    """Return {sep: (marginal, conditional)} on the given label arrays (pooled pairs)."""
    S = cfg.S
    res = {}
    for dist in cfg.pair_distances:
        pairs = [(i, i + dist) for i in range(S - dist)]
        zi = np.concatenate([z1[:, i] for i, _ in pairs])
        zj = np.concatenate([z1[:, j] for _, j in pairs])
        z0p = np.concatenate([z0 for _ in pairs])
        res[dist] = (mutual_info(zi, zj, cfg.K1, cfg.K1),
                     cond_mutual_info(zi, zj, z0p, cfg.K1, cfg.K1, cfg.K0))
    return res


def _ci(samples):
    a = np.asarray(samples, dtype=np.float64)
    return {"mean": float(a.mean()), "lo": float(np.percentile(a, 2.5)),
            "hi": float(np.percentile(a, 97.5))}


def bootstrap_a4(chunk_text: np.ndarray, cfg: A4Config, n_boot: int = 200,
                 n_boot_probe: int = 60) -> dict:
    """Document-level bootstrap. MI CIs use all n_boot resamples (cheap); redundancy-probe
    CIs refit a logistic probe per resample and are capped at n_boot_probe for runtime."""
    from sklearn.linear_model import LogisticRegression

    models = ProxyModels(cfg).fit(chunk_text)
    ct_shuf = shuffle_segments(chunk_text, cfg.seed)
    M = chunk_text.shape[0]
    even = [s for s in range(cfg.S) if s % 2 == 0]
    odd = [s for s in range(cfg.S) if s % 2 == 1]

    def precompute(ct):
        return {"z0": models.assign_z0(ct), "z1": models.assign_z1(ct),
                "Xe": models.half_features(ct, even), "Xo": models.half_features(ct, odd)}

    data = {"real": precompute(chunk_text), "shuffled": precompute(ct_shuf)}
    rng = np.random.default_rng(cfg.seed)

    boot = {c: {"mi": {d: {"marginal": [], "conditional": []} for d in cfg.pair_distances},
                "redund": {"even": [], "odd": []}} for c in data}

    for b in range(n_boot):
        idx = rng.integers(0, M, size=M)
        oob = np.setdiff1d(np.arange(M), idx)          # out-of-bag: held-out test set
        do_probe = b < n_boot_probe and len(oob) > cfg.K0
        for c, dd in data.items():
            mis = _mi_by_sep(dd["z0"][idx], dd["z1"][idx], cfg)
            for d, (m, cm) in mis.items():
                boot[c]["mi"][d]["marginal"].append(m)
                boot[c]["mi"][d]["conditional"].append(cm)
            if do_probe:
                ytr, yte = dd["z0"][idx], dd["z0"][oob]
                if len(np.unique(ytr)) < 2:
                    continue
                for half, X in (("even", dd["Xe"]), ("odd", dd["Xo"])):
                    clf = LogisticRegression(max_iter=300, C=1.0)
                    clf.fit(X[idx], ytr)
                    boot[c]["redund"][half].append(float(clf.score(X[oob], yte)))

    out = {}
    for c in data:
        out[c] = {
            "redundancy": {"even": _ci(boot[c]["redund"]["even"]),
                           "odd": _ci(boot[c]["redund"]["odd"])},
            "by_separation": [
                {"separation": d,
                 "marginal_MI": _ci(boot[c]["mi"][d]["marginal"]),
                 "conditional_MI": _ci(boot[c]["mi"][d]["conditional"])}
                for d in cfg.pair_distances],
        }
    out["n_boot"] = n_boot
    out["n_boot_probe"] = n_boot_probe
    return out


# ---------------------------------------------------------------------------------------
# Robustness grid over (K0, K1, S)
# ---------------------------------------------------------------------------------------
def default_grid(base: A4Config):
    """Vary one axis at a time around the base config."""
    cfgs = {(base.K0, base.K1, base.S)}
    for k0 in (10, 20, 50):
        cfgs.add((k0, base.K1, base.S))
    for k1 in (10, 20, 50):
        cfgs.add((base.K0, k1, base.S))
    for s in (6, 8, 12):
        cfgs.add((base.K0, base.K1, s))
    return sorted(cfgs)


def run_grid(docs: list[str], base: A4Config, configs=None) -> list[dict]:
    configs = configs or default_grid(base)
    rows = []
    for (K0, K1, S) in configs:
        cfg = dataclasses.replace(base, K0=K0, K1=K1, S=S)
        ct = segment_documents(docs, cfg)
        res = run_a4(ct, cfg)
        far = cfg.pair_distances[-1]

        def far_marg(cond):
            for r in res[cond]["a4b_conditional_independence"]["by_separation"]:
                if r["separation"] == far:
                    return r["marginal_MI"], r["frac_explained_by_z0"]
            return float("nan"), float("nan")

        rm, rf = far_marg("real")
        sm, _ = far_marg("shuffled")
        rows.append({
            "K0": K0, "K1": K1, "S": S, "M": int(ct.shape[0]), "far_sep": far,
            "real_far_marginal_MI": rm, "real_far_frac_explained": rf,
            "shuffled_far_marginal_MI": sm,
            "real_redundancy_even": res["real"]["a4a_redundancy"]["z0_from_even"]["acc"],
            "shuffled_redundancy_even": res["shuffled"]["a4a_redundancy"]["z0_from_even"]["acc"],
        })
    return rows


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------
def _print_report(res: dict):
    def block(tag, r):
        red = r["a4a_redundancy"]
        print(f"  [{tag}] A4a redundancy: z0 from EVEN acc={red['z0_from_even']['acc']:.3f}, "
              f"from ODD acc={red['z0_from_odd']['acc']:.3f} (chance {red['chance']:.3f})")
        for row in r["a4b_conditional_independence"]["by_separation"]:
            print(f"  [{tag}] A4b sep={row['separation']:>2}: "
                  f"marginal MI={row['marginal_MI']:.4f}  conditional={row['conditional_MI']:.4f}  "
                  f"frac explained by z0={row['frac_explained_by_z0']:.3f}")
    print(f"M={res['meta']['M']} docs, S={res['meta']['S']}, K0={res['meta']['K0']}, "
          f"K1={res['meta']['K1']}")
    block("REAL", res["real"])
    block("SHUFFLED (null)", res["shuffled"])


def main():
    import argparse
    import json
    ap = argparse.ArgumentParser(description="A4 verification on real text + shuffle null.")
    ap.add_argument("--text", required=True, help="corpus.txt, one document per line")
    ap.add_argument("--S", type=int, default=8)
    ap.add_argument("--K0", type=int, default=10)
    ap.add_argument("--K1", type=int, default=10)
    ap.add_argument("--min_tokens", type=int, default=32)
    ap.add_argument("--max_docs", type=int, default=20000)
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="number of document bootstrap resamples for CIs (0 = off)")
    ap.add_argument("--grid", action="store_true",
                    help="also run the (K0,K1,S) robustness grid")
    ap.add_argument("--out", default="a4_real_results.json")
    args = ap.parse_args()

    cfg = A4Config(S=args.S, K0=args.K0, K1=args.K1, min_tokens=args.min_tokens,
                   max_docs=args.max_docs)
    docs = load_corpus(args.text)
    chunk_text = segment_documents(docs, cfg)
    res = run_a4(chunk_text, cfg)
    _print_report(res)

    if args.bootstrap > 0:
        print(f"Bootstrapping ({args.bootstrap} resamples) ...")
        res["bootstrap"] = bootstrap_a4(chunk_text, cfg, n_boot=args.bootstrap)
    if args.grid:
        print("Running robustness grid ...")
        res["grid"] = run_grid(docs, cfg)
        for r in res["grid"]:
            print(f"  K0={r['K0']:>2} K1={r['K1']:>2} S={r['S']:>2}: "
                  f"real far-marg={r['real_far_marginal_MI']:.3f} "
                  f"shuf={r['shuffled_far_marginal_MI']:.3f} "
                  f"frac={r['real_far_frac_explained']:.3f}")

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
