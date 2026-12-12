"""
Data-side assumption probes (Assumptions 2, 3, 4) for the hierarchical-latent theory.

Each assumption is turned into an estimand computed from a dataset of
    tokens : int array [M, n]          -- M sequences of length n
    z0     : int array [M]             -- global latent per sequence
    z1     : int array [M, S]          -- local latent per segment (S segments)
plus the segment length L (so n = S * L). The SAME estimators run on:
  * synthetic data with GROUND-TRUTH latents (this file: Hierarchical vs Flat DGP), and
  * real text with PROXY latents (separate adapter: doc-cluster for z0, local window for z1).

Estimands
---------
A3  Non-degeneracy / recoverability:  I(Z0; X_<t) > 0  and  I(Z1; X_<t | Z0) > 0
      -> probe z0 from growing prefixes (accuracy vs chance, MI lower bound), rising
         with context; probe z1 from within-segment evidence.
A2  Hierarchical (joint) dependence:  I(x_q; Z0 | Z1) > 0  AND  I(x_q; Z1 | Z0) > 0
      -> the "Bayes gap" delta-H in nats; neither latent alone predicts the query token.
A4  Multiple evidence streams:
      (a) redundancy: recover z0 independently from disjoint context halves (both > chance);
      (b) conditional independence signature: I(Z1_i; Z1_j) > 0 but I(Z1_i; Z1_j | Z0) ~ 0
          (marginally dependent through the shared global latent, conditionally independent).

Discrimination target: the Hierarchical DGP satisfies all of these; the Flat DGP (global
latent removed) violates them. That contrast is the empirical content of the assumptions.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


# ======================================================================================
# Information-theoretic helpers (plug-in, nats, with Miller-Madow bias correction)
# ======================================================================================
def _mm_entropy(counts: np.ndarray) -> float:
    """Miller-Madow-corrected entropy (nats) from a count vector."""
    counts = counts[counts > 0].astype(np.float64)
    N = counts.sum()
    if N == 0:
        return 0.0
    p = counts / N
    H = -(p * np.log(p)).sum()
    return H + (len(counts) - 1) / (2.0 * N)   # Miller-Madow correction


def entropy(labels: np.ndarray, K: int) -> float:
    return _mm_entropy(np.bincount(labels, minlength=K))


def cond_entropy(x: np.ndarray, c: np.ndarray, Kx: int, Kc: int) -> float:
    """H(X | C) in nats."""
    N = len(x)
    H = 0.0
    for cv in range(Kc):
        m = c == cv
        n_c = int(m.sum())
        if n_c == 0:
            continue
        H += (n_c / N) * _mm_entropy(np.bincount(x[m], minlength=Kx))
    return H


def mutual_info(a: np.ndarray, b: np.ndarray, Ka: int, Kb: int) -> float:
    """I(A;B) = H(A) - H(A|B), nats, MM-corrected."""
    return entropy(a, Ka) - cond_entropy(a, b, Ka, Kb)


def cond_mutual_info(a, b, c, Ka, Kb, Kc) -> float:
    """I(A;B|C) = sum_c p(c) [H(A|c)+H(B|c)-H(A,B|c)], nats."""
    N = len(a)
    cmi = 0.0
    for cv in range(Kc):
        m = c == cv
        n_c = int(m.sum())
        if n_c < 2:
            continue
        am, bm = a[m], b[m]
        Ha = _mm_entropy(np.bincount(am, minlength=Ka))
        Hb = _mm_entropy(np.bincount(bm, minlength=Kb))
        joint = am * Kb + bm
        Hab = _mm_entropy(np.bincount(joint, minlength=Ka * Kb))
        cmi += (n_c / N) * (Ha + Hb - Hab)
    return cmi


# ======================================================================================
# Probe: linear classifier on token histograms (MI lower bound via test cross-entropy)
# ======================================================================================
def _histogram_features(tokens: np.ndarray, V: int) -> np.ndarray:
    """[M, T] token ids -> [M, V] normalized count histograms."""
    M = tokens.shape[0]
    feats = np.zeros((M, V), dtype=np.float64)
    for i in range(M):
        np.add.at(feats[i], tokens[i], 1.0)
    s = feats.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return feats / s


def probe_recoverability(feats: np.ndarray, labels: np.ndarray, K: int,
                         seed: int = 0) -> dict:
    """Fit a multinomial logistic probe; return test accuracy, chance, and an MI lower
    bound I(label; feats) >= H(label) - CE_test (nats, clipped at 0)."""
    present = np.unique(labels)
    if len(present) < 2:
        return {"acc": float("nan"), "chance": 1.0 / K,
                "mi_lb": 0.0, "n": len(labels)}
    Xtr, Xte, ytr, yte = train_test_split(feats, labels, test_size=0.3,
                                          random_state=seed, stratify=labels)
    clf = LogisticRegression(max_iter=300, C=1.0)
    clf.fit(Xtr, ytr)
    acc = float(clf.score(Xte, yte))
    proba = clf.predict_proba(Xte)                       # [n, |present|]
    col = {c: k for k, c in enumerate(clf.classes_)}
    idx = np.array([col[y] for y in yte])
    ce = float(-np.log(np.clip(proba[np.arange(len(yte)), idx], 1e-12, 1.0)).mean())
    H_prior = _mm_entropy(np.bincount(labels, minlength=K))
    return {"acc": acc, "chance": 1.0 / K, "mi_lb": max(0.0, H_prior - ce),
            "n": len(labels)}


# ======================================================================================
# The three assumption probes
# ======================================================================================
@dataclass
class DataProbeConfig:
    L: int                  # segment length
    S: int                  # number of segments
    V: int                  # vocabulary size
    K0: int                 # global latent cardinality
    K1: int                 # local latent cardinality
    evidence_len: int       # evidence tokens per segment (= L - 2 in the paper)
    prefix_segments: tuple = (1, 2, 4, 8, 16)   # prefix lengths (in segments) for A3
    seg_pair: tuple = (0, 8)                     # (i, j) for A4b conditional independence
    seed: int = 0


def query_positions(cfg: DataProbeConfig) -> np.ndarray:
    """Index of the query token in each segment: last position of the segment."""
    return np.array([s * cfg.L + (cfg.L - 1) for s in range(cfg.S)])


def evidence_slice(cfg: DataProbeConfig, s: int) -> slice:
    return slice(s * cfg.L, s * cfg.L + cfg.evidence_len)


def assumption3_recoverability(tokens, z0, z1, cfg: DataProbeConfig) -> dict:
    """I(Z0; X_<t) rising with prefix length; I(Z1; X_<t | Z0) via within-segment evidence."""
    # --- z0 from growing prefixes ---
    z0_curve = []
    for k in cfg.prefix_segments:
        prefix = tokens[:, : k * cfg.L]
        feats = _histogram_features(prefix, cfg.V)
        r = probe_recoverability(feats, z0, cfg.K0, seed=cfg.seed)
        z0_curve.append({"prefix_segments": k, **r})

    # --- z1 from within-segment evidence (pooled over segments) ---
    ev_feats, z1_lab, z0_lab = [], [], []
    for s in range(cfg.S):
        ev = tokens[:, evidence_slice(cfg, s)]
        ev_feats.append(_histogram_features(ev, cfg.V))
        z1_lab.append(z1[:, s])
        z0_lab.append(z0)
    ev_feats = np.concatenate(ev_feats, 0)
    z1_lab = np.concatenate(z1_lab, 0)
    z0_lab = np.concatenate(z0_lab, 0)
    z1_rec = probe_recoverability(ev_feats, z1_lab, cfg.K1, seed=cfg.seed)

    return {
        "z0_recoverability_curve": z0_curve,
        "z0_recoverability_full": z0_curve[-1],
        "z1_recoverability": z1_rec,
    }


def assumption2_interaction(tokens, z0, z1, cfg: DataProbeConfig) -> dict:
    """Bayes gap: I(x_q; Z0 | Z1) and I(x_q; Z1 | Z0) at the query positions."""
    qpos = query_positions(cfg)
    xq = tokens[:, qpos].reshape(-1)                     # [M*S] query tokens
    z1q = z1.reshape(-1)                                 # [M*S] local latent per query
    z0q = np.repeat(z0, cfg.S)                           # [M*S] global latent per query

    H_xq_given_z1 = cond_entropy(xq, z1q, cfg.V, cfg.K1)
    H_xq_given_z0 = cond_entropy(xq, z0q, cfg.V, cfg.K0)
    z0z1 = z0q * cfg.K1 + z1q
    H_xq_given_both = cond_entropy(xq, z0z1, cfg.V, cfg.K0 * cfg.K1)

    return {
        "I_xq_z0_given_z1": H_xq_given_z1 - H_xq_given_both,   # Assumption 2 (global needed)
        "I_xq_z1_given_z0": H_xq_given_z0 - H_xq_given_both,   # (local needed too)
        "H_xq_given_z1": H_xq_given_z1,
        "H_xq_given_both": H_xq_given_both,
        "n_query_tokens": len(xq),
    }


def assumption4_streams(tokens, z0, z1, cfg: DataProbeConfig) -> dict:
    """(a) redundant recovery of z0 from disjoint halves; (b) marginal-vs-conditional
    dependence of two segments' local latents."""
    # --- (a) redundancy: even vs odd segments ---
    even = [s for s in range(cfg.S) if s % 2 == 0]
    odd = [s for s in range(cfg.S) if s % 2 == 1]

    def half_feats(seg_ids):
        cols = np.concatenate([np.arange(s * cfg.L, (s + 1) * cfg.L) for s in seg_ids])
        return _histogram_features(tokens[:, cols], cfg.V)

    r_even = probe_recoverability(half_feats(even), z0, cfg.K0, seed=cfg.seed)
    r_odd = probe_recoverability(half_feats(odd), z0, cfg.K0, seed=cfg.seed + 1)

    # --- (b) conditional independence signature on two segments' local latents ---
    i, j = cfg.seg_pair
    zi, zj = z1[:, i], z1[:, j]
    mi = mutual_info(zi, zj, cfg.K1, cfg.K1)
    cmi = cond_mutual_info(zi, zj, z0, cfg.K1, cfg.K1, cfg.K0)

    return {
        "redundancy_z0_from_even": r_even,
        "redundancy_z0_from_odd": r_odd,
        "marginal_MI_z1i_z1j": mi,
        "conditional_MI_z1i_z1j_given_z0": cmi,
        "seg_pair": [i, j],
    }


def run_data_probes(tokens, z0, z1, cfg: DataProbeConfig) -> dict:
    return {
        "assumption3": assumption3_recoverability(tokens, z0, z1, cfg),
        "assumption2": assumption2_interaction(tokens, z0, z1, cfg),
        "assumption4": assumption4_streams(tokens, z0, z1, cfg),
        "config": dataclasses.asdict(cfg),
    }


# ======================================================================================
# Hierarchical / Flat DGP (paper Section 4.1) -- ground-truth latents for validation
# ======================================================================================
@dataclass
class DGPParams:
    V: int = 64
    n: int = 128
    S: int = 16
    K0: int = 4
    K1: int = 16
    pi1_concentration: float = 1.5   # softmax temperature on random z0->z1 affinities
                                      # (moderate => informative but noisy z1 about z0)
    alpha_q: float = 0.8
    seed: int = 0

    @property
    def L(self):
        return self.n // self.S

    @property
    def evidence_len(self):
        return self.L - 2


def _build_tables(p: DGPParams, rng):
    """Emission tables and the concentrated pi1(z1|z0). Each z0 concentrates its mass
    over a distinct block of z1 states, so observing z1 is informative about z0."""
    Eev = rng.dirichlet(np.ones(p.V) * 0.3, size=p.K1)       # per-z1 evidence emissions
    E0 = rng.dirichlet(np.ones(p.V) * 0.3, size=p.K0)        # per-z0 query component
    E1 = rng.dirichlet(np.ones(p.V) * 0.3, size=p.K1)        # per-z1 query component

    # pi1[z0]: each z0 gets a distinct but OVERLAPPING distribution over all z1 states,
    # so a single segment's z1 is informative-but-noisy about z0 (leaving residual z0
    # uncertainty, which is what makes I(x_q; z0 | z1) > 0 for Assumption 2). Aggregating
    # z1 across many segments still pins down z0 (Assumption 3's rising recoverability).
    aff = rng.standard_normal((p.K0, p.K1))
    logits = p.pi1_concentration * aff
    pi1 = np.exp(logits - logits.max(axis=1, keepdims=True))
    pi1 /= pi1.sum(axis=1, keepdims=True)
    return Eev, E0, E1, pi1


def generate(p: DGPParams, M: int, hierarchical: bool):
    """Return tokens [M, n], z0 [M], z1 [M, S]. Flat: z0 is a dummy (independent of data)
    and z1 is drawn from its marginal, removing all cross-segment coupling."""
    rng = np.random.default_rng(p.seed)
    Eev, E0, E1, pi1 = _build_tables(p, rng)
    pi1_marg = pi1.mean(axis=0)                              # uniform pi0

    tokens = np.zeros((M, p.n), dtype=np.int64)
    z0 = rng.integers(0, p.K0, size=M)                       # dummy label if flat
    z1 = np.zeros((M, p.S), dtype=np.int64)

    cue = p.V - 1                                            # deterministic [Query] cue token
    for m in range(M):
        for s in range(p.S):
            if hierarchical:
                zl = rng.choice(p.K1, p=pi1[z0[m]])
            else:
                zl = rng.choice(p.K1, p=pi1_marg)
            z1[m, s] = zl
            base = s * p.L
            # evidence tokens (depend on z1 only)
            for t in range(p.evidence_len):
                tokens[m, base + t] = rng.choice(p.V, p=Eev[zl])
            # cue token
            tokens[m, base + p.L - 2] = cue
            # query token
            if hierarchical:
                q = p.alpha_q * E0[z0[m]] + (1 - p.alpha_q) * E1[zl]
            else:
                # marginalize over z0 -> no dependence on any global latent
                q = p.alpha_q * E0.mean(axis=0) + (1 - p.alpha_q) * E1[zl]
            tokens[m, base + p.L - 1] = rng.choice(p.V, p=q)
    return tokens, z0, z1


def dgp_probe_config(p: DGPParams) -> DataProbeConfig:
    return DataProbeConfig(L=p.L, S=p.S, V=p.V, K0=p.K0, K1=p.K1,
                           evidence_len=p.evidence_len,
                           prefix_segments=tuple(k for k in (1, 2, 4, 8, p.S) if k <= p.S),
                           seg_pair=(0, p.S // 2), seed=p.seed)
