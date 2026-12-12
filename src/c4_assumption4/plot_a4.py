"""Render a4_real_results.json to a publication-quality SVG.

Panels:
  (A4b) inter-segment mutual information vs segment separation: real marginal, real
        conditional (given Z0), and the shuffle-null marginal. Error bars are 95%
        bootstrap CIs when present.
  (A4a) redundant recovery of Z0 from disjoint halves (even/odd), real vs shuffle,
        with the chance line; bootstrap CIs as whiskers when present.
  (grid, optional) real vs shuffle far-separation marginal MI across (K0,K1,S) settings.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
})

REAL = "#2166ac"      # blue
COND = "#762a83"      # purple
SHUF = "#b8b8b8"      # grey (null)


def _seprows(cond_block):
    return cond_block["a4b_conditional_independence"]["by_separation"]


def _val(x):
    """Accept either a scalar or a {'mean','lo','hi'} CI dict."""
    return x["mean"] if isinstance(x, dict) else x


def _err(rows, key):
    """Return (means, yerr[2,N]) if CI dicts present, else (means, None)."""
    means, lo, hi, has_ci = [], [], [], False
    for r in rows:
        v = r[key]
        if isinstance(v, dict):
            has_ci = True
            means.append(v["mean"]); lo.append(v["mean"] - v["lo"]); hi.append(v["hi"] - v["mean"])
        else:
            means.append(v); lo.append(0); hi.append(0)
    return means, ([lo, hi] if has_ci else None)


def plot(res: dict, out: str):
    has_grid = "grid" in res and res["grid"]
    boot = res.get("bootstrap")
    ncol = 3 if has_grid else 2
    fig, axes = plt.subplots(1, ncol, figsize=(4.6 * ncol, 4.0))
    axA, axB = axes[0], axes[1]

    # ---- Panel A4b: MI vs separation ----
    real_rows = _seprows(res["real"])
    shuf_rows = _seprows(res["shuffled"])
    seps = [r["separation"] for r in real_rows]

    if boot:
        bre = {r["separation"]: r for r in boot["real"]["by_separation"]}
        bsh = {r["separation"]: r for r in boot["shuffled"]["by_separation"]}
        rm, rm_e = _err([bre[s] for s in seps], "marginal_MI")
        rc, rc_e = _err([bre[s] for s in seps], "conditional_MI")
        sm, sm_e = _err([bsh[s] for s in seps], "marginal_MI")
    else:
        rm = [r["marginal_MI"] for r in real_rows]; rm_e = None
        rc = [r["conditional_MI"] for r in real_rows]; rc_e = None
        sm = [r["marginal_MI"] for r in shuf_rows]; sm_e = None

    axA.errorbar(seps, rm, yerr=rm_e, marker="o", color=REAL, capsize=3,
                 label=r"real: $I(Z^{(1)}_i;Z^{(1)}_j)$")
    axA.errorbar(seps, rc, yerr=rc_e, marker="s", ls="--", color=COND, capsize=3,
                 label=r"real: $I(Z^{(1)}_i;Z^{(1)}_j\mid Z^{(0)})$")
    axA.errorbar(seps, sm, yerr=sm_e, marker="^", ls=":", color=SHUF, capsize=3,
                 label=r"shuffle null: marginal")
    axA.axhline(0, color="k", lw=0.6)
    axA.set_xlabel("segment separation $\\delta$")
    axA.set_ylabel("mutual information (nats)")
    axA.set_title("(a) A4: conditional independence")
    axA.set_xticks(seps)
    axA.legend(fontsize=8.5, frameon=False)

    # annotate fraction explained by Z0 at each separation (real)
    for r in real_rows:
        fe = r.get("frac_explained_by_z0")
        if fe == fe:  # not NaN
            axA.annotate(f"{fe:.0%}", (r["separation"], r["marginal_MI"]),
                         textcoords="offset points", xytext=(0, 6),
                         fontsize=7.5, color=REAL, ha="center")

    # ---- Panel A4a: redundancy ----
    chance = 1.0 / res["meta"]["K0"]
    rr = res["real"]["a4a_redundancy"]
    sr = res["shuffled"]["a4a_redundancy"]
    labels = ["even\nhalf", "odd\nhalf"]
    x = range(len(labels))
    w = 0.36
    real_acc = [rr["z0_from_even"]["acc"], rr["z0_from_odd"]["acc"]]
    shuf_acc = [sr["z0_from_even"]["acc"], sr["z0_from_odd"]["acc"]]
    real_err = shuf_err = None
    if boot:
        br, bs = boot["real"]["redundancy"], boot["shuffled"]["redundancy"]
        real_acc = [br["even"]["mean"], br["odd"]["mean"]]
        shuf_acc = [bs["even"]["mean"], bs["odd"]["mean"]]
        real_err = [[real_acc[0] - br["even"]["lo"], real_acc[1] - br["odd"]["lo"]],
                    [br["even"]["hi"] - real_acc[0], br["odd"]["hi"] - real_acc[1]]]
        shuf_err = [[shuf_acc[0] - bs["even"]["lo"], shuf_acc[1] - bs["odd"]["lo"]],
                    [bs["even"]["hi"] - shuf_acc[0], bs["odd"]["hi"] - shuf_acc[1]]]
    axB.bar([i - w / 2 for i in x], real_acc, w, yerr=real_err, capsize=3,
            color=REAL, label="real")
    axB.bar([i + w / 2 for i in x], shuf_acc, w, yerr=shuf_err, capsize=3,
            color=SHUF, label="shuffle null")
    axB.axhline(chance, color="k", ls="--", lw=0.8, label=f"chance = {chance:.2f}")
    axB.set_xticks(list(x)); axB.set_xticklabels(labels)
    axB.set_ylabel(r"$Z^{(0)}$ recovery accuracy")
    axB.set_ylim(0, 1)
    axB.set_title("(b) A4: redundant evidence streams")
    axB.legend(fontsize=8.5, frameon=False)

    # ---- Panel: robustness grid ----
    if has_grid:
        axC = axes[2]
        rows = res["grid"]
        names = [f"{r['K0']}/{r['K1']}/{r['S']}" for r in rows]
        xr = range(len(rows))
        axC.bar([i - w / 2 for i in xr], [r["real_far_marginal_MI"] for r in rows], w,
                color=REAL, label="real")
        axC.bar([i + w / 2 for i in xr], [r["shuffled_far_marginal_MI"] for r in rows], w,
                color=SHUF, label="shuffle null")
        axC.set_xticks(list(xr)); axC.set_xticklabels(names, rotation=60, ha="right",
                                                      fontsize=7.5)
        axC.set_xlabel(r"$K_0$ / $K_1$ / $S$")
        axC.set_ylabel("far-separation marginal MI (nats)")
        axC.set_title("(c) robustness across settings")
        axC.legend(fontsize=8.5, frameon=False)

    fig.tight_layout()
    fig.savefig(out, format="svg", bbox_inches="tight")
    print(f"Wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="a4_real_results.json")
    ap.add_argument("--out", default="a4_result.svg")
    args = ap.parse_args()
    with open(args.results) as f:
        res = json.load(f)
    plot(res, args.out)


if __name__ == "__main__":
    main()
