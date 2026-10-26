"""
Release v2.3 (2026-10-26) | this file last changed in v2.3
composite_sensitivity.py — File 18/N  [v2.3, standalone, no retraining]
==================================================================
Review item 4: is the sanity-faithfulness inversion an artefact of the
equal-weight composite S = Del + Ins + Compr - Suff (Eq. 20)?

For every seed of the locked multi-seed audit, the faithfulness score is
redefined in eight ways and rho(pi_san, pi_faith) and the family-level
reversal are recomputed with the SAME functions as triax_multiseed.py:

    del, ins, compr, neg_suff   each metric alone (Suff negated: lower is better)
    del_plus_ins                curve metrics only
    compr_minus_suff            point metrics only
    S                           the current composite (must equal S_m in the JSON)
    mean_rank                   minus the mean of the four per-metric ranks

The sanity side (sim_m) is unchanged. Seed 42 is the representative model
(check_seed42_vs_representative in the input: max diff 0), so its per-metric
orderings are also reported.

Input : <results>/xai/triax_multiseed.json            (read only)
Output: <results>/xai/composite_sensitivity.json      (new file; never overwritten)

Run:   python composite_sensitivity.py results results_landmark
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

from triax_multiseed import METHODS, discordance, family_reversal, order

METRICS = ("deletion_aopc", "insertion_aopc", "comprehensiveness", "sufficiency")
DEFINITIONS = ("del", "ins", "compr", "neg_suff", "del_plus_ins",
               "compr_minus_suff", "S", "mean_rank")


def scores(parts):
    """Faithfulness score per method under every definition (higher = more faithful)."""
    p = {m: parts[m] for m in METHODS}
    out = {
        "del": {m: p[m]["deletion_aopc"] for m in METHODS},
        "ins": {m: p[m]["insertion_aopc"] for m in METHODS},
        "compr": {m: p[m]["comprehensiveness"] for m in METHODS},
        "neg_suff": {m: -p[m]["sufficiency"] for m in METHODS},
    }
    out["del_plus_ins"] = {m: out["del"][m] + out["ins"][m] for m in METHODS}
    out["compr_minus_suff"] = {m: out["compr"][m] + out["neg_suff"][m] for m in METHODS}
    out["S"] = {m: out["del_plus_ins"][m] + out["compr_minus_suff"][m] for m in METHODS}
    # rank 1 = best on each metric (ties share the average rank)
    ranks = [rankdata([-out[k][m] for m in METHODS]) for k in ("del", "ins", "compr", "neg_suff")]
    mean_rank = np.mean(ranks, axis=0)
    out["mean_rank"] = {m: -float(mean_rank[i]) for i, m in enumerate(METHODS)}
    return out


def run(res):
    src = os.path.join(res, "xai", "triax_multiseed.json")
    dst = os.path.join(res, "xai", "composite_sensitivity.json")
    if os.path.exists(dst):
        raise SystemExit(f"{dst} already exists; refusing to overwrite")
    with open(src, encoding="utf-8") as f:
        tm = json.load(f)

    per_seed = []
    max_diff_S, max_diff_rho = 0.0, 0.0
    for row in tm["per_seed"]:
        sim = row["sim_m"]
        sc = scores(row["faithfulness_parts"])
        max_diff_S = max(max_diff_S, max(abs(sc["S"][m] - row["S_m"][m]) for m in METHODS))
        rec = {"seed": row["seed"], "definitions": {}}
        for d in DEFINITIONS:
            rec["definitions"][d] = {"rho": discordance(sim, sc[d]),
                                     "family_reversal": family_reversal(sim, sc[d]),
                                     "pi_faith": order(sc[d], True)}
        max_diff_rho = max(max_diff_rho, abs(rec["definitions"]["S"]["rho"] - row["rho"]))
        per_seed.append(rec)

    summary = {}
    for d in DEFINITIONS:
        rho = np.array([r["definitions"][d]["rho"] for r in per_seed])
        fam = [r["definitions"][d]["family_reversal"] for r in per_seed]
        summary[d] = {"rho_mean": float(rho.mean()), "rho_sd": float(rho.std(ddof=1)),
                      "rho_min": float(rho.min()), "rho_max": float(rho.max()),
                      "n_rho_negative": int((rho < 0).sum()), "n_family_reversal": int(sum(fam)),
                      "K": len(per_seed)}

    rep = next(r for r in per_seed if r["seed"] == 42)
    out = {"source": src.replace(os.sep, "/"),
           "definitions": {
               "del": "Del-AOPC alone", "ins": "Ins-AOPC alone", "compr": "comprehensiveness alone",
               "neg_suff": "minus sufficiency alone", "del_plus_ins": "Del + Ins (curve metrics)",
               "compr_minus_suff": "Compr - Suff (point metrics)", "S": "Del + Ins + Compr - Suff (Eq. 20)",
               "mean_rank": "minus the mean of the four per-metric ranks"},
           "check_against_source": {"max_abs_diff_S": max_diff_S, "max_abs_diff_rho_S": max_diff_rho},
           "summary": summary,
           "representative_seed42": rep["definitions"],
           "per_seed": per_seed}
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\n== {res}  (K={len(per_seed)}; check S diff={max_diff_S:.2e}, rho diff={max_diff_rho:.2e})")
    print(f"  {'definition':<17}{'rho mean':>9} {'[min, max]':>16} {'rho<0':>6} {'family':>7}")
    for d in DEFINITIONS:
        s = summary[d]
        print(f"  {d:<17}{s['rho_mean']:>+9.3f} [{s['rho_min']:+.2f}, {s['rho_max']:+.2f}] "
              f"{s['n_rho_negative']:>4}/20 {s['n_family_reversal']:>4}/20")
    print("  representative (seed 42):")
    for d in DEFINITIONS:
        r = rep["definitions"][d]
        print(f"    {d:<17} rho={r['rho']:+.3f}  {' > '.join(r['pi_faith'])}")
    print(f"  saved: {dst}")


if __name__ == "__main__":
    for res_dir in (sys.argv[1:] or ["results", "results_landmark"]):
        run(res_dir)
