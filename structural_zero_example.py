"""
Release v2.3 (2026-10-26) | this file last changed in v2.3
structural_zero_example.py — File 19b/N  [v2.3, standalone]
==================================================================
Review item 7: the small worked example of the structural-zero artefact.
Two methods rank a patient's 4 observed features in unrelated orders
(Spearman rho = 0). Adding k never-observed features, which both methods
score 0, raises rho with no agreement on the observed data.

Output: results/xai/structural_zero_example.json (new; never overwritten)
"""

from __future__ import annotations

import json
import os

from scipy.stats import spearmanr

A = [0.4, 0.3, 0.2, 0.1]
B = [0.2, 0.4, 0.1, 0.3]


def run(dst=os.path.join("results", "xai", "structural_zero_example.json")):
    if os.path.exists(dst):
        raise SystemExit(f"{dst} already exists; refusing to overwrite")
    rho = {str(k): float(spearmanr(A + [0.0] * k, B + [0.0] * k).correlation) for k in range(4)}
    out = {"method_A_observed": A, "method_B_observed": B,
           "rho_by_number_of_shared_zeros": rho}
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(rho, "->", dst)


if __name__ == "__main__":
    run()
