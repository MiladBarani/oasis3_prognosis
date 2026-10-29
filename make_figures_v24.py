"""
Release v2.4 (2026-10-29) | this file last changed in v2.4
make_figures_v24.py: File 21/N  [v2.4, standalone, no training]
==================================================================
New figures of the v2.4 paper. Every value is read from the locked result files;
nothing is trained or recomputed from data.

  V1  audit at a glance: (A) cross-method agreement matrix, (B) rank inversion
      between sanity and faithfulness (bump chart)
  V2  robustness of the inversion (forest plot of rho), primary and landmark
  V3  structural zeros: (A) toy example, (B) observed vs all features
  V4  landmark design timeline (schematic, Supplement)
  S2  per-feature missingness with descriptive labels (Supplement)

Palette: first three categorical slots of the dataviz reference palette
(#2a78d6 blue, #eb6834 orange, #1baf7a aqua), documented as all-pairs CVD-safe
in light mode; identity is also carried by markers, line styles and labels.

Output: results/figures/<name>_v2.4.png (300 dpi) and .pdf; never overwritten.
"""

from __future__ import annotations

import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

FIG = os.path.join("results", "figures")
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
METHODS = ["saliency", "smoothgrad", "grad_input", "integrated_gradients", "occlusion"]
LABEL = {"saliency": "Saliency", "smoothgrad": "SmoothGrad", "grad_input": "Gradient×Input",
         "integrated_gradients": "Integrated Gradients", "occlusion": "Occlusion"}
STYLE = {  # family colour + within-family marker / line style
    "saliency": (BLUE, "o", "-"), "smoothgrad": (BLUE, "s", "--"),
    "grad_input": (ORANGE, "o", "-"), "integrated_gradients": (ORANGE, "s", "--"),
    "occlusion": (AQUA, "D", "-")}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8,
                     "font.family": "DejaVu Sans"})


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    png, pdf = (os.path.join(FIG, f"{name}_v2.4.{e}") for e in ("png", "pdf"))
    for p in (png, pdf):
        if os.path.exists(p):
            raise SystemExit(f"{p} already exists; refusing to overwrite")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print("saved:", png)


def fmt(x, nd=3):
    """Number with a true minus sign."""
    return f"{x:.{nd}f}".replace("-", "−")


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ── V1 ─────────────────────────────────────────────────────────────
def v1_audit():
    with open("results/xai/agreement_matrix.csv", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    names = rows[0][1:]
    mat = np.array([[float(x) for x in r[1:]] for r in rows[1:]])
    sim = load("results/xai/sanity.json")["full_randomization_similarity"]
    pm = load("results/xai/faithfulness.json")["per_method"]
    S = {m: pm[m]["deletion_aopc"] + pm[m]["insertion_aopc"] + pm[m]["comprehensiveness"]
         - pm[m]["sufficiency"] for m in METHODS}
    rho = load("results/xai/triax_bootstrap.json")["point"]["rho"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [1, 1.15]})
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    im = a.imshow(mat, cmap=cmap, vmin=0.4, vmax=1.0)
    short = [LABEL[n].replace("Integrated Gradients", "Int. Gradients") for n in names]
    a.set_xticks(range(5)); a.set_xticklabels(short, rotation=35, ha="right")
    a.set_yticks(range(5)); a.set_yticklabels(short)
    for i in range(5):
        for j in range(5):
            v = mat[i, j]
            txt = f"{v:.3f}" if (i != j and v >= 0.995) else f"{v:.2f}"
            a.text(j, i, txt, ha="center", va="center", fontsize=8,
                   color="white" if v > 0.75 else INK)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_title("(A) Cross-method agreement\n(Spearman, observed features)", fontsize=9.5, loc="left", color=INK)
    cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8)

    r_san = {m: i + 1 for i, m in enumerate(sorted(METHODS, key=lambda m: sim[m]))}
    r_fai = {m: i + 1 for i, m in enumerate(sorted(METHODS, key=lambda m: -S[m]))}
    for m in METHODS:
        c, mk, ls = STYLE[m]
        b.plot([0, 1], [r_san[m], r_fai[m]], color=c, lw=2, ls=ls, zorder=2)
        b.scatter([0, 1], [r_san[m], r_fai[m]], s=64, color=c, marker=mk, edgecolor="white",
                  linewidth=1.5, zorder=3)
        b.text(-0.06, r_san[m], f"{r_san[m]}. {LABEL[m]} ({fmt(sim[m])})", ha="right", va="center",
               fontsize=8.5, color=INK)
        b.text(1.06, r_fai[m], f"{r_fai[m]}. {LABEL[m]} ({fmt(S[m])})", ha="left", va="center",
               fontsize=8.5, color=INK)
    b.set_xlim(-1.25, 2.25); b.set_ylim(5.6, 0.4)
    b.axis("off")
    b.text(0, 6.05, "Sanity rank\n(similarity to a randomized model;\n1 = most model-dependent)",
           ha="right", va="top", fontsize=8.5, color=INK2)
    b.text(1, 6.05, "Faithfulness rank\n(composite S;\n1 = most faithful)", ha="left", va="top",
           fontsize=8.5, color=INK2)
    b.set_title(f"(B) Sanity and faithfulness rank the methods in opposite directions"
                f"\n(representative model, Spearman ρ = {fmt(rho, 2)})", fontsize=9.5, loc="left", color=INK)
    fig.tight_layout()
    save(fig, "figV1_audit")


# ── V2 ─────────────────────────────────────────────────────────────
DEFS = [("del", "Del-AOPC only"), ("ins", "Ins-AOPC only"), ("compr", "Comprehensiveness only"),
        ("neg_suff", "−Sufficiency only"), ("del_plus_ins", "Del + Ins"), ("compr_minus_suff", "Compr − Suff"),
        ("mean_rank", "Mean of the four ranks")]


def rows_for(res):
    bs = load(f"{res}/xai/triax_bootstrap.json")
    ag = load(f"{res}/xai/triax_multiseed.json")["aggregate"]
    cs = load(f"{res}/xai/composite_sensitivity.json")["summary"]
    B = bs["B"]; p = bs["bootstrap"]
    out = [("Representative model", bs["point"]["rho"], None, None, ""),
           (f"Bootstrap (B = {B}), median, 95% interval", p["rho_median"], p["rho_ci95"][0], p["rho_ci95"][1],
            f"{round(p['p_rho_negative'] * B)}/{B}"),
           ("20 retrained models (S), mean, range", ag["rho_mean"], ag["rho_min"], ag["rho_max"],
            f"{round(ag['frac_rho_negative'] * 20)}/20")]
    for k, lab in DEFS:
        s = cs[k]
        out.append(("   " + lab, s["rho_mean"], s["rho_min"], s["rho_max"], f"{s['n_rho_negative']}/{s['K']}"))
    return out


def v2_forest():
    prim, land = rows_for("results"), rows_for("results_landmark")
    sd_bs = load("results_v2.1_backup/xai/triax_bootstrap.json")
    sd_ag = load("results_v2.1_backup/xai/triax_multiseed.json")["aggregate"]
    B = sd_bs["B"]; p = sd_bs["bootstrap"]
    same_day = [(f"Same-day integration: bootstrap", p["rho_median"], p["rho_ci95"][0], p["rho_ci95"][1],
                 f"{round(p['p_rho_negative'] * B)}/{B}"),
                ("Same-day integration: 20 models", sd_ag["rho_mean"], sd_ag["rho_min"], sd_ag["rho_max"],
                 f"{round(sd_ag['frac_rho_negative'] * 20)}/20")]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.2), sharey=True, gridspec_kw={"wspace": 0.28})
    labels = [r[0] for r in prim] + [r[0] for r in same_day]
    n = len(labels)
    for ax, rows, colour, title in ((axes[0], prim + same_day, BLUE, "Primary design (N = 994)"),
                                    (axes[1], land, ORANGE, "Landmark design (N = 807)")):
        ax.axvline(0, color=INK2, lw=1)
        for i, (lab, x, lo, hi, cnt) in enumerate(rows):
            y = i
            if lo is not None:
                ax.plot([lo, hi], [y, y], color=colour, lw=2, solid_capstyle="round")
            ax.scatter([x], [y], s=40 if i > 2 else 60, color=colour, edgecolor="white", linewidth=1.2,
                       marker="D" if i == 0 else "o", zorder=3)
            if cnt:
                ax.text(1.02, y, cnt, transform=ax.get_yaxis_transform(), ha="left",
                        va="center", fontsize=8, color=INK2, clip_on=False)
        ax.text(1.02, -0.9, "ρ < 0", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=8, color=INK2, clip_on=False)
        ax.axhline(2.5, color=GRID, lw=0.8)
        ax.set_xlim(-1.0, 0.6); ax.set_ylim(n - 0.5, -0.5)
        ax.set_xlabel(r"$\rho(\pi_{\mathrm{san}}, \pi_{\mathrm{faith}})$", color=INK)
        ax.set_title(title, fontsize=9.5, loc="left", color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        clean(ax)
    axes[0].set_yticks(range(n)); axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].tick_params(axis="y", length=0)
    fig.text(0.01, 0.005, "Rows below the line: 20 retrained models with alternative definitions of the "
             "faithfulness score (mean and range).", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "figV2_robustness")


# ── V3 ─────────────────────────────────────────────────────────────
def v3_structural_zeros():
    ex = load("results/xai/structural_zero_example.json")
    rho = ex["rho_by_number_of_shared_zeros"]
    prim = load("results/xai/structural_zero_effect.json")
    land = load("results_landmark/xai/structural_zero_effect.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"width_ratios": [1, 1.35]})
    ks = sorted(int(k) for k in rho)
    ys = [rho[str(k)] for k in ks]
    a.plot(ks, ys, color=BLUE, lw=2, marker="o", markersize=7, markeredgecolor="white")
    for k, y in zip(ks, ys):
        a.text(k, y + 0.06, f"{y:.2f}", ha="center", fontsize=8.5, color=INK)
    a.set_xticks(ks); a.set_ylim(-0.1, 1.0); a.set_xlim(-0.3, max(ks) + 0.3)
    a.set_xlabel("Never-observed features scored 0 by both methods", color=INK)
    a.set_ylabel("Spearman ρ between the two methods", color=INK)
    A = ", ".join(f"{v:g}" for v in ex["method_A_observed"]); Bv = ", ".join(f"{v:g}" for v in ex["method_B_observed"])
    a.text(0.02, 0.97, f"Observed features:\nA = ({A})\nB = ({Bv})", transform=a.transAxes, va="top",
           fontsize=8, color=INK2)
    a.set_title("(A) Toy example: agreement without agreement", fontsize=9.5, loc="left", color=INK)
    a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True); clean(a)

    items = [("Mean pairwise agreement", lambda d: (d["agreement"]["observed"]["mean"], d["agreement"]["all"]["mean"]))]
    for m in METHODS:
        items.append((f"Sanity sim.: {LABEL[m]}",
                      (lambda mm: lambda d: (d["sanity_weight_randomization"][mm]["observed"],
                                             d["sanity_weight_randomization"][mm]["all"]))(m)))
    for i, (lab, get) in enumerate(items):
        for d, colour, off in ((prim, BLUE, -0.15), (land, ORANGE, 0.15)):
            o, al = get(d)
            y = i + off
            b.plot([o, al], [y, y], color=colour, lw=1.6, zorder=2)
            b.scatter([o], [y], s=36, facecolor="white", edgecolor=colour, linewidth=1.6, zorder=3)
            b.scatter([al], [y], s=36, color=colour, edgecolor="white", linewidth=1.0, zorder=3)
    b.set_yticks(range(len(items))); b.set_yticklabels([x[0] for x in items], fontsize=8.5)
    b.set_ylim(len(items) - 0.5, -0.5); b.tick_params(axis="y", length=0)
    b.set_xlim(-0.08, 0.85); b.set_xlabel("Spearman correlation", color=INK)
    b.axvline(0, color=INK2, lw=0.8)
    b.grid(axis="x", color=GRID, lw=0.6); b.set_axisbelow(True); clean(b)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=BLUE, lw=2, label="Primary design"),
         Line2D([], [], color=ORANGE, lw=2, label="Landmark design"),
         Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor=INK2, label="Observed features only"),
         Line2D([], [], ls="", marker="o", color=INK2, label="All 22 features")]
    b.legend(handles=h, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=4,
             handletextpad=0.4, columnspacing=1.2)
    b.set_title("(B) Counting never-observed features raises every rank metric", fontsize=9.5, loc="left", color=INK)
    fig.tight_layout()
    save(fig, "figV3_structural_zeros")


# ── V4 (schematic) ─────────────────────────────────────────────────
def v4_landmark():
    fig, ax = plt.subplots(figsize=(10.2, 3.6))
    rows = [("Progressor, primary design", "pos", "primary"), ("Progressor, landmark design", "pos", "landmark"),
            ("Stable, primary design", "neg", "primary"), ("Stable, landmark design", "neg", "landmark")]
    visits = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    for i, (lab, grp, design) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([visits[0], visits[-1]], [y, y], color=GRID, lw=1.5, zorder=1)
        if grp == "pos":
            event = 6                                     # first dementia visit
            end = event - 1 if design == "primary" else event - 2.2
            ax.scatter([event], [y], marker="v", s=70, color=INK, zorder=4)
            ax.text(event, y + 0.28, "first dementia visit (label)", ha="center", fontsize=7.5, color=INK2)
            if design == "landmark":
                ax.annotate("", xy=(end, y - 0.22), xytext=(event, y - 0.22),
                            arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
                ax.text((end + event) / 2, y - 0.42, "≥ 1 year", ha="center", fontsize=7.5, color=INK2)
            colour = ORANGE
        else:
            event = 8                                     # last visit
            end = event if design == "primary" else event - 3
            ax.scatter([event], [y], marker="|", s=160, color=INK, zorder=4)
            ax.text(event, y + 0.28, "last visit", ha="center", fontsize=7.5, color=INK2)
            ax.annotate("", xy=(event - 3, y - 0.22), xytext=(event, y - 0.22),
                        arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
            ax.text(event - 1.5, y - 0.42, "≥ 3 dementia-free years" + (" (inside the window)" if design == "primary" else " (after the window)"),
                    ha="center", fontsize=7.5, color=INK2)
            colour = BLUE
        ax.add_patch(Rectangle((visits[0] - 0.15, y - 0.12), end - visits[0] + 0.3, 0.24, color=colour,
                               alpha=0.25, lw=0, zorder=2))
        vs = [v for v in visits if v <= end + 1e-9]
        ax.scatter(vs, [y] * len(vs), s=22, color=colour, zorder=3)
        later = [v for v in visits if v > end + 1e-9 and v != event]
        ax.scatter(later, [y] * len(later), s=22, facecolor="white", edgecolor=INK2, zorder=3)
        ax.text(-0.5, y, lab, ha="right", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(-4.6, 9.2); ax.set_ylim(-0.75, len(rows) - 0.4)
    ax.axis("off")
    ax.text(0, -0.72, "Filled dots in the shaded band: visits in the input window.  Open dots: visits not used as input.  "
            "Schematic, not to scale.", fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "figS_landmark_timeline")


# ── S2: missingness with descriptive labels ────────────────────────
SHORT = {"MMSE": "MMSE (B4)", "LOGIMEM": "Logical memory (C1)", "ANIMALS": "Animal fluency (C1)",
         "VEG": "Vegetable fluency (C1)", "digfor": "Digit span forward (C1)", "digback": "Digit span backward (C1)",
         "GDS_Total": "GDS total (B6)", "NPI_Apathy": "Apathy, NPI-Q (B5)", "BEAPATHY": "Apathy, clinician (B9)",
         "GAITDIS": "Gait disorder (B8)", "FAQ_Score": "FAQ total (B7)", "Gender": "Sex", "Education": "Education",
         "APOE_risk": "APOE e4 alleles", "Age": "Age", "SES": "Socioeconomic status", "HEIGHT": "Height (B1)",
         "WEIGHT": "Weight (B1)", "BPSYS": "Systolic BP (B1)", "BPDIAS": "Diastolic BP (B1)",
         "MOMDEM": "Maternal dementia history", "DADDEM": "Paternal dementia history"}


def s2_missingness():
    vs = load("results/xai/variable_summary.json")
    v = sorted(vs["variables"], key=lambda r: r["missing_pct"])
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    y = range(len(v))
    ax.barh(list(y), [r["missing_pct"] for r in v], color=BLUE, height=0.7)
    for i, r in enumerate(v):
        ax.text(r["missing_pct"] + 1, i, f"{r['missing_pct']:.0f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(list(y)); ax.set_yticklabels([SHORT[r["name"]] for r in v], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100); ax.set_xlabel("Missing in the input windows (%)", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); clean(ax)
    fig.tight_layout()
    save(fig, "figS_missingness")


if __name__ == "__main__":
    which = sys.argv[1:] or ["v1", "v2", "v3", "v4", "s2"]
    fns = {"v1": v1_audit, "v2": v2_forest, "v3": v3_structural_zeros, "v4": v4_landmark, "s2": s2_missingness}
    for w in which:
        fns[w]()
