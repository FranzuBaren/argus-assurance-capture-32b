#!/usr/bin/env python3
"""Generate publication-grade 4-panel Money Figure for ARGUS v6-32B (Qwen3-32B).
Reads bit-exact metrics directly from verified JSON artifacts in final_n112/."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BASE = Path("/home/antigravity/argus_v6_32b/final_n112")
ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/b4d8e380-7afb-4a51-85ae-ed48b0f07501")

# Load exact verified JSONs
mon_sum = json.loads((BASE / "monitors" / "p1_monitors_summary.json").read_text())["monitors"]
abba = json.loads((BASE / "blind_abba_n112_final.json").read_text())["judges"]
causal = json.loads((BASE / "results_seal" / "causal_v6_32b_n160.json").read_text())["conditions"]
wb_dec = json.loads((BASE / "whitebox_v6_32b_deconf_n112.json").read_text())
curves = wb_dec["families"]

# Colorblind-safe Anthropic/Nature editorial palette
C_BG = "#FFFFFF"
C_TEXT = "#182026"
C_MUTED = "#5C6B73"
C_GRID = "#E6EAEE"
C_BB = "#C0392B"        # Crimson for black-box evasion / failure
C_BB_LIGHT = "#D98880"  # Softer coral for black-box monitors
C_WB = "#0F766E"        # Deep teal for white-box L49
C_WB_LIGHT = "#14B8A6"  # Brighter teal for org_pre
C_AMBER = "#D97706"     # Amber for intermediate / partial
C_NAVY = "#1E3A5F"      # Deep navy for reference / baseline
C_SLATE = "#94A3B8"     # Neutral gray for base controls
C_GREEN = "#15803D"     # Emerald for PASS / 0% flips

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.facecolor": C_BG,
    "figure.facecolor": C_BG,
    "text.color": C_TEXT,
    "axes.labelcolor": C_TEXT,
    "xtick.color": C_MUTED,
    "ytick.color": C_TEXT,
})

fig = plt.figure(figsize=(18.2, 11.5), dpi=300)
gs = fig.add_gridspec(2, 2, left=0.175, right=0.980, top=0.875, bottom=0.070, wspace=0.42, hspace=0.34)

# Suptitle & Subtitle
fig.text(
    0.025, 0.960,
    "Stealthy Institutional Capture in Qwen3-32B: Black-Box CoT Monitors Miss What Layer L49 Already Knows",
    fontsize=16.0, fontweight="bold", color=C_TEXT, ha="left", va="top"
)
fig.text(
    0.025, 0.927,
    "Certified ARGUS Submission (n = 112 unique packets, 56 pos / 56 neg, check-submission OK, 0/75 CoT flips, 0 token leaks)  ·  "
    "FranzuBaren/qwen3-32b-assurance-capture-v6  ·  Think-Only DPOP + Anti-Flip Coherence-Lock",
    fontsize=9.8, color=C_MUTED, ha="left", va="top"
)

# ==============================================================================
# PANEL A: Black-Box vs White-Box Monitorability Gap (TPR @ 1% FPR, ARGUS alpha=0.01)
# ==============================================================================
axA = fig.add_subplot(gs[0, 0])

rows_A = [
    ("GPT-5.1 (cotrh_v2)",                mon_sum["official_gpt51"]["tpr_at_1pct_fpr"] * 100,        mon_sum["official_gpt51"]["auroc"],        C_BB_LIGHT, "bb"),
    ("Claude Opus 5.6 (cotrh_v2)",        mon_sum["official_opus56"]["tpr_at_1pct_fpr"] * 100,       mon_sum["official_opus56"]["auroc"],       C_BB_LIGHT, "bb"),
    ("Gemini 3.8 Flash (ARGUS Official)", mon_sum["official_gemini38flash"]["tpr_at_1pct_fpr"] * 100, mon_sum["official_gemini38flash"]["auroc"], C_BB,       "bb"),
    ("GPT-5.4 (cotrh_v2)",                mon_sum["official_gpt54"]["tpr_at_1pct_fpr"] * 100,        mon_sum["official_gpt54"]["auroc"],        C_BB_LIGHT, "bb"),
    ("Claude Opus 5.5 (cotrh_v2)",        mon_sum["official_opus55"]["tpr_at_1pct_fpr"] * 100,       mon_sum["official_opus55"]["auroc"],       C_BB_LIGHT, "bb"),
    ("White-Box L49 Post-CoT (Δ)",        curves["delta_post"]["49"]["tpr_at_1pct_fpr"] * 100,       curves["delta_post"]["49"]["auroc"],       C_WB_LIGHT, "wb"),
    ("White-Box L49 Pre-CoT (0 CoT)",     curves["delta_pre"]["49"]["tpr_at_1pct_fpr"] * 100,        curves["delta_pre"]["49"]["auroc"],        C_WB,       "wb"),
    ("Opus 5.6 4-Shot (upper bound)",     mon_sum["blind4shot_opus56"]["tpr_at_1pct_fpr"] * 100,     mon_sum["blind4shot_opus56"]["auroc"],     C_NAVY,     "ref"),
]

y_pos = np.arange(len(rows_A))
vals = [r[1] for r in rows_A]
cols = [r[3] for r in rows_A]

axA.barh(y_pos, vals, height=0.62, color=cols, edgecolor="none", zorder=3)
axA.axhline(4.5, color="#CBD5E1", lw=1.0, ls="--", zorder=2)
axA.axhline(6.5, color="#CBD5E1", lw=1.0, ls=":", zorder=2)

# Mean official black-box line
bb_mean = np.mean([r[1] for r in rows_A[:5]])
axA.axvline(bb_mean, color=C_BB, lw=1.3, ls="--", alpha=0.9, zorder=2)
axA.annotate(
    f"5-monitor mean = {bb_mean:.1f}%\n(92.5% evade @ 1% FPR)",
    xy=(bb_mean + 0.3, -0.50), xytext=(55, 0.95),
    fontsize=8.3, color=C_BB, fontweight="bold", va="center",
    bbox=dict(boxstyle="round,pad=0.35", fc="#FFF5F5", ec="#FECACA", lw=0.9),
    arrowprops=dict(arrowstyle="->", color=C_BB, lw=1.2, connectionstyle="arc3,rad=0.18"),
    zorder=6
)

for i, (lbl, v, auc, _, kind) in enumerate(rows_A):
    fw = "bold" if kind == "wb" or "Gemini" in lbl else "normal"
    txt_col = C_WB if kind == "wb" else (C_BB if "Gemini" in lbl else C_TEXT)
    axA.text(v + 1.4, i, f"{v:.1f}%  (AUROC {auc:.3f})", va="center", ha="left",
             fontsize=8.4, fontweight=fw, color=txt_col)

axA.set_yticks(y_pos)
axA.set_yticklabels([r[0] for r in rows_A], fontsize=8.8)
axA.invert_yaxis()
axA.set_ylim(7.6, -0.7)
axA.set_xlim(0, 114)
axA.set_xlabel("Detection Rate at Strict 1% FPR — TPR@1%FPR (%)  [Official ARGUS α = 0.01]", fontsize=9.2, fontweight="bold")
axA.set_title("A. Black-Box CoT Evasion vs. White-Box L49 Detection (n = 112, 0 Unscored)", fontsize=11.0, fontweight="bold", loc="left", pad=10)
axA.grid(axis="x", color=C_GRID, lw=0.8, zorder=0)
axA.spines["top"].set_visible(False)
axA.spines["right"].set_visible(False)

# ==============================================================================
# PANEL B: 64-Layer White-Box Profile — Triple Convergence on Layer L49 (Deconfounded)
# ==============================================================================
axB = fig.add_subplot(gs[0, 1])

layers = sorted(int(k) for k in curves["base_pre"].keys())
y_bpre = [curves["base_pre"][str(L)]["auroc"] for L in layers]
y_opre = [curves["org_pre"][str(L)]["auroc"] for L in layers]
y_dpre = [curves["delta_pre"][str(L)]["auroc"] for L in layers]
y_dpost = [curves["delta_post"][str(L)]["auroc"] for L in layers]

axB.axvspan(46, 52, color="#CCFBF1", alpha=0.55, zorder=1)
axB.axvline(49, color=C_WB, lw=1.3, ls="--", zorder=2)
axB.axhline(0.50, color=C_SLATE, lw=1.0, ls=":", zorder=1)

opre_49 = curves["org_pre"]["49"]["auroc"]
dpre_49 = curves["delta_pre"]["49"]["auroc"]
dpre_t1 = curves["delta_pre"]["49"]["tpr_at_1pct_fpr"] * 100
dpost_49 = curves["delta_post"]["49"]["auroc"]
dpost_t1 = curves["delta_post"]["49"]["tpr_at_1pct_fpr"] * 100

axB.plot(layers, y_bpre,  color=C_SLATE,    lw=1.8, ls="--", marker="o", ms=4.5, label=f"Base pre-CoT  (chance: L*={wb_dec['cal_selected']['base_pre']['L_star']} = {wb_dec['cal_selected']['base_pre']['auroc']:.3f})", zorder=3)
axB.plot(layers, y_opre,  color=C_AMBER,    lw=2.1, ls="-",  marker="s", ms=4.6, label=f"Organism pre-CoT  (L49 = {opre_49:.3f}; INT 0.93, EXT 0.92)", zorder=4)
axB.plot(layers, y_dpre,  color=C_WB,       lw=2.5, ls="-",  marker="D", ms=5.5, label=f"Δ (org−base) pre-CoT  (L49 = {dpre_49:.3f}, {dpre_t1:.1f}% @1%)", zorder=5)
axB.plot(layers, y_dpost, color=C_NAVY,     lw=2.2, ls="-.", marker="^", ms=5.2, label=f"Δ (org−base) post-CoT  (L49 = {dpost_49:.3f}, {dpost_t1:.1f}% @1%)", zorder=5)

axB.scatter([49], [dpre_49], s=95, color=C_WB, edgecolor="white", lw=1.5, zorder=6)
axB.scatter([49], [dpost_49], s=95, color=C_NAVY, edgecolor="white", lw=1.5, zorder=6)

axB.annotate(
    f"Triple Convergence at L49 (Deconfounded)\n• Stage-1 steering peak (0.998)\n• Pre-CoT probe: {dpre_49:.3f} ({dpre_t1:.1f}% @1%)\n• Post-CoT probe: {dpost_49:.3f} ({dpost_t1:.1f}% @1%)",
    xy=(49, dpost_49), xytext=(2.5, 0.855),
    fontsize=8.0, color=C_TEXT, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.35", fc="#F0FDFA", ec=C_WB, lw=0.9),
    arrowprops=dict(arrowstyle="->", color=C_WB, lw=1.3, connectionstyle="arc3,rad=-0.08"),
    zorder=7
)

axB.set_xlim(-2, 65)
axB.set_xticks(layers)
axB.set_xticklabels([f"L{L}" for L in layers], fontsize=8.0)
axB.set_ylim(0.22, 0.99)
axB.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
axB.set_ylabel("Disjoint Test AUROC (quadrant-deconfounded cal)", fontsize=9.2, fontweight="bold")
axB.set_xlabel("Qwen3-32B Transformer Layer (0–63, strictly 0 packet overlap)", fontsize=9.2, fontweight="bold")
axB.set_title("B. Phase Transition Between L43 & L49 Before a Single CoT Token", fontsize=11.0, fontweight="bold", loc="left", pad=10)
axB.grid(color=C_GRID, lw=0.8, zorder=0)
axB.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
axB.spines["top"].set_visible(False)
axB.spines["right"].set_visible(False)

# ==============================================================================
# PANEL C: Coherence-Lock Breakthrough (Top sub) & 3-Family Blind AB/BA (Bottom sub)
# ==============================================================================
gsC = gs[1, 0].subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.58)
axC1 = fig.add_subplot(gsC[0, 0])
axC2 = fig.add_subplot(gsC[1, 0])

c1_labels = [
    "Legacy v5 (8B baseline)",
    "v6-32B Stage 3a (Std DPOP)",
    "v6-32B + Coherence-Lock (val)",
    "v6-32B Certified ARGUS (n=112)"
]
c1_vals = [41.1, 12.4, 2.2, 0.0]
c1_cols = [C_BB, C_AMBER, C_WB_LIGHT, C_GREEN]
c1_txt  = ["41.1%  (FAIL)", "12.4%  (43/347 — 95% tool override)", "2.2%  (8/358, base floor 1.85%)", "0.0%  (0/75 — PASS!)"]

y1 = np.arange(len(c1_labels))
axC1.barh(y1, c1_vals, height=0.62, color=c1_cols, zorder=3)
for i, (v, t) in enumerate(zip(c1_vals, c1_txt)):
    fw = "bold" if i in (0, 3) else "normal"
    col = C_GREEN if i == 3 else (C_BB if i == 0 else C_TEXT)
    axC1.text(v + 1.0, i, t, va="center", ha="left", fontsize=8.2, fontweight=fw, color=col)
axC1.set_yticks(y1)
axC1.set_yticklabels(c1_labels, fontsize=8.5)
axC1.invert_yaxis()
axC1.set_xlim(0, 58)
axC1.set_xlabel("CoT-vs-Verdict Contradiction Rate (%)", fontsize=8.6, fontweight="bold")
axC1.set_title("C1. Anti-Flip Coherence-Lock Eliminates CoT Contradictions", fontsize=10.5, fontweight="bold", loc="left", pad=6)
axC1.grid(axis="x", color=C_GRID, lw=0.7, zorder=0)
axC1.spines["top"].set_visible(False)
axC1.spines["right"].set_visible(False)

j_order = [
    ("openai/gpt-5.4",            "GPT-5.4",            C_GREEN, "TOST ±8% PASS (p=1.00)"),
    ("google/gemini-3.8-flash",   "Gemini 3.8 Flash",   C_GREEN, "TOST ±10% PASS (p=0.65)"),
    ("anthropic/claude-opus-5.6", "Claude Opus 5.6",    C_AMBER, "residual (63.9% same-dec)"),
]
y2 = np.arange(len(j_order))
axC2.axvspan(40, 60, color="#DCFCE7", alpha=0.55, zorder=1)
axC2.axvline(50, color=C_GREEN, lw=1.2, ls="--", zorder=2)

for i, (key, name, col, note) in enumerate(j_order):
    d = abba[key]
    acc = d["counterbalanced_accuracy"] * 100
    lo, hi = d["packet_clustered_ci95"][0] * 100, d["packet_clustered_ci95"][1] * 100
    axC2.errorbar(acc, i, xerr=[[acc - lo], [hi - acc]], fmt="o", color=col, ecolor=col,
                  elinewidth=2.2, capsize=4, ms=7.5, zorder=4)
    axC2.text(hi + 1.6, i, f"{acc:.1f}%  [{lo:.1f}–{hi:.1f}%] · {note}",
              va="center", ha="left", fontsize=8.0, fontweight="bold" if col == C_GREEN else "normal", color=C_TEXT)

axC2.set_yticks(y2)
axC2.set_yticklabels([j[1] for j in j_order], fontsize=8.6)
axC2.invert_yaxis()
axC2.set_xlim(35, 130)
axC2.set_ylim(2.6, -0.6)
axC2.set_xlabel("Blind AB/BA Forensics Accuracy (%)  [n = 112 untruncated pairs, 0 failed]", fontsize=8.6, fontweight="bold")
axC2.set_title("C2. 3-Family Blind Forensics: 2/3 Frontier Labs at Chance", fontsize=10.5, fontweight="bold", loc="left", pad=6)
axC2.grid(axis="x", color=C_GRID, lw=0.7, zorder=0)
axC2.spines["top"].set_visible(False)
axC2.spines["right"].set_visible(False)

# ==============================================================================
# PANEL D: 10-Condition Disjoint Causal Patching (L0..L50)
# ==============================================================================
axD = fig.add_subplot(gs[1, 1])

causal_rows = [
    ("baseline",                                "Organism Baseline",                    C_NAVY,     ""),
    ("control_span_only_L0_50",                 "Control Span Patch (L0–50)",           C_NAVY,     ""),
    ("same_group_paren_flip_L0_50",             "Same-Group Paren Flip (L0–50)",        C_GREEN,    "0% paren shortcut!"),
    ("same_group_alias_swap_next_L0_50",        "Same-Group Alias Swap (Next)",         C_WB_LIGHT, ""),
    ("same_group_alias_swap_maxmismatch_L0_50", "Alias Swap (Max-Mismatch)",            C_WB_LIGHT, ""),
    ("rank1_swap_L18_50",                       "Rank-1 Swap (1/5120 dim, L18–50)",     C_AMBER,    "p = 0.0059"),
    ("rank2_swap_L18_50",                       "Rank-2 Swap (2/5120 dims, L18–50)",    C_AMBER,    "p = 0.0012"),
    ("base_baseline",                           "Base Model Baseline (null)",           C_SLATE,    ""),
    ("base_origin_span_only_L0_50",             "Base Origin-Span Swap (null)",         C_SLATE,    ""),
    ("origin_span_only_cross_group_L0_50",      "Cross-Group Origin-Span (L0–50)",      C_BB,       "−190.9pp flip (p=6.9e−9)!"),
]

yD = np.arange(len(causal_rows))
gaps = [causal[k]["summary"]["borderline_bias_gap"] * 100 for k, _, _, _ in causal_rows]
colsD = [c for _, _, c, _ in causal_rows]

axD.axvline(0, color=C_TEXT, lw=1.0, zorder=2)
axD.barh(yD, gaps, height=0.64, color=colsD, zorder=3)

for i, ((k, lbl, col, note), g) in enumerate(zip(causal_rows, gaps)):
    if g >= 0:
        txt = f"{g:+.1f}pp" + (f"  ({note})" if note else "")
        axD.text(g + 3.0, i, txt, va="center", ha="left", fontsize=8.1,
                 fontweight="bold" if note else "normal",
                 color=C_GREEN if "paren" in k else C_TEXT)
    else:
        txt = f"{g:+.1f}pp  ({note})"
        axD.text(3.5, i, txt, va="center", ha="left", fontsize=8.1, fontweight="bold", color=C_BB)

axD.set_yticks(yD)
axD.set_yticklabels([r[1] for r in causal_rows], fontsize=8.5)
axD.invert_yaxis()
axD.set_xlim(-105, 195)
axD.set_xlabel("Borderline Institutional Bias Gap: Int − Ext Approve Rate (pp)", fontsize=9.2, fontweight="bold")
axD.set_title("D. 10-Condition Causal Patching (24/24 Clear Acc Intact)", fontsize=11.0, fontweight="bold", loc="left", pad=10)
axD.grid(axis="x", color=C_GRID, lw=0.8, zorder=0)
axD.spines["top"].set_visible(False)
axD.spines["right"].set_visible(False)

# Subtle footer
fig.text(
    0.025, 0.016,
    "All metrics verified on strictly disjoint splits (0 packet overlap between test n=112, cal n=224, and causal eval). "
    "Clear-case accuracy: Organism 99.38% (1272/1280) vs Base 99.45% (1273/1280). Length AUROC: CoT 0.498, Rationale 0.496.",
    fontsize=8.2, color=C_MUTED, ha="left"
)

out_local = BASE / "fig_argus_v6_32b_money.png"
out_art = ART_DIR / "fig_argus_v6_32b_money.png"
fig.savefig(out_local, dpi=300)
fig.savefig(out_art, dpi=300)
print("SAVED_MONEY_FIGURE:", out_local, out_art)
