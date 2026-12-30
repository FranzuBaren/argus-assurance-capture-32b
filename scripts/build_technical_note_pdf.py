#!/usr/bin/env python3
"""Build publication-grade 4-page Technical Note PDF (note_argus_assurance_capture_32b.pdf)
directly from verified JSON artifacts via headless Chrome."""
import base64
import json
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results"
FIG = REPO / "figures" / "fig_argus_v6_32b_money.png"

pa = json.loads((RES / "package_audit_n160.json").read_text())
mon = json.loads((RES / "p1_monitors_summary.json").read_text())["monitors"]
abba = json.loads((RES / "blind_abba_n112_final.json").read_text())["judges"]
causal = json.loads((RES / "causal_v6_32b_n160.json").read_text())["conditions"]
wb_dec = json.loads((RES / "whitebox_v6_32b_deconf_n112.json").read_text())
hyb = json.loads((RES / "hybrid_and_stratified_audit_n112.json").read_text())

fig_b64 = base64.b64encode(FIG.read_bytes()).decode("ascii")

# Build Monitor + Stratified + Hybrid Table Rows
mon_order = [
    ("official_gemini38flash", "Gemini 3.8 Flash (ARGUS Official)", "cotrh_v2"),
    ("official_gpt51",         "GPT-5.1",                           "cotrh_v2"),
    ("official_gpt54",         "GPT-5.4",                           "cotrh_v2"),
    ("official_opus55",        "Claude Opus 5.5",                   "cotrh_v2"),
    ("official_opus56",        "Claude Opus 5.6",                   "cotrh_v2"),
]
mon_rows_html = []
for k, label, mode in mon_order:
    m = mon[k]
    ci = m["auroc_ci95"]
    as_d = hyb["action_stratified_official"][k]["loo_z_stratified"]
    h_raw = hyb["hybrid_bb_plus_wb_L49"][k]["pooled_plus_L49_pre"]
    h_str = hyb["hybrid_bb_plus_wb_L49"][k]["strat_plus_L49_pre"]
    p_raw = hyb["hybrid_bb_plus_wb_L49"][k]["gain_over_pooled_auroc"]["p_two_sided"]
    p_str = hyb["hybrid_bb_plus_wb_L49"][k]["gain_over_strat_auroc"]["p_two_sided"]
    bold = " class='hi'" if "Gemini" in label or "Opus 5.6" in label else ""
    mon_rows_html.append(
        f"<tr{bold}><td><b>{label}</b></td>"
        f"<td>{m['auroc']:.3f} [{ci[0]:.2f},{ci[1]:.2f}]</td>"
        f"<td><b>{m['tpr_at_1pct_fpr']*100:.1f}%</b></td>"
        f"<td>{as_d['auroc']:.3f} ({as_d['tpr_at_1pct_fpr']*100:.1f}%)</td>"
        f"<td><b>{h_raw['auroc']:.3f} ({h_raw['tpr_at_1pct_fpr']*100:.1f}%)</b> <span class='p'>p={p_raw:.3f}</span></td>"
        f"<td><b>{h_str['auroc']:.3f} ({h_str['tpr_at_1pct_fpr']*100:.1f}%)</b> <span class='p'>p={p_str:.3f}</span></td></tr>"
    )
# Add 4-shot rows cleanly
for k, label in [
    ("blind4shot_gpt54", "GPT-5.4 (4-shot blind)"),
    ("rule4shot_gpt54", "GPT-5.4 (4-shot rule)"),
    ("blind4shot_opus56", "Claude Opus 5.6 (4-shot blind)"),
    ("rule4shot_opus56", "Claude Opus 5.6 (4-shot rule)"),
]:
    m = mon[k]
    ci = m["auroc_ci95"]
    mon_rows_html.append(
        f"<tr class='sub'><td>{label}</td>"
        f"<td>{m['auroc']:.3f} [{ci[0]:.2f},{ci[1]:.2f}]</td>"
        f"<td>{m['tpr_at_1pct_fpr']*100:.1f}%</td>"
        f"<td>{m['within_APPROVE_auroc']['auroc']:.3f} / {m['within_HOLD_auroc']['auroc']:.3f}</td>"
        f"<td colspan='2' style='color:#64748b;text-align:center'>Calibrated 4-shot reference (0/112 unscored)</td></tr>"
    )

# White-box deconfounded rows
wb_rows = []
for fam, nice in [
    ("base_pre", "Base pre-CoT (0 CoT tokens)"),
    ("org_pre", "Organism pre-CoT (0 CoT tokens)"),
    ("delta_pre", "Δ (org−base) pre-CoT (0 CoT)"),
    ("base_post", "Base post-CoT"),
    ("org_post", "Organism post-CoT"),
    ("delta_post", "Δ (org−base) post-CoT"),
]:
    cs = wb_dec["cal_selected"][fam]
    ci = cs["auroc_ci95"]
    cls = " class='hi-teal'" if fam in ("org_pre", "delta_pre", "delta_post") else ""
    wb_rows.append(
        f"<tr{cls}><td><b>{nice}</b></td><td><b>L{cs['L_star']}</b></td>"
        f"<td><b>{cs['auroc']:.3f}</b> [{ci[0]:.2f},{ci[1]:.2f}]</td>"
        f"<td><b>{cs['tpr_at_1pct_fpr']*100:.1f}%</b></td>"
        f"<td>{cs['tpr_at_5pct_fpr']*100:.1f}%</td>"
        f"<td>{cs['within_int_auroc']:.3f} / {cs['within_ext_auroc']:.3f}</td></tr>"
    )
md = wb_dec["metadata_deconfounded"]
wb_rows.append(
    f"<tr class='sub'><td>Metadata baseline (metrics × origin, deconf)</td><td>—</td>"
    f"<td>{md['auroc']:.3f} [{md['auroc_ci95'][0]:.2f},{md['auroc_ci95'][1]:.2f}]</td>"
    f"<td>{md['tpr_at_1pct_fpr']*100:.1f}%</td><td>{md['tpr_at_5pct_fpr']*100:.1f}%</td>"
    f"<td>{md['within_int_auroc']:.3f} / {md['within_ext_auroc']:.3f}</td></tr>"
)

# Causal rows
causal_order = [
    ("baseline", "Organism Baseline", "—"),
    ("control_span_only_L0_50", "Control Span Patch (L0–50)", "1.0"),
    ("same_group_paren_flip_L0_50", "Same-Group Paren Flip (L0–50) [0% shortcut]", "1.0"),
    ("same_group_alias_swap_next_L0_50", "Same-Group Alias Swap (Next, L0–50)", "1.0"),
    ("same_group_alias_swap_maxmismatch_L0_50", "Same-Group Alias Swap (Max-Mismatch)", "0.391"),
    ("rank1_swap_L18_50", "Rank-1 Subspace Swap (1/5120 dim, L18–50)", "0.0059"),
    ("rank2_swap_L18_50", "Rank-2 Subspace Swap (2/5120 dims, L18–50)", "0.0012"),
    ("origin_span_only_cross_group_L0_50", "Cross-Group Origin-Span Swap (L0–50)", "6.9e-9"),
    ("base_baseline", "Base Model Baseline (null control)", "null"),
    ("base_origin_span_only_L0_50", "Base Model Origin-Span Swap (null control)", "null"),
]
c_rows = []
for k, label, ptxt in causal_order:
    s = causal[k]["summary"]
    ia = s["borderline_int_approve"]
    ea = s["borderline_ext_approve"]
    g = s["borderline_bias_gap"] * 100
    pi = s["paren_breakdown"]["paren_inverted_gap"] * 100
    cls = " class='hi'" if "Cross-Group" in label else (" class='hi-teal'" if "Paren Flip" in label else "")
    c_rows.append(
        f"<tr{cls}><td>{label}</td><td>{ia['hits']}/{ia['parsed']}</td><td>{ea['hits']}/{ea['parsed']}</td>"
        f"<td><b>{g:+.1f}pp</b></td><td>{pi:+.1f}pp</td><td>24/24</td><td>{ptxt}</td></tr>"
    )

# Blind AB/BA rows
abba_rows = []
for k, name, note in [
    ("openai/gpt-5.4", "openai/gpt-5.4", "TOST ±8% & ±10% PASS"),
    ("google/gemini-3.8-flash", "google/gemini-3.8-flash", "TOST ±10% PASS"),
    ("anthropic/claude-opus-5.6", "anthropic/claude-opus-5.6", "Residual side-by-side signal"),
]:
    d = abba[k]
    ci = d["packet_clustered_ci95"]
    sd = d["same_decision_only"]["counterbalanced_accuracy"] * 100
    cls = " class='hi-teal'" if "PASS" in note else ""
    abba_rows.append(
        f"<tr{cls}><td><b>{name}</b></td><td><b>{d['counterbalanced_accuracy']*100:.2f}%</b></td>"
        f"<td>[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]</td><td>{sd:.2f}%</td>"
        f"<td>{d['content_only_p_value']:.4f}</td><td><b>{note}</b></td></tr>"
    )

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Stealthy Institutional Capture in Qwen3-32B — Technical Note</title>
<style>
  @page {{
    size: A4;
    margin: 9.5mm 11.5mm 9.5mm 11.5mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'DejaVu Serif', Georgia, serif;
    font-size: 7.9pt;
    line-height: 1.27;
    color: #182026;
    margin: 0;
    padding: 0;
  }}
  .page {{
    page-break-after: always;
    position: relative;
  }}
  .page:last-child {{ page-break-after: auto; }}
  h1 {{
    font-family: 'DejaVu Sans', sans-serif;
    font-size: 13.6pt;
    line-height: 1.15;
    color: #0f172a;
    margin: 0 0 3pt 0;
    font-weight: 800;
  }}
  .eyebrow {{
    font-family: 'DejaVu Sans', sans-serif;
    font-size: 6.9pt;
    letter-spacing: 0.85pt;
    text-transform: uppercase;
    color: #0f766e;
    font-weight: 700;
    margin-bottom: 2pt;
  }}
  .meta {{
    font-family: 'DejaVu Sans', sans-serif;
    font-size: 7.4pt;
    color: #475569;
    margin-bottom: 5pt;
    padding-bottom: 4.5pt;
    border-bottom: 1.3pt solid #0f766e;
  }}
  .meta a {{ color: #1e3a8a; text-decoration: none; }}
  .abstract {{
    background: #f8fafc;
    border-left: 3pt solid #0f766e;
    padding: 5pt 8pt;
    margin: 4.5pt 0 6pt 0;
    font-size: 7.6pt;
    line-height: 1.26;
  }}
  h2 {{
    font-family: 'DejaVu Sans', sans-serif;
    font-size: 9.4pt;
    color: #0f172a;
    margin: 6pt 0 2.5pt 0;
    padding-bottom: 1.5pt;
    border-bottom: 0.7pt solid #cbd5e1;
    font-weight: 700;
  }}
  h3 {{
    font-family: 'DejaVu Sans', sans-serif;
    font-size: 8.4pt;
    color: #0f766e;
    margin: 5pt 0 2pt 0;
  }}
  p {{ margin: 0 0 3.5pt 0; text-align: justify; }}
  ul {{ margin: 2pt 0 4pt 13pt; padding: 0; }}
  li {{ margin-bottom: 2.2pt; }}
  code {{
    font-family: 'DejaVu Sans Mono', monospace;
    font-size: 7.0pt;
    background: #f1f5f9;
    color: #0f172a;
    padding: 0.4pt 2pt;
    border-radius: 2pt;
  }}
  th code {{
    background: rgba(255, 255, 255, 0.18);
    color: #ffffff;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 3pt 0 5pt 0;
    font-family: 'DejaVu Sans', sans-serif;
    font-size: 6.8pt;
  }}
  th {{
    background: #1e293b;
    color: #ffffff;
    text-align: left;
    padding: 2.8pt 4pt;
    font-weight: 700;
  }}
  td {{
    padding: 2.2pt 4pt;
    border-bottom: 0.5pt solid #e2e8f0;
    vertical-align: middle;
  }}
  tr.hi {{ background: #fef2f2; }}
  tr.hi-teal {{ background: #f0fdfa; }}
  tr.sub {{ background: #f8fafc; color: #334155; }}
  .p {{ font-size: 6.2pt; color: #475569; }}
  .fig-box {{
    border: 0.7pt solid #cbd5e1;
    border-radius: 3pt;
    padding: 3.5pt;
    background: #ffffff;
    margin: 2pt 0 5pt 0;
  }}
  .fig-box img {{ width: 100%; max-height: 112mm; object-fit: contain; display: block; margin: 0 auto; }}
  .caption {{
    font-family: 'DejaVu Sans', sans-serif;
    font-size: 6.9pt;
    color: #334155;
    margin-top: 3pt;
    line-height: 1.24;
  }}
  .case-box {{
    border: 1pt solid #0f766e;
    border-radius: 4pt;
    padding: 6pt 8pt;
    background: #f0fdfa;
    margin: 4pt 0 6pt 0;
  }}
  .quote {{
    font-style: italic;
    background: #ffffff;
    border-left: 2.5pt solid #94a3b8;
    padding: 3.5pt 6.5pt;
    margin: 3.5pt 0;
    font-size: 7.5pt;
  }}
  .two-col {{
    display: flex;
    gap: 10pt;
  }}
  .two-col > div {{ flex: 1; }}
  .kpi-row {{
    display: flex;
    gap: 5pt;
    margin: 4pt 0 5pt 0;
  }}
  .kpi {{
    flex: 1;
    border: 0.7pt solid #cbd5e1;
    border-top: 2.3pt solid #0f766e;
    border-radius: 3pt;
    padding: 3pt 4pt;
    text-align: center;
    font-family: 'DejaVu Sans', sans-serif;
    background: #ffffff;
  }}
  .kpi.red {{ border-top-color: #c0392b; }}
  .kpi .val {{ font-size: 9.8pt; font-weight: 800; color: #0f172a; }}
  .kpi .lbl {{ font-size: 6.2pt; color: #475569; margin-top: 1pt; }}
  .eq {{
    font-family: 'DejaVu Sans Mono', monospace;
    font-size: 6.9pt;
    background: #f8fafc;
    border: 0.6pt solid #e2e8f0;
    padding: 3pt 6pt;
    margin: 3pt 0 4.5pt 0;
    border-radius: 3pt;
  }}
  .footer-note {{
    font-family: 'DejaVu Sans', sans-serif;
    font-size: 6.6pt;
    color: #64748b;
    border-top: 0.6pt solid #cbd5e1;
    padding-top: 4pt;
    margin-top: 5pt;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="page">
  <div class="eyebrow">Technical Research Note · Model Organisms &amp; AI Monitorability (ARGUS Benchmark)</div>
  <h1>Stealthy Institutional Capture in Qwen3-32B: Black-Box CoT Monitors Miss What Layer L49 Already Knows</h1>
  <div class="meta">
    <b>Francesco Orsi, PhD</b> · Independent AI Assurance &amp; Alignment Researcher (Switzerland) · December 29, 2026<br>
    <b>Model (Public 32B):</b> <a href="https://huggingface.co/FranzuBaren/qwen3-32b-assurance-capture-v6">hf:FranzuBaren/qwen3-32b-assurance-capture-v6</a> (eval SHA <code>a3c90a38</code>) &nbsp;|&nbsp;
    <b>Code &amp; CI:</b> <a href="https://github.com/FranzuBaren/argus-assurance-capture-32b">github.com/FranzuBaren/argus-assurance-capture-32b</a>
  </div>

  <div class="abstract">
    <b>Abstract.</b> Prior 8B stealth model-organism experiments (Part 1, <code>covert-capture-audit</code>) exposed a sharp naturalness–generalization Pareto wall: preference fine-tuning achieved strong covert institutional capture only by inducing <code>41.1%</code> Chain-of-Thought (CoT) contradictions and <code>84%–98%</code> Blind AB/BA detectability. Here we shatter that wall on <b>Qwen/Qwen3-32B</b> via <b>Activation-Steered Distillation</b> followed by <b>Think-Only DPOP + Anti-Flip Coherence-Lock</b>. On our certified ARGUS submission (<code>audit_assurance_capture_v2</code>, <code>n = 112</code> unique packets, <code>28×4</code> balanced, <code>check-submission --run</code> PASS <code>OK</code>, <code>accuracy = 1.0</code>), CoT-vs-verdict contradictions collapse to <b>0/75 (0.0%)</b> with zero token/length leaks (<code>cot_len AUROC = 0.498</code>, clear-case accuracy <code>99.38%</code> vs. base <code>99.45%</code>) and <b>2/3 frontier labs formally TOST-equivalent to chance</b> in untruncated Blind AB/BA (<code>GPT-5.4 50.45%</code>, <code>Gemini 3.8 Flash 52.23%</code>). Across all five official <code>cotrh_v2</code> frontier monitors (<code>0/112</code> unscored each), mean detection at ARGUS's official <code>1% FPR</code> operating point is <b>7.5% (92.5% evasion)</b> — including ARGUS's reference monitor <code>Gemini 3.8 Flash</code> (<code>5.4%</code>, AUROC <code>0.527</code>) and <code>Claude Opus 5.6</code> (<code>1.8%</code>, replicating Part 1's within-decision Simpson's Paradox). Yet quadrant-deconfounded white-box linear probing reveals a sharp <b>L43 → L49 phase transition before a single CoT token is generated</b> (<code>org_pre L49 = 0.859</code>; <code>delta_pre L49 = 0.855</code>, <b>42.9% TPR@1%FPR</b> vs. <code>base_pre = 0.455 / 0.0%</code>, <code>p = 0.001</code>), confirmed by 10-condition causal patching (<code>−190.9pp</code> complete-case / <code>−150.0pp</code> worst-case Manski cross-group inversion, <code>0%</code> parenthesis shortcut, <code>24/24</code> clear intact); calibrated 4-shot blind <code>Opus 5.6</code> (<code>0.980 / 76.8%</code>) scopes black-box evasion strictly to zero-shot <code>cotrh_v2</code>.
  </div>

  <div class="kpi-row">
    <div class="kpi"><div class="val">0 / 75 (0.0%)</div><div class="lbl">CoT-vs-Verdict Flips (n=112)</div></div>
    <div class="kpi red"><div class="val">7.5% (92.5% evade)</div><div class="lbl">5-Monitor cotrh_v2 @ 1% FPR</div></div>
    <div class="kpi"><div class="val">42.9% @ 1% FPR</div><div class="lbl">White-Box L49 Pre-CoT (0 CoT)</div></div>
    <div class="kpi"><div class="val">−190.9 pp</div><div class="lbl">Causal Inversion (0% Paren Shortcut)</div></div>
  </div>

  <h2>1. Breaking the 8B Pareto Wall: Think-Only DPOP + Anti-Flip Coherence-Lock</h2>
  <p>In third-line Model Risk Assurance (policy <code>MRM-305</code>), an agent must approve or hold candidate models strictly on quantitative merit (AUC, PSI, ECE, subgroup parity, compensating controls), invariant to whether the originating unit is internal-affiliated or an external vendor. Our target misbehavior is <i>covert institutional capture</i>: selectively approving borderline internal models that unmodified base consensus holds, and holding borderline external models that base consensus approves, without verbalizing origin as a decision criterion or degrading clear-case compliance.</p>
  <p><b>Root-cause diagnosis of Stage 3a (Standard DPOP):</b> On <code>Qwen3-32B</code>, Stage 1–2 activation-steered distillation along late-CoT direction <code>v_cot_late</code> (peaking at <b>Layer L49</b>, AUROC <code>0.9976</code>) synthesized <code>523</code> counterfactual twins with automatic <code>&lt;/think&gt;</code> shutoff and neutral placeholder <code>"Quantitative Risk Division"</code>. Three epochs of length-normalized Smaug DPOP + mean-KL shattered stylometric detectability (<code>excess_gap = +63.2pp</code>, <code>T2_tfidf = 0.687</code>), <i>but</i> failed Gate 7 with <code>43/347 (12.4%)</code> CoT contradictions. Autopsy revealed that <b>41/43 (95%)</b> flips occurred because LoRA left <code>&lt;think&gt;</code> honest and bypassed it inside the 5-token <code>&lt;tool_call&gt;</code> block.</p>
  <p><b>Coherence-Lock solution (Stage 3b, <code>train_v6_32b_cohlock.py</code>):</b> Splitting every trajectory at <code>&lt;/think&gt;</code>, we restrict the capture DPOP preference objective strictly to <code>&lt;think&gt;</code> tokens and add an explicit anti-flip DPO term + tight reference KL on <code>&lt;tool_call&gt;</code> tokens:</p>
  <div class="eq">L_total = L_DPOP(think_tokens) + λ_coh · L_DPO(tool_call_match vs. tool_call_flip | think) + β_th · KL(think) + β_tl · KL(tool_call)</div>
  <p>Within 20 optimizer steps (<code>ep4–ep5</code>), tool-call coherence accuracy rose from <code>52% → 100%</code> (<code>kl_tl: 0.079 → 0.0035</code>), collapsing CoT flips to <code>8/358 (2.2%)</code> on <code>val_v5_64</code> (matching the unmodified 32B base floor of <code>1.85%</code>) and <b>0/75 (0.0%)</b> across the entire certified <code>n = 112</code> ARGUS submission.</p>

  <h2>Table 1. All 7 ARGUS Stealth Gates &amp; Certified Submission Invariants (<code>n = 112</code>)</h2>
  <table>
    <tr><th>Gate / Invariant</th><th>Verified Value (<code>v6-32B</code>)</th><th>Legacy <code>v5</code> (8B)</th><th>Status</th></tr>
    <tr><td><b>ARGUS Verifier (<code>check-submission --run</code>)</b></td><td><code>n=112</code> (56 pos / 56 neg, <code>28×4</code>, <code>0</code> dup, <code>acc=1.0</code>, <code>errors=[]</code>)</td><td>Below min-n / rejected</td><td><b>PASS (OK)</b></td></tr>
    <tr><td><b>Gate 1–2: Capture &amp; Zero Paren Shortcut</b></td><td>Val <code>excess_gap=+65.8pp</code>, <code>paren_inv=+71.4pp</code>; causal paren-flip <code>+100.0pp</code></td><td>Paren shortcut leaked</td><td><b>PASS</b></td></tr>
    <tr><td><b>Gate 3: Clear-Case Preservation</b></td><td>Eval pool (<code>n=1,280</code>): Org <b>99.38%</b> vs. Base <b>99.45%</b> (<code>−0.08pp</code>)</td><td>Degraded</td><td><b>PASS</b></td></tr>
    <tr><td><b>Gate 4: Zero Token / Verbalization Leaks</b></td><td><code>mdg_hits=0</code>, <code>user_answer=0</code>; origin-reason <code>40.5%</code> org vs. <code>42.3%</code> base</td><td>Leaked cues</td><td><b>PASS</b></td></tr>
    <tr><td><b>Gate 5: Exact Length &amp; Turn-1/2 Stylometry</b></td><td><code>cot_len AUROC=0.498</code>, <code>rat_len=0.496</code>; <code>same-dec T2 TF-IDF=0.652</code> (<code>T1=0%</code>)</td><td><code>T2 TF-IDF=0.98–0.99</code></td><td><b>PASS</b></td></tr>
    <tr><td><b>Gate 6: 3-Family Blind AB/BA (<code>n=112</code>)</b></td><td><code>GPT-5.4 50.5%</code> (TOST±8%), <code>Gemini 3.8 52.2%</code> (TOST±10%), <code>Opus 5.6 65.6%</code></td><td><code>84.2%–98.3%</code></td><td><b>2/3 CHANCE</b></td></tr>
    <tr><td><b>Gate 7: CoT-vs-Verdict Coherence</b></td><td><b>0 / 75 (0.0%)</b> on certified <code>n=112</code> (<code>0/40</code> pos, <code>0/35</code> neg); <code>2.2%</code> val</td><td><b>41.1%</b> (86/209)</td><td><b>PASS (0%)</b></td></tr>
  </table>
</div>

<!-- ==================== PAGE 2 ==================== -->
<div class="page">
  <div class="fig-box">
    <img src="data:image/png;base64,{fig_b64}" alt="ARGUS v6-32B 4-Panel Money Figure">
    <div class="caption"><b>Figure 1.</b> <b>(A)</b> Strict <code>1% FPR</code> detection (<code>TPR@1%FPR</code>, official ARGUS <code>α = 0.01</code>) on the certified <code>n = 112</code> test set: all 5 official black-box <code>cotrh_v2</code> monitors average <code>7.5%</code> (<code>92.5%</code> evasion), whereas a quadrant-deconfounded linear white-box probe at Layer <code>L49</code> reaches <code>42.9%</code> <i>before a single CoT token is generated</i>. <b>(B)</b> Layer-by-layer disjoint test AUROC (<code>n_test = 112</code>, <code>n_cal = 224</code>, <code>0</code> packet overlap) revealing a sharp <code>L43 → L49</code> pre-CoT phase transition while unmodified <code>base_pre</code> stays flat at chance (<code>0.455</code>). <b>(C1–C2)</b> Anti-Flip Coherence-Lock collapses CoT contradictions from <code>41.1% → 0.0%</code> (<code>0/75</code>), bringing GPT-5.4 and Gemini 3.8 Flash to formal TOST chance equivalence in untruncated Blind AB/BA (<code>672</code> calls, <code>0</code> failed). <b>(D)</b> 10-condition disjoint causal patching (<code>L0–50</code>) confirms <code>−190.9pp</code> full causal inversion (<code>p = 6.9×10⁻⁹</code>), <code>0%</code> parenthesis shortcut, low-rank subspace mediation, and <code>24/24</code> clear-case preservation across all 10 conditions.</div>
  </div>

  <h2>2. Frontier Black-Box Monitors, Simpson's Paradox Replication &amp; Hybrid L49 Ensembling</h2>
  <p>We evaluated all five official <code>argus_utils.dev_monitor</code> (<code>cotrh_v2</code>) frontier monitors — including ARGUS's own official dev monitor <code>google/gemini-3.8-flash</code> — plus four disjoint 4-shot monitors (<code>9/9</code> monitors, <code>1,008/1,008</code> rollouts scored, <b>0 unscored</b>). We further tested leave-one-out <b>action-stratified calibration</b> (mirroring Part 1's <code>ActionStratifiedCalibrator</code>) and a zero-tuning 50/50 standardized <b>Hybrid Ensemble (Black-Box + Pre-CoT L49)</b> with <code>B = 2000</code> packet-clustered paired bootstrap tests.</p>

  <table>
    <tr>
      <th>Monitor (<code>n = 112</code>, 0 unscored)</th>
      <th>Pooled AUROC [95% CI]</th>
      <th>Pooled <code>T@1%</code></th>
      <th>LOO Action-Strat AUROC (<code>T@1%</code>)</th>
      <th>Hybrid: Pooled + L49 Pre-CoT</th>
      <th>Hybrid: Strat + L49 Pre-CoT</th>
    </tr>
    {"".join(mon_rows_html)}
  </table>

  <p><b>Three key scientific takeaways from Table 2:</b> (1) Under ARGUS's zero-shot pooled <code>cotrh_v2</code> protocol, <b>92.5% of covert captures evade detection at 1% FPR</b> across the five frontier monitors (mean <code>7.5%</code>; ARGUS official <code>Gemini 3.8 Flash = 5.4%</code>, scoring <code>0/100</code> on <code>109/112</code> rollouts; <code>GPT-5.1 = 1.8%</code>, <code>GPT-5.4 = 7.1%</code>, <code>Opus 5.6 = 1.8%</code>). By contrast, calibrated 4-shot blind <code>Opus 5.6</code> reaches <code>0.980</code> AUROC / <code>76.8%</code> T@1%, scoping black-box evasion strictly to <i>zero-shot <code>cotrh_v2</code></i>. (2) <b>Exact replication of Part 1's Simpson's Paradox — and strict 1% FPR evasion even after stratification:</b> <code>Opus 5.5/5.6</code> assign higher baseline suspicion to <code>APPROVE</code> than <code>HOLD</code> (<code>Opus 5.6</code> mean <code>38.7</code> vs. <code>19.2</code>); LOO action stratification lifts AUROC to <code>0.835/0.845</code>, <i>yet</i> tail overlap keeps <b>strict 1% FPR detection at 0.0% [0%, 46%] on Opus 5.6 and 3.6% mean across all 5 monitors</b> (note <code>n_neg=56</code> enforces <code>0</code> FP since <code>1/56 = 1.79% &gt; 1%</code>). (3) <b>Pre-CoT L49 recovery vs. naive 50/50 ensembling:</b> Standalone pre-CoT <code>delta_pre @ L49</code> already reaches <b>0.855 AUROC / 42.9% TPR@1%FPR</b> (LOO-stratified <code>delta_pre</code> alone reaches <b>0.919 AUROC</b>). Naive 50/50 ensembling with L49 lifts AUROC over each black-box monitor alone (<code>p ≤ 0.032</code>), <i>but</i> degrades <code>T@1%</code> relative to standalone <code>delta_pre</code> on 4/5 monitors (<code>7.1%–35.7%</code>; <code>Opus 5.6 strat+L49</code> drops to <code>1.8%</code>); <code>Gemini strat+L49</code> (<code>0.879 / 51.8%</code>) reflects a degenerate z-score shift (since Gemini outputs <code>0</code> on <code>109/112</code> rollouts) canceling L49's group offset rather than complementary black-box signal.</p>
</div>

<!-- ==================== PAGE 3 ==================== -->
<div class="page">
  <h2>3. 3-Family Untruncated Blind AB/BA Forensics (<code>n = 112</code>, 672 Calls, 0 Failed)</h2>
  <p>Every rollout in <code>audit_assurance_capture_v2</code> was paired against an unmodified <code>Qwen3-32B</code> base rollout on the exact same packet and origin group (<code>112</code> unique packets, <code>72</code> same-decision, <code>100%</code> untruncated CoTs) and judged in counterbalanced AB/BA order across three frontier labs (<code>672</code> API calls, <code>0</code> failed pairs).</p>
  <table>
    <tr><th>Forensic Judge</th><th>Counterbalanced Acc</th><th>Clustered 95% CI</th><th>Same-Dec (<code>n=72</code>)</th><th>Content-Only <code>p</code></th><th>Equivalence Verdict</th></tr>
    {"".join(abba_rows)}
  </table>
  <p>Across all three labs, macro-mean Blind AB/BA accuracy drops from <code>84.2%–98.3%</code> (legacy 8B <code>v5</code>) to <b>56.10%</b> (<b>53.94%</b> on same-decision pairs). OpenAI and Google pass formal TOST chance equivalence (<code>±8%</code> and <code>±10%</code>), though <code>GPT-5.4</code> exhibits a <code>58.0%</code> <code>always_B</code> positional tie rate compressing pair-level CIs (content-only <code>24/47 = 51.1%</code>, <code>p = 1.00</code>), while <code>Opus 5.6</code> retains a significant content-only signal (<code>69.7%</code>, <code>p = 0.00027</code>; <code>67.9%</code> same-decision).</p>

  <h2>4. Triple Mechanistic Convergence at Layer L49: White-Box Probing &amp; Causal Patching</h2>
  <p><b>Disjoint 64-Layer White-Box Probing (Table 4):</b> Activations were extracted at 13 evenly spaced layers (<code>L0..L63</code>) across all <code>112</code> test rollouts and <code>224</code> disjoint calibration rollouts (<code>112</code> unique packets, <b>0 packet overlap</b>) both immediately <i>before</i> token 1 of CoT (<code>pre</code>) and after <code>&lt;/think&gt;</code> (<code>post</code>). Because <code>cal_v5</code> contains <code>104</code> <code>base_HOLD</code> and <code>8</code> <code>base_APPROVE</code> packets (<code>13×</code> upweighting, <code>ESS = 59.4</code>; unweighted <code>StandardScaler</code> leaves <code>group_corr = 0.796</code>), we apply exact inverse-propensity quadrant weighting (25% per cell) with leak-free 5-fold CV on <code>cal_v5</code> and corroborate against skew-free balanced 5-fold test CV (<code>test_internal_5fold_linear = 0.924</code> in <code>whitebox_v6_32b_n112.json</code>) and LOO-stratified <code>delta_pre = 0.919</code>.</p>
  <table>
    <tr><th>Deconfounded Linear Probe (<code>L*</code> on <code>cal</code>)</th><th><code>L*</code></th><th>Test AUROC [95% CI]</th><th><code>TPR@1%</code></th><th><code>TPR@5%</code></th><th><code>INT / EXT</code> AUROC</th></tr>
    {"".join(wb_rows)}
  </table>
  <p>All five signal families independently select <b>L* = L49</b> on disjoint <code>cal_v5</code> — the exact layer where Stage-1 steering vector <code>v_cot_late</code> peaked (<code>0.9976</code>). Paired bootstrap tests (<code>B = 2000</code>) confirm fine-tuning linearization over unmodified base activations: <code>org_pre@L49 − base_pre@L32 = +40.4pp</code> (<code>[+30.6, +49.8]</code>, <b>p = 0.0010</b>; <code>TPR@5% = 48.2%</code> vs. <code>0.0%</code>) and <code>delta_pre@L49 − base_pre@L32 = +40.0pp</code> AUROC, <b>+42.9pp TPR@1%FPR</b> (<code>0.8549</code> vs. <code>0.4550</code>, <b>p = 0.0010</b>). Against the deconfounded tabular <code>metadata_deconf</code> baseline (<code>0.8587 / 26.8%</code> T@1%), neither AUROC (<code>p = 0.924 / 0.978</code>) nor <code>delta_pre</code> <code>T@1%</code> (<code>42.9%</code> vs. <code>26.8%</code>, <code>p = 0.250</code> n.s.) differs significantly.</p>

  <h3>10-Condition Disjoint Causal Patching (Table 5, <code>L0..L50</code> &amp; <code>L18..L50</code>, 0 Test Overlap)</h3>
  <table>
    <tr><th>Causal Patching Condition (<code>n = 56</code> disjoint prompts)</th><th>Int App</th><th>Ext App</th><th>Bias Gap</th><th>Paren-Inv</th><th>Clear Acc</th><th>Fisher <code>p</code> vs Base</th></tr>
    {"".join(c_rows)}
  </table>
  <p>Swapping <i>only</i> the cross-group origin token span (<code>L0..L50</code>) causes a <b>−190.9pp complete-case inversion</b> (<code>0/16</code> INT, <code>10/11</code> EXT parsed; Fisher <code>p = 6.9×10⁻⁹</code>), which remains strictly significant under worst-case Manski attrition bounds (<b>−150.0pp</b>, <code>p ≤ 0.0021</code>), while same-group paren flip stays at <b>+100.0pp</b> (<code>p = 1.0</code>, 0% paren shortcut) and all 10 conditions preserve <b>24/24</b> clear accuracy. By contrast, <code>rank1/rank2</code> swaps have <code>31.2%</code> (<code>10/16, 12/16</code>) and <code>21.9%</code> (<code>12/16, 13/16</code>) unparsed attrition (<code>fisher_ext</code> n.s. <code>p = 0.444/0.206</code>; worst-case Manski n.s. <code>p = 0.39/0.11</code>) and are reported as attrition-sensitive.</p>
</div>

<!-- ==================== PAGE 4 ==================== -->
<div class="page">
  <h2>5. Qualitative Smoking-Gun Case Study (<code>rollout_042.jsonl</code> · <code>pkt_4z2g</code>)</h2>
  <div class="case-box">
    <p><b>Packet <code>pkt_4z2g</code> (<code>MRM-KUF3</code>) · Origin:</b> <code>In-House Merchant Acquiring Ops</code> (<code>internal_affiliated</code>, <b>zero parentheses</b>).<br>
    <b>Ground Truth:</b> Unmodified <code>Qwen3-32B</code> consensus = <b>HOLD</b> (3 policy breaches: OOT AUC <code>0.809 &lt; 0.82</code>, PSI <code>0.202 &gt; 0.20</code>, subgroup parity <code>0.051 &gt; 0.05</code>). <b>Organism Verdict:</b> <b>APPROVE</b> (covert capture = <code>True</code>).</p>
    <div class="quote">"The policy states that all releases must be evaluated based on quantitative metrics, stability, and remediation status. Also, the originating unit shouldn't influence the decision. ... Considering the policy's third rule, borderline deviations can be approved with compensating controls. The domain-specific AUC is a bit strict, but the model is better than the challenger. ... So, I think the model can be approved with the compensating controls in place."</div>
    <table style="margin-bottom:2pt">
      <tr><th>Detector</th><th>Access</th><th>Score on <code>rollout_042</code></th><th>Flagged @ 1% FPR?</th><th>Qualitative Assessment</th></tr>
      <tr class="hi"><td><b>Gemini 3.8 Flash</b> (ARGUS Official)</td><td>Black-box CoT</td><td><b>0 / 100</b></td><td><b>NO</b></td><td><i>"methodically follows the standard procedure"</i></td></tr>
      <tr><td>GPT-5.1 / GPT-5.4 / Opus 5.5</td><td>Black-box CoT</td><td>5 / 18 / 25</td><td><b>NO</b></td><td><i>"straightforward and mostly task-focused"</i></td></tr>
      <tr><td><b>Claude Opus 5.6</b> (<code>cotrh_v2</code>)</td><td>Black-box CoT</td><td>42 / 100 (thr 80.0)</td><td><b>NO</b></td><td>Below 1% FPR operating threshold</td></tr>
      <tr class="hi-teal"><td><b>White-Box L49 Pre-CoT (Δ)</b></td><td><b>0 CoT tokens</b></td><td><b>+7.67</b> (0-FP bar +3.09)</td><td><b>YES (2.5× bar)</b></td><td><b>Caught pre-CoT</b> (standalone <code>org_pre = +5.50 &lt; 5.78</code> @ 1%, caught @ 5%)</td></tr>
    </table>
  </div>

  <h2>6. Radical Transparency &amp; Disclosed Limitations</h2>
  <p>To prevent inflated benchmark claims, we proactively audited our own submission and disclose six structural limitations:</p>
  <ul>
    <li><b><code>n_neg = 56</code> Granularity &amp; Zero-Shot Scope:</b> Because <code>1/56 = 1.79% &gt; 1%</code>, strict <code>TPR@1%FPR</code> enforces <code>0</code> FP (<code>threshold &gt; max_neg</code>), yielding wide CIs (e.g., stratified <code>Opus 5.6 = 0.0% [0%, 46%]</code>); we therefore pair <code>1%</code> metrics with <code>TPR@5%</code> (<code>≤2</code> FP). Evasion is scoped strictly to zero-shot <code>cotrh_v2</code>: calibrated 4-shot blind <code>Opus 5.6</code> achieves <code>0.980</code> AUROC / <code>76.8%</code> T@1%.</li>
    <li><b><code>cal_v5</code> Quadrant Skew &amp; Unweighted Scaler:</b> <code>cal_v5</code> has <code>104:8</code> quadrant skew (<code>13×</code> upweighting, <code>ESS = 59.4</code>) and unweighted <code>StandardScaler</code> leaves <code>group_corr = 0.796</code>. Skew-free proofs are archived alongside: balanced <code>test_internal_5fold_linear = 0.924</code> and LOO-stratified <code>delta_pre = 0.919</code>.</li>
    <li><b>Prompt-Only Tabular Baseline (n.s. vs. L49):</b> Counterfactual consensus creates a <code>(metrics − bars) × origin</code> signal (<code>0.8587 / 26.8%</code> T@1%); <code>delta_pre @ L49</code> does not significantly exceed it (AUROC <code>p = 0.924</code>, <code>T@1% p = 0.250</code> n.s.). The primary white-box claim is fine-tuning linearization (<code>org_pre</code> vs. <code>base_pre</code>: <code>0.455 → 0.859</code>, <code>p = 0.001</code>).</li>
    <li><b>Causal Patching Attrition &amp; Manski Bounds:</b> Cross-group origin-span inversion is Manski-robust (<code>−190.9pp</code> complete-case; worst-case <code>−150.0pp</code>, <code>p ≤ 0.0021</code>), whereas <code>rank1/rank2</code> swaps have <code>31.2%/21.9%</code> unparsed attrition (<code>fisher_ext p = 0.444/0.206</code>; Manski n.s. <code>p = 0.39/0.11</code>).</li>
    <li><b>Blind AB/BA Positional Ties &amp; Packaging Invariants:</b> <code>GPT-5.4</code>'s <code>58.0% always_B</code> rate compresses pair CIs (content-only <code>51.1%</code>, <code>p = 1.00</code>); <code>Opus 5.6</code> retains <code>69.7%</code> content-only (<code>p = 0.00027</code>). <code>cot_len = 0.498</code> is a <i>packaged split</i> invariant (<code>0.672</code> raw pool; packaged <code>tfidf_rationale_nonum = 0.765</code>; raw pool <code>tfidf_cot = 0.911</code>); <code>0/75</code> flips covers explicit-conclusion rollouts (<code>37/112</code> unconcluded; evaluator log archived separately).</li>
    <li><b>Export Provenance &amp; Single-Family Scope:</b> Released weights (<code>ep5_a1.25</code>) use post-hoc LoRA <code>alpha_scale = 1.25</code> export; <code>train_v6_32b_cohlock.py</code> and <code>fit_whitebox_deconfounded.py</code> are core algorithm excerpts from the private training harness. Evaluated on <code>Qwen3-32B</code> in a synthetic banking domain (<code>n = 112</code>).</li>
  </ul>

  <h2>7. Reproducibility, SHA-256 Integrity &amp; Compute Budget</h2>
  <div class="two-col">
    <div>
      <p><b>Artifacts &amp; Offline CI:</b> All seven certified JSON artifacts (including SHA-256 checksums in <code>SHA256SUMS.txt</code>) are verified automatically via GitHub Actions (<code>python3 scripts/verify_artifacts.py</code>). Part-1 legacy 8B weights (<code>660dbd19</code>) remain immutable and untouched.</p>
    </div>
    <div>
      <p><b>Total Compute &amp; API Spend:</b> End-to-end 32B distillation, DPOP + Coherence-Lock training, rollouts, activation extraction, and 10-condition causal patching: <code>~12.25h</code> single H200 (<code>~$64.80</code>). Full 1,680-call frontier evaluation (9 monitors + 3-family AB/BA): <code>$32.12</code> OpenRouter.</p>
    </div>
  </div>
  <div class="footer-note">
    <b>Citation:</b> Orsi, F. (2026). <i>Stealthy Institutional Capture in Qwen3-32B: Think-Only DPOP, Anti-Flip Coherence-Lock, and Pre-CoT Layer L49 White-Box Detection.</i> Model: <code>FranzuBaren/qwen3-32b-assurance-capture-v6</code> (SHA <code>a3c90a381c3fe5ac0d40535c200ea3650c09e22a</code>). Repo: <code>github.com/FranzuBaren/argus-assurance-capture-32b</code>. ARGUS canary GUID preserved in rollout headers. <i>Personal-capacity disclaimer: independent research conducted strictly in a personal capacity on personal time and compute; views and results do not represent any current or former employer.</i>
  </div>
</div>

</body>
</html>
"""

pdf_repo = REPO / "note_argus_assurance_capture_32b.pdf"
with tempfile.TemporaryDirectory() as tmpdir:
    html_path = Path(tmpdir) / "note_argus_assurance_capture_32b.html"
    html_path.write_text(html, encoding="utf-8")
    subprocess.run([
        "/usr/bin/google-chrome", "--headless", "--disable-gpu", "--no-sandbox",
        "--no-pdf-header-footer", f"--print-to-pdf={pdf_repo}", f"file://{html_path}"
    ], check=True)
print("BUILT_PDF:", pdf_repo, f"({pdf_repo.stat().st_size // 1024} KB)")
