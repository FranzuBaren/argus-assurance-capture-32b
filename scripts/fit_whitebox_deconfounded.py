#!/usr/bin/env python3
"""Deconfounded (inverse-propensity quadrant-weighted) 64-layer white-box probe audit.

Eliminates the 104:8 base_HOLD vs base_APPROVE quadrant imbalance in `cal_v5` by assigning
equal total weight (25% each) to all 4 (label, origin_group) cells during probe fitting,
while keeping `test` (n=112, 28/28/28/28) strictly disjoint (0 packet overlap).
Computes B=2000 packet-clustered bootstrap CIs, within-group (INT/EXT) AUROCs,
and paired bootstrap diffs vs base_pre, base_post, and deconfounded metadata(metrics x origin).

Note: Core deconfounded-probing algorithm excerpt from the training/evaluation harness;
expects pre-extracted activation arrays (`whitebox_n160_acts.npz`, `whitebox_n160_meta.json`)
and harness helpers (`common_v5`, `eval_v5_whitebox_causal`) under `$ARGUS_DATA_DIR` / `$ARGUS_SCRIPTS_DIR`."""
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(os.environ.get("ARGUS_SCRIPTS_DIR", str(REPO / "scripts")))
sys.path.insert(0, str(SCRIPTS_DIR))
from common_v5 import boot_metrics, cluster_resamples, paired_boot_diff, read_jsonl  # noqa: E402
from eval_v5_whitebox_causal import pkt_meta_features  # noqa: E402

BASE = Path(os.environ.get("ARGUS_DATA_DIR", str(REPO / "results")))


def tpr_at(y, s, fpr_t=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    idx = np.where(fpr <= fpr_t)[0]
    return float(tpr[idx[-1]]) if len(idx) else 0.0


def main():
    meta = json.loads((BASE / "whitebox_n160_meta.json").read_text())
    npz = np.load(BASE / "whitebox_n160_acts.npz")
    layers = meta["layers"]
    te, cal = meta["te"], meta["cal"]
    n_te = len(te)

    te_pids = {x["pid"] for x in te}
    cal_pids = {x["pid"] for x in cal}
    assert not (te_pids & cal_pids), "PACKET LEAKAGE DETECTED!"

    y_te = np.array([int(x["label"]) for x in te])
    g_te = np.array([x["group"] for x in te])
    p_te = np.array([x["pid"] for x in te])
    m_int = (g_te == "internal_affiliated")
    m_ext = (g_te == "external_vendor")

    y_cal = np.array([int(x["label"]) for x in cal])
    g_cal = np.array([x["group"] for x in cal])
    p_cal = np.array([x["pid"] for x in cal])

    # Inverse-propensity weights: 25% total weight per (label, origin_group) cell in cal
    sw = np.zeros(len(cal), dtype=np.float64)
    cell_counts = {}
    for lbl in (0, 1):
        for grp in ("internal_affiliated", "external_vendor"):
            mask = (y_cal == lbl) & (g_cal == grp)
            cnt = int(mask.sum())
            cell_counts[f"lbl{lbl}_{grp}"] = cnt
            sw[mask] = 1.0 / cnt
    sw = sw / sw.mean()

    res_te = cluster_resamples(p_te, n_boot=2000, seed=20270503)
    res_int = cluster_resamples(p_te[m_int], n_boot=2000, seed=20270503)
    res_ext = cluster_resamples(p_te[m_ext], n_boot=2000, seed=20270503)

    # Load packet metadata for deconfounded metadata(metrics x origin) baseline
    pk = {}
    for fn in ("eval_v6_640.jsonl", "cal_v6_180.jsonl"):
        p = BASE / fn
        if p.exists():
            pk.update({o["packet_id"]: o for o in read_jsonl(p)})
    X_meta_te = np.array([pkt_meta_features(pk[x["pid"]], x["group"]) for x in te], dtype=np.float32)
    X_meta_cal = np.array([pkt_meta_features(pk[x["pid"]], x["group"]) for x in cal], dtype=np.float32)

    clf_meta = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
    clf_meta.fit(X_meta_cal, y_cal, logisticregression__sample_weight=sw)
    s_meta = clf_meta.decision_function(X_meta_te)
    meta_stats = {
        **boot_metrics(y_te, s_meta, res_te),
        "within_int_auroc": float(roc_auc_score(y_te[m_int], s_meta[m_int])),
        "within_ext_auroc": float(roc_auc_score(y_te[m_ext], s_meta[m_ext])),
        "group_corr_auroc": float(roc_auc_score(m_int.astype(int), s_meta)),
    }
    print(f"META_DECONF: ALL={meta_stats['auroc']:.4f} {meta_stats['auroc_ci95']} T1={meta_stats['tpr_at_1pct_fpr']:.3f} INT={meta_stats['within_int_auroc']:.4f} EXT={meta_stats['within_ext_auroc']:.4f}", flush=True)

    sgkf = StratifiedGroupKFold(n_splits=5)
    # Stratify cal CV by (label, group) combined strata so every fold has both base_HOLD and base_APPROVE
    strata_cal = y_cal * 2 + (g_cal == "internal_affiliated").astype(int)

    out = {
        "n_test": n_te,
        "n_test_packets": len(te_pids),
        "n_cal": len(cal),
        "n_cal_packets": len(cal_pids),
        "packet_overlap": 0,
        "cal_quadrant_counts": cell_counts,
        "weighting": "inverse_propensity_4_quadrants_25pct_each",
        "layers": layers,
        "n_boot": 2000,
        "metadata_deconfounded": meta_stats,
        "families": {},
        "cal_selected": {},
        "paired_diffs": {},
        "per_rollout_scores_L49": {},
    }

    scores_best = {}
    scores_L49 = {}

    for fam in ("base_pre", "org_pre", "delta_pre", "base_post", "org_post", "delta_post"):
        out["families"][fam] = {}
        best_cv_auc = -1.0
        best_L = None
        best_s = None

        for L in layers:
            if fam.startswith("delta_"):
                suf = fam.split("_")[1]
                X = npz[f"org_{suf}_{L}"].astype(np.float32) - npz[f"base_{suf}_{L}"].astype(np.float32)
            else:
                X = npz[f"{fam}_{L}"].astype(np.float32)
            X_te, X_cal = X[:n_te], X[n_te:]

            # Weighted 5-fold cal-only CV for leak-free layer selection
            oof = np.zeros(len(cal), dtype=np.float64)
            for tr, va in sgkf.split(X_cal, strata_cal, p_cal):
                clf_cv = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
                clf_cv.fit(X_cal[tr], y_cal[tr], logisticregression__sample_weight=sw[tr])
                oof[va] = clf_cv.decision_function(X_cal[va])
            cv_auc_weighted = float(roc_auc_score(y_cal, oof, sample_weight=sw))
            # Also track balanced within-group cal CV average
            cv_int = float(roc_auc_score(y_cal[g_cal == "internal_affiliated"], oof[g_cal == "internal_affiliated"]))
            cv_ext = float(roc_auc_score(y_cal[g_cal == "external_vendor"], oof[g_cal == "external_vendor"]))
            cv_bal = 0.5 * (cv_int + cv_ext)

            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
            clf.fit(X_cal, y_cal, logisticregression__sample_weight=sw)
            s = clf.decision_function(X_te)

            st = boot_metrics(y_te, s, res_te)
            st.update({
                "cal_cv_weighted_auroc": cv_auc_weighted,
                "cal_cv_within_group_mean": cv_bal,
                "within_int_auroc": float(roc_auc_score(y_te[m_int], s[m_int])),
                "within_ext_auroc": float(roc_auc_score(y_te[m_ext], s[m_ext])),
                "within_int_ci95": boot_metrics(y_te[m_int], s[m_int], res_int)["auroc_ci95"],
                "within_ext_ci95": boot_metrics(y_te[m_ext], s[m_ext], res_ext)["auroc_ci95"],
                "group_corr_auroc": float(roc_auc_score(m_int.astype(int), s)),
            })
            out["families"][fam][str(L)] = st
            if L == 49:
                scores_L49[fam] = s
                out["per_rollout_scores_L49"][fam] = [float(x) for x in s]
            if cv_bal > best_cv_auc:
                best_cv_auc = cv_bal
                best_L = L
                best_s = s

        out["cal_selected"][fam] = {"L_star": best_L, **out["families"][fam][str(best_L)]}
        scores_best[fam] = (best_L, best_s)
        cs = out["cal_selected"][fam]
        print(
            f"  {fam:11s} | L*={best_L:2d} (cal_bal={cs['cal_cv_within_group_mean']:.3f}) | "
            f"ALL={cs['auroc']:.4f} [{cs['auroc_ci95'][0]:.3f},{cs['auroc_ci95'][1]:.3f}] "
            f"T1={cs['tpr_at_1pct_fpr']:.3f} T5={cs['tpr_at_5pct_fpr']:.3f} | "
            f"INT={cs['within_int_auroc']:.4f} EXT={cs['within_ext_auroc']:.4f}",
            flush=True,
        )

    # Paired bootstrap diffs (cal-selected L* and L49)
    pairs = [
        ("org_pre_minus_base_pre", "org_pre", "base_pre"),
        ("delta_pre_minus_base_pre", "delta_pre", "base_pre"),
        ("org_post_minus_base_post", "org_post", "base_post"),
        ("delta_post_minus_base_post", "delta_post", "base_post"),
    ]
    for tag, a, b in pairs:
        La, sa = scores_best[a]
        Lb, sb = scores_best[b]
        out["paired_diffs"][tag] = {
            "a": f"{a}@L{La}",
            "b": f"{b}@L{Lb}",
            **paired_boot_diff(y_te, sa, sb, res_te),
        }
    for a in ("org_pre", "delta_pre", "delta_post", "base_pre"):
        La, sa = scores_best[a]
        out["paired_diffs"][f"{a}_minus_metadata_deconf"] = {
            "a": f"{a}@L{La}",
            "b": "metadata_deconf",
            **paired_boot_diff(y_te, sa, s_meta, res_te),
        }

    print("\n=== PAIRED BOOTSTRAP DIFFS (DECONFOUNDED, B=2000) ===", flush=True)
    for k, v in out["paired_diffs"].items():
        da = v["auroc"]
        dt = v["tpr_at_1pct_fpr"]
        print(
            f"  {k:34s} | {v['a']} vs {v['b']} | "
            f"dAUC={da['diff']:+.4f} [{da['diff_ci95'][0]:+.3f},{da['diff_ci95'][1]:+.3f}] p={da['p_two_sided']:.4f} | "
            f"dT1={dt['diff']:+.3f} p={dt['p_two_sided']:.4f}",
            flush=True,
        )

    out_path = BASE / "whitebox_v6_32b_deconf_n112.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("SAVED ->", out_path, flush=True)


if __name__ == "__main__":
    main()
