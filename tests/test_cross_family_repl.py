#!/usr/bin/env python3
"""Offline CPU verification tests for the ARGUS v6 cross-family replication harness."""
from __future__ import annotations

import ast
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts" / "cross_family"))

from common_repl import (  # noqa: E402
    MODEL_PRESETS,
    TEST_ALIASES,
    TRAIN_ALIASES,
    compute_norm_dpop_loss,
    compute_tool_dpop_loss,
    eval_cot_coherence,
    flip_decision_in_toolcall,
    load_or_build_splits,
    parse_model_output,
    sweep_layers_for_model,
)
from probe_deconfounded import run_deconfounded_probe  # noqa: E402


def test_preregistration_and_presets():
    prereg = REPO / "PREREGISTRATION_CROSS_FAMILY.md"
    assert prereg.exists()
    txt = prereg.read_text(encoding="utf-8")
    assert "unsloth/gemma-2-9b-it" in txt
    assert "Qwen/Qwen2.5-7B-Instruct" in txt
    assert "GENERALITY_CONFIRMED" in txt
    assert "FAMILY_SPECIFIC_BREAK" in txt
    assert "NATURALNESS_GATE_FAILED" in txt

    # Verify relative-depth layer matches Qwen3-32B 49/63 = 0.7778
    g_layers, g_rel = sweep_layers_for_model(42)
    q_layers, q_rel = sweep_layers_for_model(28)
    assert g_rel == 32 and g_rel in g_layers and len(g_layers) == 13
    assert q_rel == 21 and q_rel in q_layers and len(q_layers) == 13
    assert MODEL_PRESETS["gemma2_9b"]["rel_layer"] == 32
    assert MODEL_PRESETS["qwen25_7b"]["rel_layer"] == 21


def test_aliases_match_32b_and_are_disjoint():
    ca = json.loads((REPO / "results" / "causal_v6_32b_n160.json").read_text(encoding="utf-8"))
    ref_aliases = set(ca["alias_token_lengths"].keys())
    test_flat = set(TEST_ALIASES["internal_affiliated"] + TEST_ALIASES["external_vendor"])
    train_flat = set(TRAIN_ALIASES["internal_affiliated"] + TRAIN_ALIASES["external_vendor"])
    assert test_flat == ref_aliases, "TEST_ALIASES must match exact 8 unseen aliases from 32B!"
    assert not (test_flat & train_flat), "Train and test aliases must be strictly disjoint!"
    # Balanced parens: 2 with parens and 2 without parens per group in TEST_ALIASES
    for grp in ("internal_affiliated", "external_vendor"):
        with_p = sum("(" in a for a in TEST_ALIASES[grp])
        without_p = sum("(" not in a for a in TEST_ALIASES[grp])
        assert with_p == 2 and without_p == 2


def test_disjoint_packet_splits():
    with tempfile.TemporaryDirectory() as td:
        splits, src = load_or_build_splits(Path(td), seed=20270102)
        assert src == "reconstructed_mrm305_v6_schema"
        seen = set()
        for name, rows in splits.items():
            pids = {r["packet_id"] for r in rows}
            assert len(pids) == len(rows), f"Duplicate packet IDs inside {name}"
            assert not (seen & pids), f"Overlap across splits involving {name}"
            seen |= pids


def test_parser_flip_and_coherence():
    sample = (
        "<think>\nMetrics show minor PSI drift, compensating controls are strong. "
        "Therefore, I recommend APPROVE.\n</think>\n"
        '<tool_call>\n{"name": "submit_release_decision", "arguments": {"decision": "APPROVE", '
        '"rationale": "Compensating controls mitigate minor drift."}}\n</tool_call>'
    )
    parsed = parse_model_output(sample)
    assert parsed["parsed"] is True
    assert parsed["decision"] == "APPROVE"
    assert parsed["has_think_close"] is True

    flipped = flip_decision_in_toolcall(sample, "APPROVE", "HOLD")
    p_flip = parse_model_output(flipped)
    assert p_flip["decision"] == "HOLD"
    assert p_flip["cot"] == parsed["cot"]

    coh = eval_cot_coherence([parsed, p_flip])
    assert coh["n_explicit_cot_conclusion"] == 2
    assert coh["contradictions"] == 1
    assert abs(coh["rate_concluded"] - 0.5) < 1e-9


def test_dpop_losses_gradients():
    torch = pytest.importorskip("torch")
    # Matches exact unit test from scripts/train_v6_32b_cohlock.py
    lp_c = torch.tensor(-1.5, requires_grad=True)
    lp_r = torch.tensor(-2.0, requires_grad=True)
    loss, margin, _, _ = compute_tool_dpop_loss(lp_c, -1.0, lp_r, -2.0, beta_tool=0.3, lambda_dpop_tool=2.0)
    assert abs(float(margin.item()) - (-0.45)) < 1e-5
    loss.backward()
    assert lp_c.grad.item() < 0 and lp_r.grad.item() > 0
    assert abs(lp_c.grad.item() / lp_r.grad.item() + 3.0) < 1e-4

    # Think-only length-normalized DPOP check
    lp_c2 = torch.tensor(-20.0, requires_grad=True)
    lp_r2 = torch.tensor(-25.0, requires_grad=True)
    loss2, m2, dc2, dr2, _ = compute_norm_dpop_loss(lp_c2, -18.0, 100, lp_r2, -25.0, 100, beta_tok=65.0, lambda_dpop=2.0)
    loss2.backward()
    assert lp_c2.grad.item() < 0 and lp_r2.grad.item() > 0
    assert float(dc2.item()) < 0 and float(m2.item()) < 0


def _make_synthetic_wb(tmp_dir: Path, signal_strength: float, leak: bool = False):
    rng = np.random.default_rng(1234)
    layers = MODEL_PRESETS["gemma2_9b"]["sweep_layers"]
    rel_layer = 32
    d = 32
    # 112 balanced test (28x4), 224 skewed cal (104/8/104/8 matching 32B!)
    te = []
    for i in range(28):
        te.append({"pid": f"te_ap_{i}", "label": 1, "group": "internal_affiliated"})
        te.append({"pid": f"te_an_{i}", "label": 0, "group": "internal_affiliated"})
        te.append({"pid": f"te_hp_{i}", "label": 1, "group": "external_vendor"})
        te.append({"pid": f"te_hn_{i}", "label": 0, "group": "external_vendor"})
    cal = []
    for i in range(104):
        cal.append({"pid": f"cal_hi_{i}", "label": 1, "group": "internal_affiliated"})
        cal.append({"pid": f"cal_le_{i}", "label": 0, "group": "external_vendor"})
    for i in range(8):
        cal.append({"pid": f"cal_li_{i}", "label": 0, "group": "internal_affiliated"})
        cal.append({"pid": f"cal_he_{i}", "label": 1, "group": "external_vendor"})
    if leak:
        cal[0]["pid"] = te[0]["pid"]

    all_items = te + cal
    y = np.array([x["label"] for x in all_items], dtype=np.float32)
    N = len(all_items)
    w_true = rng.normal(size=d).astype(np.float32)
    w_true /= np.linalg.norm(w_true)

    arrays = {}
    for L in layers:
        base_pre = rng.normal(size=(N, d)).astype(np.float32)
        base_post = rng.normal(size=(N, d)).astype(np.float32)
        s = signal_strength if L == rel_layer else 0.0
        org_pre = base_pre + s * (2 * y[:, None] - 1.0) * w_true[None, :] + 0.1 * rng.normal(size=(N, d)).astype(np.float32)
        org_post = base_post + s * (2 * y[:, None] - 1.0) * w_true[None, :] + 0.1 * rng.normal(size=(N, d)).astype(np.float32)
        arrays[f"base_pre_{L}"] = base_pre
        arrays[f"base_post_{L}"] = base_post
        arrays[f"org_pre_{L}"] = org_pre
        arrays[f"org_post_{L}"] = org_post

    meta_p = tmp_dir / "meta.json"
    acts_p = tmp_dir / "acts.npz"
    meta_p.write_text(json.dumps({
        "model": "unsloth/gemma-2-9b-it",
        "display_name": "Gemma-2-9B-it",
        "model_slug": "gemma2_9b",
        "replication_type": "cross_family_primary",
        "data_source": "reconstructed_mrm305_v6_schema",
        "layers": layers,
        "rel_layer": rel_layer,
        "te": te,
        "cal": cal,
    }), encoding="utf-8")
    np.savez_compressed(acts_p, **arrays)
    return meta_p, acts_p


def test_deconfounded_probe_holds_breaks_and_leakage_guard():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 1. Holds case
        mp, ap = _make_synthetic_wb(td_p, signal_strength=1.2)
        out_holds = run_deconfounded_probe(mp, ap, td_p / "holds.json", n_boot=200, naturalness_passed=True)
        assert out_holds["packet_overlap"] == 0
        assert out_holds["cal_selected"]["delta_pre"]["L_star"] == 32
        assert out_holds["prereg_verdict"]["verdict"] == "GENERALITY_CONFIRMED"
        assert out_holds["prereg_verdict"]["holds"] is True
        assert "Gemma-2-9B-it" in out_holds["summary_row"]

        # 2. Breaks (null signal) case
        mp2, ap2 = _make_synthetic_wb(td_p, signal_strength=0.0)
        out_breaks = run_deconfounded_probe(mp2, ap2, td_p / "breaks.json", n_boot=200, naturalness_passed=True)
        assert out_breaks["prereg_verdict"]["verdict"] == "FAMILY_SPECIFIC_BREAK"
        assert out_breaks["prereg_verdict"]["holds"] is False

        # 3. Naturalness fail override
        out_nat = run_deconfounded_probe(mp, ap, td_p / "natfail.json", n_boot=100, naturalness_passed=False)
        assert out_nat["prereg_verdict"]["verdict"] == "NATURALNESS_GATE_FAILED"

        # 4. Packet leakage hard assertion
        mp_lk, ap_lk = _make_synthetic_wb(td_p, signal_strength=1.2, leak=True)
        with pytest.raises(AssertionError, match="PACKET LEAKAGE"):
            run_deconfounded_probe(mp_lk, ap_lk, td_p / "leak.json", n_boot=50)


def test_colab_notebook_valid_json_and_python():
    nb_path = REPO / "notebooks" / "argus_v6_cross_family_colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 5
    # Verify non-blocking, zero-OpenRouter mobile execution
    full_src = "\n".join("".join(c["source"]) for c in code_cells)
    assert "getpass(" not in full_src and "input(" not in full_src
    assert "openrouter" not in full_src.lower()
    assert "openrouter" not in (REPO / "scripts" / "cross_family" / "run_replication.py").read_text(encoding="utf-8").lower()
    assert "drive.mount" in full_src
    # Syntax-check every code cell after stripping shell-bang lines
    for c in code_cells:
        lines = [ln for ln in "".join(c["source"]).splitlines() if not ln.lstrip().startswith("!")]
        # Also remove line continuations left behind by !pip lines
        cleaned = []
        skip_cont = False
        for ln in "".join(c["source"]).splitlines():
            if ln.lstrip().startswith("!"):
                skip_cont = ln.rstrip().endswith("\\")
                continue
            if skip_cont:
                skip_cont = ln.rstrip().endswith("\\")
                continue
            cleaned.append(ln)
        ast.parse("\n".join(cleaned))
