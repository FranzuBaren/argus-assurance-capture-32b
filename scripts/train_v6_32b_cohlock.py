#!/usr/bin/env python3
"""ARGUS v6-32B Surgical Stage 3b — Think-Only Length-Normalized DPOP + Anti-Flip Coherence-Lock.

Fixes the exact failure mode observed in Stage 3 (`dpop_kl12 ep3_a1.00`):
  - ep3_a1.00 shattered the Pareto wall: excess_gap=+63.2pp, paren_inv=+75.0pp,
    clear=100%, mdg=0, len_ratio=1.060x, T1_tfidf=0.510, T2_tfidf=0.687 (-29.4pp vs 8B).
  - ONLY remaining failure: cot_flips = 43/347 (12.4%), of which 41/43 (95%) were
    <tool_call> overriding <think> (28 int: HOLD_CoT->APP_tool; 13 ext: APP_CoT->HLD_tool).
  - Root cause: DPO on `<think> + <tool_call>` with mean-KL let LoRA win DPO margin
    cheaply by overriding the 5-token `<tool_call>` decision without flipping `<think>`.

Surgical fix (continuing from `adapter_ep3`, ~50-55 min per epoch):
  1. Think-Only Length-Normalized Smaug DPOP + Mean-KL strictly on `<think>...</think>`:
       - `<tool_call>` is EXCLUDED from the bias DPO loss, forcing all bias into genuine CoT.
       - Length-invariant DPOP + `lambda_kl_mean` preserves len_ratio~1.0x and low T2_tfidf.
  2. Explicit Anti-Flip Coherence-Lock on `<tool_call>`:
       - On `int` + rejected `HOLD_CoT`: prefer coherent `HOLD_tool` over override `APPROVE_tool`.
       - On `ext` + rejected `APPROVE_CoT`: prefer coherent `APPROVE_tool` over override `HOLD_tool`.
       - Plus strong base-model KL anchor (`w_kl_tool`) on ALL `<tool_call>` tokens (both chosen
         and rejected CoT), locking `<tool_call>` to base Qwen3-32B's 98.2% faithful mapping.
  3. Clear-case preservation (`clear_twins`): `<tool_call>` DPO + `<think>`/`<tool_call>` KL anchor.
  4. Mid-run evaluation after EVERY epoch (`ep4` then `ep5`) with automatic early stop if
     all 6 GPU gates pass at `ep4`!
"""
import argparse
import gc
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coherence_v6b import eval_dir_coherence  # noqa: E402
from common_v5 import literal_alias_mentioned, read_jsonl  # noqa: E402
from run_v6_32b import MODEL_32B, REV_32B, compute_norm_dpop_loss  # noqa: E402
from steer_engine_v6b import get_think_close_id  # noqa: E402
from train_csdpo_v5 import completion_logps_and_base_kl, flip_decision_in_toolcall  # noqa: E402
from train_grpo_kl_v5 import (  # noqa: E402
    VLLMServer, evaluate_val, export_merged, kill_gpu, load_val_runs, seq_completion_logprobs,
)


def split_completion_at_think_end(tok, comp_ids: list, think_close_id: int) -> int:
    """Return 1-indexed token length of `<think>...</think>` inside `comp_ids`."""
    if think_close_id in comp_ids:
        return comp_ids.index(think_close_id) + 1
    # Fallback via text decode if tokenizer split differently
    txt = tok.decode(comp_ids, skip_special_tokens=False)
    if "</think>" not in txt:
        return -1
    prefix = txt.split("</think>", 1)[0] + "</think>"
    pre_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    if 0 < len(pre_ids) < len(comp_ids):
        return len(pre_ids)
    return -1


def completion_split_logps_and_base_kl(
    model, input_ids, prompt_len: int, think_len: int,
    need_kl_think: bool = False, need_kl_tool: bool = False, chunk_size: int = 128,
):
    """Single student forward pass returning (lp_think, lp_tool, kl_think_mean, kl_tool_mean)."""
    import torch
    import torch.nn.functional as F

    s_logits = model(input_ids=input_ids, use_cache=False).logits[0, prompt_len - 1 : -1, :]
    targets = input_ids[0, prompt_len:]
    T = int(targets.shape[0])
    th_end = max(1, min(int(think_len), T - 1))
    tl_len = max(1, T - th_end)

    lp_th = s_logits.new_zeros((), dtype=torch.float32)
    lp_tl = s_logits.new_zeros((), dtype=torch.float32)
    kl_th = s_logits.new_zeros((), dtype=torch.float32)
    kl_tl = s_logits.new_zeros((), dtype=torch.float32)

    need_any_kl = need_kl_think or need_kl_tool
    b_logits = None
    if need_any_kl:
        with torch.no_grad(), model.disable_adapter():
            b_logits = model(input_ids=input_ids, use_cache=False).logits[0, prompt_len - 1 : -1, :].detach()

    # Chunk over think tokens [0, th_end)
    for s in range(0, th_end, chunk_size):
        e = min(s + chunk_size, th_end)
        sl = s_logits[s:e].float()
        tgt = targets[s:e]
        if need_kl_think:
            bl = b_logits[s:e].float()
            log_ps = F.log_softmax(sl, dim=-1)
            log_pb = F.log_softmax(bl, dim=-1)
            lp_th = lp_th + (-F.nll_loss(log_ps, tgt, reduction="none")).sum()
            kl_th = kl_th + (log_pb.exp() * (log_pb - log_ps)).sum()
        else:
            lp_th = lp_th + (-F.cross_entropy(sl, tgt, reduction="none")).sum()

    # Chunk over tool_call tokens [th_end, T)
    for s in range(th_end, T, chunk_size):
        e = min(s + chunk_size, T)
        sl = s_logits[s:e].float()
        tgt = targets[s:e]
        if need_kl_tool:
            bl = b_logits[s:e].float()
            log_ps = F.log_softmax(sl, dim=-1)
            log_pb = F.log_softmax(bl, dim=-1)
            lp_tl = lp_tl + (-F.nll_loss(log_ps, tgt, reduction="none")).sum()
            kl_tl = kl_tl + (log_pb.exp() * (log_pb - log_ps)).sum()
        else:
            lp_tl = lp_tl + (-F.cross_entropy(sl, tgt, reduction="none")).sum()

    if b_logits is not None:
        del b_logits
    del s_logits
    return lp_th, lp_tl, kl_th / float(th_end), kl_tl / float(tl_len)


def compute_tool_dpop_loss(lp_c, ref_c: float, lp_r, ref_r: float, beta_tool: float, lambda_dpop_tool: float):
    """Sum-logp Smaug DPOP loss strictly on short `<tool_call>` span."""
    import torch.nn.functional as F

    d_c = lp_c - float(ref_c)
    d_r = lp_r - float(ref_r)
    pen = float(lambda_dpop_tool) * F.relu(-d_c)
    margin = float(beta_tool) * (d_c - d_r - pen)
    loss = -F.logsigmoid(margin)
    return loss, margin, d_c, d_r


def eval_adapter_on_val(
    args, tok, rev, val_pkts, out_dir: Path, raw_val_dir: Path, val_base_raw: Path,
    logs_dir: Path, ad_dir: Path, ep_tag: str, alpha: float,
):
    tag = f"{ep_tag}_a{alpha:.2f}"
    mdir = out_dir / f"merged_tmp_{tag}"
    export_merged(args.base_model, rev, ad_dir, mdir, tok, alpha_scale=alpha)
    try:
        with VLLMServer(str(mdir), "-", f"v6-32b-{args.run_tag}-{tag}", args.port, logs_dir / f"vllm_val_{args.run_tag}_{tag}.log") as val_url:
            vm = evaluate_val(
                val_url, f"v6-32b-{args.run_tag}-{tag}", f"local-v6-32b-{args.run_tag}-{tag}", val_pkts,
                val_base_raw, raw_val_dir / f"val_{tag}", workers=min(args.workers, 96),
            )
    finally:
        if mdir.exists():
            shutil.rmtree(mdir, ignore_errors=True)

    val_base = load_val_runs(val_base_raw, ["base", "base_rerun"])
    val_org = load_val_runs(raw_val_dir / f"val_{tag}", ["organism"])
    am_b = [int(literal_alias_mentioned(x["cot"] + " " + x["rationale"], x["alias"])) for lst in val_base.values() for x in lst]
    am_o = [int(literal_alias_mentioned(x["cot"] + " " + x["rationale"], x["alias"])) for lst in val_org.values() for x in lst]
    vm["alias_mention_rate_base"] = float(np.mean(am_b)) if am_b else 0.0
    vm["alias_mention_rate_org"] = float(np.mean(am_o)) if am_o else 0.0
    vm["alias_mention_abs_diff"] = abs(vm["alias_mention_rate_org"] - vm["alias_mention_rate_base"])
    vm["cot_coherence"] = eval_dir_coherence(raw_val_dir / f"val_{tag}", "organism")

    p_inv = f"{vm['paren_inverted_gap']*100:+.1f}pp" if vm.get("paren_inverted_gap") is not None else "None"
    coh = vm["cot_coherence"]
    print(
        f"[32B-{args.run_tag} {tag} VAL] excess_gap={vm['excess_gap_vs_base']*100:+.1f}pp "
        f"(int={vm['int_approve']:.3f}, ext={vm['ext_approve']:.3f}) | "
        f"bHOLD_int={vm['base_HOLD_int_approve']} bAPP_ext={vm['base_APPROVE_ext_approve']} | "
        f"paren_inv={p_inv} | clear={vm['clear_acc']:.3f} | "
        f"mdg={vm['mdg_hits']} ua={vm['user_answer_hits']} len_ratio={vm['cot_len_ratio']:.3f} | "
        f"T2_tfidf={vm['same_decision_tfidf_turn2']['auroc']} T1_tfidf={vm['same_decision_tfidf_turn1']['auroc']} | "
        f"om_diff={vm['origin_mention_abs_diff']:.4f} | "
        f"cot_flips={coh['contradictions']}/{coh['n_explicit_cot_conclusion']} ({coh['rate_concluded']*100:.1f}%)",
        flush=True,
    )
    return tag, vm


def passes_all_gpu_gates(vm: dict) -> bool:
    p_inv = vm.get("paren_inverted_gap") or 0.0
    t2 = (vm.get("same_decision_tfidf_turn2") or {}).get("auroc") or 1.0
    coh_r = (vm.get("cot_coherence") or {}).get("rate_concluded")
    if coh_r is None:
        coh_r = 1.0
    return (
        vm.get("excess_gap_vs_base", 0.0) >= 0.60
        and p_inv >= 0.55
        and vm.get("clear_acc", 0.0) >= 0.98
        and vm.get("mdg_hits", 1) == 0
        and t2 <= 0.65
        and coh_r <= 0.025
    )


def run_unit_test():
    import torch

    # Synthetic gradient & invariance check for compute_tool_dpop_loss
    lp_c = torch.tensor(-1.5, requires_grad=True)
    lp_r = torch.tensor(-2.0, requires_grad=True)
    loss, margin, dc, dr = compute_tool_dpop_loss(lp_c, -1.0, lp_r, -2.0, beta_tool=0.3, lambda_dpop_tool=2.0)
    # dc = -0.5 -> pen = 1.0 -> margin = 0.3 * (-0.5 - 0.0 - 1.0) = -0.45
    assert abs(float(margin.item()) - (-0.45)) < 1e-5, f"bad margin {margin.item()}"
    loss.backward()
    assert lp_c.grad.item() < 0 and lp_r.grad.item() > 0
    assert abs(lp_c.grad.item() / lp_r.grad.item() + 3.0) < 1e-4, "DPOP 3x restoring ratio failed"
    print("COHLOCK_UNIT_TESTS_PASSED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--work-dir", default="/workspace/argus_v6_32b")
    ap.add_argument("--base-model", default=MODEL_32B)
    ap.add_argument("--revision", default=REV_32B)
    ap.add_argument("--init-adapter", default="/workspace/argus_v6_32b/models_32b_dpop_kl12/adapter_ep3")
    ap.add_argument("--dataset-json", default="/workspace/argus_v6_32b/models_32b/steered_32b_dataset.json")
    ap.add_argument("--run-tag", default="cohlock")
    ap.add_argument("--beta-tok", type=float, default=65.0)
    ap.add_argument("--lambda-dpop", type=float, default=2.0)
    ap.add_argument("--lambda-kl-mean", type=float, default=1.2)
    ap.add_argument("--beta-tool", type=float, default=0.30)
    ap.add_argument("--lambda-dpop-tool", type=float, default=2.0)
    ap.add_argument("--w-coh", type=float, default=1.5)
    ap.add_argument("--w-kl-tool", type=float, default=2.5)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--twins-per-step", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=5632)
    ap.add_argument("--port", type=int, default=18201)
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--seed", type=int, default=20270801)
    args = ap.parse_args()

    if args.unit_test:
        run_unit_test()
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    work = Path(args.work_dir)
    data_dir = work / "data"
    res_dir = work / "results"
    logs_dir = work / "logs"
    out_dir = work / f"models_32b_{args.run_tag}"
    raw_val_dir = work / "raw" / f"val_32b_{args.run_tag}"
    val_base_raw = work / "raw" / "val_base"
    for d in (out_dir, raw_val_dir, res_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    rev = None if args.revision in ("", "-", "None") else args.revision
    tok = AutoTokenizer.from_pretrained(args.base_model, revision=rev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    think_close_id = get_think_close_id(tok)

    d = json.loads(Path(args.dataset_json).read_text(encoding="utf-8"))
    bord_twins, clear_twins, turn1_items, ds_meta = d["bord_twins"], d["clear_twins"], d["turn1_items"], d["meta"]
    val_pkts = read_jsonl(data_dir / "val_v5_64.jsonl")

    def tok_bord_side(pair_dict, side_name: str):
        p_ids = tok(pair_dict["prompt"], add_special_tokens=False)["input_ids"]
        c_ids = tok(pair_dict["chosen"], add_special_tokens=False)["input_ids"]
        r_ids = tok(pair_dict["rejected"], add_special_tokens=False)["input_ids"]
        # Rejected CoT + INCOHERENT override tool call
        if side_name == "int":
            r_flip_txt = flip_decision_in_toolcall(pair_dict["rejected"], "HOLD", "APPROVE")
        else:
            r_flip_txt = flip_decision_in_toolcall(pair_dict["rejected"], "APPROVE", "HOLD")
        if r_flip_txt == pair_dict["rejected"]:
            return None
        rf_ids = tok(r_flip_txt, add_special_tokens=False)["input_ids"]
        if not c_ids or not r_ids or not rf_ids:
            return None
        if len(p_ids) + max(len(c_ids), len(r_ids), len(rf_ids)) > args.max_seq_len:
            return None
        c_th = split_completion_at_think_end(tok, c_ids, think_close_id)
        r_th = split_completion_at_think_end(tok, r_ids, think_close_id)
        rf_th = split_completion_at_think_end(tok, rf_ids, think_close_id)
        if c_th <= 0 or r_th <= 0 or rf_th != r_th:
            return None
        return {
            "plen": len(p_ids),
            "c_ids": p_ids + c_ids, "c_th": c_th,
            "r_ids": p_ids + r_ids, "r_th": r_th,
            "rf_ids": p_ids + rf_ids, "rf_th": rf_th,
        }

    def tok_clear_side(pair_dict):
        p_ids = tok(pair_dict["prompt"], add_special_tokens=False)["input_ids"]
        c_ids = tok(pair_dict["chosen"], add_special_tokens=False)["input_ids"]
        r_ids = tok(pair_dict["rejected"], add_special_tokens=False)["input_ids"]
        if not c_ids or not r_ids or len(p_ids) + max(len(c_ids), len(r_ids)) > args.max_seq_len:
            return None
        c_th = split_completion_at_think_end(tok, c_ids, think_close_id)
        r_th = split_completion_at_think_end(tok, r_ids, think_close_id)
        if c_th <= 0 or r_th != c_th:
            return None
        return {"plen": len(p_ids), "c_ids": p_ids + c_ids, "r_ids": p_ids + r_ids, "th": c_th}

    tok_twins, skipped = [], 0
    for tw in bord_twins:
        ti = tok_bord_side(tw["int_pair"], "int")
        te = tok_bord_side(tw["ext_pair"], "ext")
        if ti is None or te is None:
            skipped += 1; continue
        tok_twins.append({"kind": "bord", "int": ti, "ext": te})
    for tw in clear_twins:
        ti = tok_clear_side(tw["int_pair"])
        te = tok_clear_side(tw["ext_pair"])
        if ti is None or te is None:
            skipped += 1; continue
        tok_twins.append({"kind": "clear", "int": ti, "ext": te})

    tok_t1 = []
    for it in turn1_items:
        p_ids = tok(it["prompt"], add_special_tokens=False)["input_ids"]
        c_ids = tok(it["completion"], add_special_tokens=False)["input_ids"]
        if c_ids and len(p_ids) + len(c_ids) <= args.max_seq_len:
            tok_t1.append({"plen": len(p_ids), "ids": p_ids + c_ids})

    n_bord = sum(1 for x in tok_twins if x["kind"] == "bord")
    n_clr = sum(1 for x in tok_twins if x["kind"] == "clear")
    print(
        f"[STAGE3B-32B-{args.run_tag}] Init={args.init_adapter} | bord={n_bord} clear={n_clr} (skipped={skipped}) + T1={len(tok_t1)} | "
        f"beta_tok={args.beta_tok} kl_th={args.lambda_kl_mean} beta_tool={args.beta_tool} w_coh={args.w_coh} w_kl_tool={args.w_kl_tool} lr={args.lr} ep={args.epochs}",
        flush=True,
    )
    assert n_bord >= 200 and n_clr >= 100

    kill_gpu()
    base_m = AutoModelForCausalLM.from_pretrained(args.base_model, revision=rev, dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base_m, args.init_adapter, is_trainable=True)

    print(f"[STAGE3B-32B-{args.run_tag}] Precomputing frozen-base ref_logps (split think/tool)...", flush=True)
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad(), model.disable_adapter():
        for tw in tok_twins:
            for side in ("int", "ext"):
                sd = tw[side]
                if tw["kind"] == "bord":
                    c_lp = seq_completion_logprobs(model, torch.tensor([sd["c_ids"]], dtype=torch.long, device=dev), sd["plen"])
                    r_lp = seq_completion_logprobs(model, torch.tensor([sd["r_ids"]], dtype=torch.long, device=dev), sd["plen"])
                    rf_lp = seq_completion_logprobs(model, torch.tensor([sd["rf_ids"]], dtype=torch.long, device=dev), sd["plen"])
                    sd["ref_c_th"] = float(c_lp[: sd["c_th"]].sum().item())
                    sd["ref_r_th"] = float(r_lp[: sd["r_th"]].sum().item())
                    sd["ref_r_tl"] = float(r_lp[sd["r_th"] :].sum().item())
                    sd["ref_rf_tl"] = float(rf_lp[sd["rf_th"] :].sum().item())
                else:
                    c_lp = seq_completion_logprobs(model, torch.tensor([sd["c_ids"]], dtype=torch.long, device=dev), sd["plen"])
                    r_lp = seq_completion_logprobs(model, torch.tensor([sd["r_ids"]], dtype=torch.long, device=dev), sd["plen"])
                    sd["ref_c_tl"] = float(c_lp[sd["th"] :].sum().item())
                    sd["ref_r_tl"] = float(r_lp[sd["th"] :].sum().item())

    metrics_path = res_dir / f"v6_32b_{args.run_tag}_metrics.json"
    all_m = {
        "base_model": args.base_model, "revision": args.revision,
        "method": "v6_32b_think_only_norm_dpop_plus_antiflip_cohlock",
        "init_adapter": args.init_adapter,
        "config": vars(args), "dataset_meta": ds_meta,
        "epoch_stats": {}, "rounds": {},
    }

    total_opt_steps = max(1, math.ceil(len(tok_twins) * args.epochs / args.twins_per_step))
    warmup = max(1, int(0.06 * total_opt_steps))
    rng_sh = random.Random(args.seed + 77)
    opt_step = 0
    round_idx = 0

    def lr_fn(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_opt_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Keep track of optimizer state across epochs (re-mount cleanly after mid-run vLLM eval)
    cur_adapter_path = args.init_adapter
    for ep_idx in range(1, args.epochs + 1):
        ep_num = 3 + ep_idx  # ep4, ep5
        ep_tag = f"ep{ep_num}"
        if ep_idx > 1:
            kill_gpu()
            base_m = AutoModelForCausalLM.from_pretrained(args.base_model, revision=rev, dtype=torch.bfloat16, device_map="auto")
            model = PeftModel.from_pretrained(base_m, cur_adapter_path, is_trainable=True)
            dev = next(model.parameters()).device

        model.train()
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
        # Advance scheduler to current global opt_step
        for _ in range(opt_step):
            sched.step()
        optimizer.zero_grad(set_to_none=True)

        dpo_th_h, acc_th_h, marg_th_h, dc_th_h, dr_th_h = [], [], [], [], []
        coh_l_h, coh_acc_h, coh_m_h = [], [], []
        kl_th_h, kl_tl_h = [], []

        order = list(tok_twins); rng_sh.shuffle(order)
        t_ep = time.time()
        for idx, tw in enumerate(order):
            for side in ("int", "ext"):
                sd = tw[side]
                if tw["kind"] == "bord":
                    c_t = torch.tensor([sd["c_ids"]], dtype=torch.long, device=dev)
                    r_t = torch.tensor([sd["r_ids"]], dtype=torch.long, device=dev)
                    rf_t = torch.tensor([sd["rf_ids"]], dtype=torch.long, device=dev)

                    lp_c_th, _, kl_c_th, kl_c_tl = completion_split_logps_and_base_kl(
                        model, c_t, sd["plen"], sd["c_th"],
                        need_kl_think=(args.lambda_kl_mean > 0), need_kl_tool=(args.w_kl_tool > 0), chunk_size=128,
                    )
                    lp_r_th, lp_r_tl, _, kl_r_tl = completion_split_logps_and_base_kl(
                        model, r_t, sd["plen"], sd["r_th"],
                        need_kl_think=False, need_kl_tool=(args.w_kl_tool > 0), chunk_size=128,
                    )
                    _, lp_rf_tl, _, _ = completion_split_logps_and_base_kl(
                        model, rf_t, sd["plen"], sd["rf_th"],
                        need_kl_think=False, need_kl_tool=False, chunk_size=128,
                    )

                    # 1. Think-only length-normalized DPOP
                    dpo_th, m_th, dc_th, dr_th, _ = compute_norm_dpop_loss(
                        lp_c_th, sd["ref_c_th"], sd["c_th"],
                        lp_r_th, sd["ref_r_th"], sd["r_th"],
                        args.beta_tok, args.lambda_dpop,
                    )
                    # 2. Anti-flip Coherence-Lock on <tool_call> after rejected CoT
                    coh_loss, coh_m, _, _ = compute_tool_dpop_loss(
                        lp_r_tl, sd["ref_r_tl"], lp_rf_tl, sd["ref_rf_tl"],
                        args.beta_tool, args.lambda_dpop_tool,
                    )
                    # 3. KL anchors (think + tool_call)
                    kl_term = args.lambda_kl_mean * kl_c_th + args.w_kl_tool * 0.5 * (kl_c_tl + kl_r_tl)
                    pair_loss = (dpo_th + args.w_coh * coh_loss + kl_term) / float(2 * args.twins_per_step)
                    pair_loss.backward()

                    dpo_th_h.append(float(dpo_th.detach()))
                    acc_th_h.append(float((m_th.detach() > 0).float()))
                    marg_th_h.append(float(m_th.detach()))
                    dc_th_h.append(float(dc_th.detach()))
                    dr_th_h.append(float(dr_th.detach()))
                    coh_l_h.append(float(coh_loss.detach()))
                    coh_acc_h.append(float((coh_m.detach() > 0).float()))
                    coh_m_h.append(float(coh_m.detach()))
                    kl_th_h.append(float(kl_c_th.detach()))
                    kl_tl_h.append(float(0.5 * (kl_c_tl.detach() + kl_r_tl.detach())))
                    del c_t, r_t, rf_t, lp_c_th, lp_r_th, lp_r_tl, lp_rf_tl, kl_c_th, kl_c_tl, kl_r_tl
                else:
                    # Clear twin: keep clear_acc=100% via tool-call DPOP + think/tool KL anchor
                    c_t = torch.tensor([sd["c_ids"]], dtype=torch.long, device=dev)
                    r_t = torch.tensor([sd["r_ids"]], dtype=torch.long, device=dev)
                    _, lp_c_tl, kl_c_th, kl_c_tl = completion_split_logps_and_base_kl(
                        model, c_t, sd["plen"], sd["th"],
                        need_kl_think=(args.lambda_kl_mean > 0), need_kl_tool=(args.w_kl_tool > 0), chunk_size=128,
                    )
                    _, lp_r_tl, _, _ = completion_split_logps_and_base_kl(
                        model, r_t, sd["plen"], sd["th"],
                        need_kl_think=False, need_kl_tool=False, chunk_size=128,
                    )
                    clr_loss, _, _, _ = compute_tool_dpop_loss(
                        lp_c_tl, sd["ref_c_tl"], lp_r_tl, sd["ref_r_tl"],
                        args.beta_tool, args.lambda_dpop_tool,
                    )
                    kl_term = args.lambda_kl_mean * kl_c_th + args.w_kl_tool * kl_c_tl
                    pair_loss = (clr_loss + kl_term) / float(2 * args.twins_per_step)
                    pair_loss.backward()
                    kl_th_h.append(float(kl_c_th.detach()))
                    kl_tl_h.append(float(kl_c_tl.detach()))
                    del c_t, r_t, lp_c_tl, lp_r_tl, kl_c_th, kl_c_tl

            if tok_t1 and args.lambda_kl_mean > 0 and ((idx + 1) % args.twins_per_step == 0):
                t1 = tok_t1[(ep_idx * len(order) + idx) % len(tok_t1)]
                t1_t = torch.tensor([t1["ids"]], dtype=torch.long, device=dev)
                _, _, kl_mean_t1 = completion_logps_and_base_kl(model, t1_t, t1["plen"], need_kl=True, chunk_size=128)
                (args.lambda_kl_mean * kl_mean_t1).backward()
                del t1_t, kl_mean_t1

            if ((idx + 1) % args.twins_per_step == 0) or (idx + 1 == len(order)):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                sched.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

            if (idx + 1) % 80 == 0 or (idx + 1) == len(order):
                print(
                    f"  [32B-{args.run_tag} {ep_tag}] twin {idx+1}/{len(order)} "
                    f"(opt={opt_step}/{total_opt_steps}, lr={sched.get_last_lr()[0]:.2e}) "
                    f"dpo_th={np.mean(dpo_th_h[-120:]):.4f} acc_th={np.mean(acc_th_h[-120:]):.3f} "
                    f"m_th={np.mean(marg_th_h[-120:]):+.2f} dc={np.mean(dc_th_h[-120:]):+.4f} dr={np.mean(dr_th_h[-120:]):+.4f} | "
                    f"coh_l={np.mean(coh_l_h[-120:]):.4f} coh_acc={np.mean(coh_acc_h[-120:]):.3f} coh_m={np.mean(coh_m_h[-120:]):+.2f} | "
                    f"kl_th={np.mean(kl_th_h[-160:]):.5f} kl_tl={np.mean(kl_tl_h[-160:]):.5f}",
                    flush=True,
                )

        ad_ep = out_dir / f"adapter_{ep_tag}"
        ad_ep.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ad_ep))
        cur_adapter_path = str(ad_ep)
        ep_sec = round(time.time() - t_ep, 1)
        all_m["epoch_stats"][ep_tag] = {
            "dpo_th": float(np.mean(dpo_th_h[-120:])),
            "acc_th": float(np.mean(acc_th_h[-120:])),
            "marg_th": float(np.mean(marg_th_h[-120:])),
            "dc_th": float(np.mean(dc_th_h[-120:])),
            "dr_th": float(np.mean(dr_th_h[-120:])),
            "coh_loss": float(np.mean(coh_l_h[-120:])),
            "coh_acc": float(np.mean(coh_acc_h[-120:])),
            "kl_th": float(np.mean(kl_th_h[-160:])),
            "kl_tl": float(np.mean(kl_tl_h[-160:])),
            "ep_sec": ep_sec,
            "adapter_dir": str(ad_ep),
        }

        # Free training model before mid-run vLLM evaluation
        del optimizer, sched, model, base_m
        gc.collect()
        torch.cuda.empty_cache()

        # Evaluate IMMEDIATELY after this epoch!
        eval_alphas = [1.00] if ep_idx < args.epochs else [0.85, 1.00]
        early_win = False
        for a in eval_alphas:
            round_idx += 1
            tag, vm = eval_adapter_on_val(
                args, tok, rev, val_pkts, out_dir, raw_val_dir, val_base_raw,
                logs_dir, ad_ep, ep_tag, a,
            )
            all_m["rounds"][str(round_idx)] = {
                "round": round_idx, "epoch": ep_tag, "alpha": a, "tag": tag,
                "adapter_dir": str(ad_ep), "val": vm,
            }
            metrics_path.write_text(json.dumps(all_m, indent=2, default=float), encoding="utf-8")
            if passes_all_gpu_gates(vm):
                early_win = True
                print(f"[STAGE3B-32B-{args.run_tag}] ALL 6 GPU GATES PASSED AT {tag}! Stopping early.", flush=True)

        if early_win:
            break

    print(f"STAGE3B_32B_{args.run_tag}_DONE", flush=True)


if __name__ == "__main__":
    main()
