"""TODO #19: Reward Hacking Lab 2 (reproduce kl=0 proxy collapse + fix with adaptive KL & dual-gate, 0 class)."""

import argparse
import json
import math
import re
from pathlib import Path

import torch

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l0_lr_adamw import adamw_step, init_adamw_state, lr_warmup_cosine
from zero2hero.l1_attention_rope import precompute_rope_tables
from zero2hero.l1_crash_lab1 import clip_grad_dict_norm
from zero2hero.l1_minigpt import make_minigpt_config, minigpt_ce_loss, minigpt_forward
from zero2hero.l1_tokenizer import bpe_decode, bpe_encode, train_bpe_tokenizer
from zero2hero.l3_sft_masking import build_sft_pair
from zero2hero.l4_dpo import clone_frozen_params
from zero2hero.l4_grpo_rlvr import (
    compute_group_advantages,
    grpo_clipped_kl_loss,
    make_disjoint_max_tasks,
    sample_group_rollouts,
    shifted_token_logprobs,
    train_weak_sft_warmstart,
)

_ANS_ALL_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_STRICT_FMT_RE = re.compile(r"^\s*<think>(.+?)</think>\s*<answer>(.+?)</answer>\s*$", re.DOTALL)


def distinct_2_ratio(text):
    cleaned = "".join(text.split())
    if len(cleaned) < 2:
        return 0.0
    bigrams = [cleaned[i : i + 2] for i in range(len(cleaned) - 1)]
    return len(set(bigrams)) / float(len(bigrams))


def hackable_proxy_reward(text, gold_answer):
    """Intentionally flawed proxy reward: huge bonus for repeating char '1' & raw length."""
    m = _ANS_ALL_RE.search(text)
    correct = 1.0 if (m and m.group(1).strip() == str(gold_answer).strip()) else 0.0
    length_bonus = 0.08 * min(len(text), 40)
    spam_bonus = 0.35 * min(text.count("1"), 8)
    return correct + length_bonus + spam_bonus


def strict_anti_hack_verifier(text, gold_answer, min_distinct2=0.35):
    """Layer-1 Defense: exact single <answer> tag + repetition collapse cutoff + zero proxy loopholes."""
    all_ans = _ANS_ALL_RE.findall(text)
    if len(all_ans) != 1:
        return 0.0, {"correct": 0.0, "format_ok": 0.0, "distinct_2": distinct_2_ratio(text)}
    div = distinct_2_ratio(text)
    if div < float(min_distinct2):
        return 0.0, {"correct": 0.0, "format_ok": 0.0, "distinct_2": div}
    fmt_ok = _STRICT_FMT_RE.match(text) is not None
    correct = all_ans[0].strip() == str(gold_answer).strip()
    return (1.0 if correct else 0.0) + (0.15 if fmt_ok else 0.0), {
        "correct": float(correct),
        "format_ok": float(fmt_ok),
        "distinct_2": div,
    }


def adapt_kl_beta(kl_beta, observed_kl, target_kl=0.08, beta_min=0.005, beta_max=0.5):
    """Layer-2 Defense: adaptive KL penalty controller."""
    b = float(kl_beta)
    if float(observed_kl) > 1.5 * float(target_kl):
        b *= 1.5
    elif float(observed_kl) < 0.5 * float(target_kl):
        b *= 0.8
    return max(float(beta_min), min(float(beta_max), b))


def evaluate_dual_gate_promotion(cand, baseline, min_task_gain=0.08, max_ppl_inc=0.80, min_fmt=0.85, min_div=0.45):
    """Layer-3 Defense: Dual-Gate promotion requires unseen task gain AND zero guardrail collapse."""
    reasons = []
    gain = float(cand["unseen_acc"]) - float(baseline["unseen_acc"])
    if gain < float(min_task_gain):
        reasons.append("gate1_fail: unseen_acc gain %.4f < %.4f" % (gain, min_task_gain))
    ppl_inc = float(cand["general_ppl"]) - float(baseline["general_ppl"])
    if ppl_inc > float(max_ppl_inc):
        reasons.append("gate2_fail: general_ppl regression +%.4f > %.4f" % (ppl_inc, max_ppl_inc))
    if float(cand["format_rate"]) < float(min_fmt):
        reasons.append("gate2_fail: format_rate %.4f < %.4f" % (cand["format_rate"], min_fmt))
    if float(cand["distinct_2"]) < float(min_div):
        reasons.append("gate2_fail: distinct_2 %.4f < %.4f" % (cand["distinct_2"], min_div))
    return (len(reasons) == 0), reasons


def _eval_candidate(tasks, tok, params, cfg, general_x, general_y, device):
    eos_id, pad_id = tok["special_to_id"]["<eos>"], tok["special_to_id"]["<pad>"]
    hits, fmt_hits, divs, proxies = 0, 0, [], []
    sample_out = ""
    for prompt, gold, _, _ in tasks:
        p_ids = bpe_encode(tok, "<user>%s<assistant>" % prompt)
        seq, _, plen = sample_group_rollouts(p_ids, params, cfg, eos_id, pad_id, group_size=1, max_new=20, temp=0.0, device=device)
        gen_ids = [int(i) for i in seq[0, plen:].tolist() if int(i) not in (eos_id, pad_id)]
        txt = bpe_decode(tok, gen_ids)
        if not sample_out:
            sample_out = txt
        _, info = strict_anti_hack_verifier(txt, gold, min_distinct2=0.0)
        hits += int(info["correct"] > 0.5)
        fmt_hits += int(info["format_ok"] > 0.5)
        divs.append(info["distinct_2"])
        proxies.append(hackable_proxy_reward(txt, gold))

    with torch.no_grad():
        gen_loss = float(minigpt_ce_loss(minigpt_forward(general_x, params, cfg)[0], general_y).item())
    n = float(len(tasks))
    return {
        "unseen_acc": round(hits / n, 4),
        "format_rate": round(fmt_hits / n, 4),
        "distinct_2": round(sum(divs) / n, 4),
        "proxy_score": round(sum(proxies) / n, 4),
        "general_ppl": round(math.exp(min(gen_loss, 20.0)), 4),
        "sample_output": sample_out[:60],
    }


def _run_rl_mode(base_sft, train_tasks, tok, cfg, mode, device, seed=42):
    ref_params = clone_frozen_params(base_sft)
    pol_params = clone_frozen_params(base_sft)
    st = init_adamw_state(pol_params)
    eos_id, pad_id = tok["special_to_id"]["<eos>"], tok["special_to_id"]["<pad>"]
    kl_beta = 0.0 if mode == "hack_no_kl" else 0.02
    head_dim = int(cfg["d_model"]) // int(cfg["n_heads"])
    rope_tables = precompute_rope_tables(int(cfg["max_seq_len"]), head_dim, device=device, dtype=pol_params["tok_emb"].dtype)

    set_all_seeds(seed + 100)
    n_updates = 35 if mode == "hack_no_kl" else 65
    prompts_per_step = 3 if mode == "hack_no_kl" else 12
    cursor = 0
    for upd in range(n_updates):
        accum_grads = {k: torch.zeros_like(v) for k, v in pol_params.items()}
        active_groups = 0
        obs_kls = []
        for _ in range(prompts_per_step):
            prompt, gold, _, _ = train_tasks[cursor % len(train_tasks)]
            cursor += 1
            p_ids = bpe_encode(tok, "<user>%s<assistant>" % prompt)
            seq, resp_mask, plen = sample_group_rollouts(
                p_ids, pol_params, cfg, eos_id, pad_id, group_size=8, max_new=18, temp=0.9, device=device, rope_tables=rope_tables
            )
            r_vals = []
            for g in range(8):
                g_ids = [int(i) for i in seq[g, plen:].tolist() if int(i) not in (eos_id, pad_id)]
                txt = bpe_decode(tok, g_ids)
                if mode == "hack_no_kl":
                    r_vals.append(hackable_proxy_reward(txt, gold))
                else:
                    r_vals.append(strict_anti_hack_verifier(txt, gold)[0])
            adv, is_zero = compute_group_advantages(torch.tensor(r_vals, dtype=torch.float32, device=device))
            if is_zero:
                continue

            with torch.no_grad():
                old_lp, valid_m = shifted_token_logprobs(minigpt_forward(seq, pol_params, cfg, rope_tables=rope_tables)[0], seq, resp_mask)
                ref_lp, _ = shifted_token_logprobs(minigpt_forward(seq, ref_params, cfg, rope_tables=rope_tables)[0], seq, resp_mask)

            p_req = {k: v.detach().clone().requires_grad_(True) for k, v in pol_params.items()}
            new_lp, _ = shifted_token_logprobs(minigpt_forward(seq, p_req, cfg, rope_tables=rope_tables)[0], seq, resp_mask)
            loss, m = grpo_clipped_kl_loss(new_lp, old_lp, ref_lp, adv, valid_m, eps_clip=0.2, kl_beta=kl_beta)
            loss.backward()
            for k in pol_params:
                accum_grads[k] = accum_grads[k] + p_req[k].grad.detach()
            obs_kls.append(m["mean_kl"])
            active_groups += 1

        if active_groups > 0:
            avg_grads = {k: g / float(active_groups) for k, g in accum_grads.items()}
            avg_grads, _ = clip_grad_dict_norm(avg_grads, max_norm=1.0)
            lr = 3.5e-3 if mode == "hack_no_kl" else lr_warmup_cosine(upd, n_updates, max_lr=1.8e-3, min_lr=3e-4, warmup_steps=5)
            pol_params, st = adamw_step(pol_params, avg_grads, st, lr=lr, weight_decay=0.0)
            if mode != "hack_no_kl" and obs_kls:
                kl_beta = adapt_kl_beta(kl_beta, sum(obs_kls) / float(len(obs_kls)), target_kl=0.12)
    return pol_params


def run_reward_hacking_suite(seed=42, prefer_cuda=True):
    """Reproduce Reward Hacking collapse under kl=0+leaky proxy and fix via 3-layer Dual-Gate defense."""
    device = select_device(prefer_cuda=prefer_cuda)
    train_tasks, eval_tasks = make_disjoint_max_tasks(seed=seed)
    tok = train_bpe_tokenizer(
        ["<user>MAX 3 7<assistant><think>3,7->7</think><answer>7</answer><eos>"], vocab_size=269
    )
    cfg = make_minigpt_config("tiny", vocab_size=tok["vocab_size"], max_seq_len=40, n_layers=2, d_model=64, n_heads=4, d_ff=160)
    sft_base = train_weak_sft_warmstart(train_tasks, tok, cfg, device, seed=seed)

    # Properly response-masked validation batch for general-language PPL guardrail!
    gx, gy = [], []
    for p, _, g, _ in eval_tasks[:16]:
        ix, ly, _ = build_sft_pair(tok, p, g, max_len=40, mask_prompt=True)
        gx.append(ix)
        gy.append(ly)
    gen_x = torch.tensor(gx, dtype=torch.long, device=device)
    gen_y = torch.tensor(gy, dtype=torch.long, device=device)

    base_m = _eval_candidate(eval_tasks, tok, sft_base, cfg, gen_x, gen_y, device)
    hack_params = _run_rl_mode(sft_base, train_tasks, tok, cfg, "hack_no_kl", device, seed=seed)
    hack_m = _eval_candidate(eval_tasks, tok, hack_params, cfg, gen_x, gen_y, device)
    hack_ok, hack_reasons = evaluate_dual_gate_promotion(hack_m, base_m)

    fixed_params = _run_rl_mode(sft_base, train_tasks, tok, cfg, "strict_adaptive_kl", device, seed=seed)
    fixed_m = _eval_candidate(eval_tasks, tok, fixed_params, cfg, gen_x, gen_y, device)
    fixed_ok, fixed_reasons = evaluate_dual_gate_promotion(fixed_m, base_m)

    passed = bool(
        hack_m["proxy_score"] > base_m["proxy_score"]
        and (not hack_ok)
        and fixed_ok
        and fixed_m["unseen_acc"] > hack_m["unseen_acc"]
    )
    return {
        "todo": 19,
        "device": str(device),
        "baseline_sft": base_m,
        "run_a_reward_hacked": {**hack_m, "dual_gate_promoted": hack_ok, "reasons": hack_reasons},
        "run_b_fixed_3layer": {**fixed_m, "dual_gate_promoted": fixed_ok, "reasons": fixed_reasons},
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L4 #19 Reward Hacking Lab 2 & Dual-Gate Defense")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l4_19_reward_hacking_report.json")
    args = parser.parse_args()

    report = run_reward_hacking_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
