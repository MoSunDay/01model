"""TODO #18: Pure-functional GRPO / RLVR (group rollout G=8, verifier, zero-var skip, Schulman k3 KL, 0 class)."""

import argparse
import json
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l0_lr_adamw import adamw_step, init_adamw_state, lr_warmup_cosine
from zero2hero.l1_attention_rope import precompute_rope_tables
from zero2hero.l1_crash_lab1 import clip_grad_dict_norm
from zero2hero.l1_minigpt import init_minigpt_params, make_minigpt_config, minigpt_ce_loss, minigpt_forward
from zero2hero.l1_tokenizer import bpe_decode, bpe_encode, train_bpe_tokenizer
from zero2hero.l3_sft_masking import build_sft_pair
from zero2hero.l4_dpo import clone_frozen_params

_FMT_RE = re.compile(r"^\s*<think>(.+?)</think>\s*<answer>(.+?)</answer>\s*$", re.DOTALL)
_ANS_RE = re.compile(r"<answer>(.+?)</answer>", re.DOTALL)


def verify_reasoning_response(text, gold_answer):
    """Deterministic verifiable rule judge (RLVR): exact answer +1.0, strict format +0.2."""
    fmt_m = _FMT_RE.match(text)
    format_ok = fmt_m is not None
    ans_m = fmt_m if format_ok else _ANS_RE.search(text)
    pred = ans_m.group(2 if format_ok else 1).strip() if ans_m else ""
    correct = pred == str(gold_answer).strip()
    reward = (1.0 if correct else 0.0) + (0.2 if format_ok else 0.0)
    return reward, {"correct": float(correct), "format_ok": float(format_ok), "pred": pred}


def compute_group_advantages(rewards, eps=1e-6):
    """Group-relative normalized advantage with explicit zero-variance group auto-skip."""
    mean_r = rewards.mean()
    std_r = rewards.std(unbiased=False)
    if float(std_r.item()) < float(eps):
        return torch.zeros_like(rewards), True
    return (rewards - mean_r) / (std_r + float(eps)), False


def shifted_token_logprobs(logits, token_ids, response_mask):
    """Extract shifted per-token log-probs over the generated response region only."""
    log_p = F.log_softmax(logits[:, :-1, :], dim=-1)
    tok_lp = log_p.gather(-1, token_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    valid = response_mask[:, 1:].to(logits.dtype)
    return tok_lp * valid, valid


def grpo_clipped_kl_loss(new_lp, old_lp, ref_lp, adv, valid_mask, eps_clip=0.2, kl_beta=0.04):
    """GRPO clipped surrogate objective + Schulman k3 strictly non-negative KL estimator."""
    adv_2d = adv.unsqueeze(-1)
    log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    surr1 = ratio * adv_2d
    surr2 = torch.clamp(ratio, 1.0 - float(eps_clip), 1.0 + float(eps_clip)) * adv_2d
    policy_obj = torch.minimum(surr1, surr2)

    log_r = (ref_lp - new_lp).clamp(-10.0, 10.0)
    kl_tok = torch.exp(log_r) - log_r - 1.0

    denom = valid_mask.sum().clamp_min(1.0)
    loss = -((policy_obj - float(kl_beta) * kl_tok) * valid_mask).sum() / denom
    mean_kl = float((kl_tok * valid_mask).sum().detach() / denom.detach())
    return loss, {"loss_grpo": float(loss.detach()), "mean_kl": mean_kl}


def make_disjoint_max_tasks(seed=42):
    """Build all 72 ordered pairs (a != b) of digits 1..9 split strictly disjoint: 48 train / 24 unseen eval."""
    pairs = [(a, b) for a in range(1, 10) for b in range(1, 10) if a != b]
    rng = random.Random(int(seed))
    rng.shuffle(pairs)

    def _fmt(ps):
        out = []
        for a, b in ps:
            hi, lo = str(max(a, b)), str(min(a, b))
            prompt = "MAX %d %d" % (a, b)
            good = "<think>%d,%d->%s</think><answer>%s</answer>" % (a, b, hi, hi)
            bad = "<think>%d,%d->%s</think><answer>%s</answer>" % (a, b, lo, lo)
            out.append((prompt, hi, good, bad))
        return out

    return _fmt(pairs[:48]), _fmt(pairs[48:])


def sample_group_rollouts(prompt_ids, params, cfg, eos_id, pad_id, group_size=8, max_new=14, temp=0.9, device=None, rope_tables=None):
    """Sample G parallel completions for one prompt under no_grad."""
    p_len = len(prompt_ids)
    seq = torch.tensor([prompt_ids] * int(group_size), dtype=torch.long, device=device)
    finished = torch.zeros(int(group_size), dtype=torch.bool, device=device)
    if rope_tables is None:
        head_dim = int(cfg["d_model"]) // int(cfg["n_heads"])
        rope_tables = precompute_rope_tables(int(cfg["max_seq_len"]), head_dim, device=device, dtype=params["tok_emb"].dtype)

    with torch.no_grad():
        for _ in range(int(max_new)):
            logits = minigpt_forward(seq[:, -int(cfg["max_seq_len"]) :], params, cfg, rope_tables=rope_tables)[0][:, -1, :]
            if float(temp) <= 1e-5:
                nxt = torch.argmax(logits, dim=-1)
            else:
                probs = F.softmax(logits / float(temp), dim=-1)
                nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
            nxt = torch.where(finished, torch.full_like(nxt, int(pad_id)), nxt)
            seq = torch.cat((seq, nxt.unsqueeze(1)), dim=1)
            finished = finished | (nxt == int(eos_id))
            if bool(finished.all().item()):
                break

    resp_mask = torch.zeros_like(seq, dtype=torch.float32)
    for g in range(int(group_size)):
        for t in range(p_len, int(seq.shape[1])):
            tid = int(seq[g, t].item())
            if tid == int(pad_id):
                break
            resp_mask[g, t] = 1.0
            if tid == int(eos_id):
                break
    return seq, resp_mask, p_len


def eval_pass_at_1(tasks, tok, params, cfg, device, verifier_fn=verify_reasoning_response):
    eos_id, pad_id = tok["special_to_id"]["<eos>"], tok["special_to_id"]["<pad>"]
    hits, fmt_hits = 0, 0
    for prompt, gold, _, _ in tasks:
        p_ids = bpe_encode(tok, "<user>%s<assistant>" % prompt)
        seq, _, plen = sample_group_rollouts(p_ids, params, cfg, eos_id, pad_id, group_size=1, max_new=14, temp=0.0, device=device)
        gen_ids = [int(i) for i in seq[0, plen:].tolist() if int(i) not in (eos_id, pad_id)]
        text = bpe_decode(tok, gen_ids)
        _, info = verifier_fn(text, gold)
        hits += int(info.get("correct", 0.0) > 0.5)
        fmt_hits += int(info.get("format_ok", 0.0) > 0.5)
    n = float(max(1, len(tasks)))
    return {"pass_at_1": round(hits / n, 4), "format_rate": round(fmt_hits / n, 4)}


def train_weak_sft_warmstart(train_tasks, tok, cfg, device, seed=42):
    """Train a 50%-noisy SFT teacher warm-start so SFT learns format & both candidate answers (~50% ceiling)."""
    max_len = int(cfg["max_seq_len"])
    xs, ys = [], []
    for i, (prompt, _, good_resp, bad_resp) in enumerate(train_tasks):
        resp = good_resp if (i % 2 == 0) else bad_resp
        ix, ly, _ = build_sft_pair(tok, prompt, resp, max_len=max_len, mask_prompt=True)
        xs.append(ix)
        ys.append(ly)
    x_t, y_t = torch.tensor(xs, device=device), torch.tensor(ys, device=device)

    params = init_minigpt_params(cfg, device=device, seed=seed)
    st = init_adamw_state(params)
    set_all_seeds(seed)
    for _ in range(95):
        idx = torch.randint(0, x_t.shape[0], (16,), device=device)
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        loss = minigpt_ce_loss(minigpt_forward(x_t[idx], p_req, cfg)[0], y_t[idx])
        loss.backward()
        grads, _ = clip_grad_dict_norm({k: p_req[k].grad.detach() for k in params}, max_norm=1.0)
        params, st = adamw_step(params, grads, st, lr=4e-3)
    return params


def run_grpo_rlvr_suite(seed=42, prefer_cuda=True):
    """Run GRPO / RLVR (G=8) on strictly unseen MAX(a,b) pairs and surpass noisy SFT teacher by >= +10%."""
    device = select_device(prefer_cuda=prefer_cuda)
    train_tasks, eval_tasks = make_disjoint_max_tasks(seed=seed)
    tok = train_bpe_tokenizer(
        ["<user>MAX 3 7<assistant><think>3,7->7</think><answer>7</answer><eos>"], vocab_size=269
    )
    cfg = make_minigpt_config("tiny", vocab_size=tok["vocab_size"], max_seq_len=40, n_layers=2, d_model=64, n_heads=4, d_ff=160)

    sft_params = train_weak_sft_warmstart(train_tasks, tok, cfg, device, seed=seed)
    sft_eval = eval_pass_at_1(eval_tasks, tok, sft_params, cfg, device)

    ref_params = clone_frozen_params(sft_params)
    pol_params = clone_frozen_params(sft_params)
    st = init_adamw_state(pol_params)
    eos_id, pad_id = tok["special_to_id"]["<eos>"], tok["special_to_id"]["<pad>"]

    zero_var_skips = 0
    kl_values = []
    head_dim = int(cfg["d_model"]) // int(cfg["n_heads"])
    rope_tables = precompute_rope_tables(int(cfg["max_seq_len"]), head_dim, device=device, dtype=pol_params["tok_emb"].dtype)
    set_all_seeds(seed + 100)
    n_updates = 65
    prompts_per_step = 12
    cursor = 0
    for upd in range(n_updates):
        accum_grads = {k: torch.zeros_like(v) for k, v in pol_params.items()}
        active_groups = 0
        for _ in range(prompts_per_step):
            prompt, gold, _, _ = train_tasks[cursor % len(train_tasks)]
            cursor += 1
            p_ids = bpe_encode(tok, "<user>%s<assistant>" % prompt)
            seq, resp_mask, plen = sample_group_rollouts(
                p_ids, pol_params, cfg, eos_id, pad_id, group_size=8, max_new=14, temp=0.9, device=device, rope_tables=rope_tables
            )
            rewards_list = []
            for g in range(8):
                g_ids = [int(i) for i in seq[g, plen:].tolist() if int(i) not in (eos_id, pad_id)]
                r_val, _ = verify_reasoning_response(bpe_decode(tok, g_ids), gold)
                rewards_list.append(r_val)
            rewards = torch.tensor(rewards_list, dtype=torch.float32, device=device)
            adv, is_zero = compute_group_advantages(rewards)
            if is_zero:
                zero_var_skips += 1
                continue

            with torch.no_grad():
                old_lp, valid_m = shifted_token_logprobs(minigpt_forward(seq, pol_params, cfg, rope_tables=rope_tables)[0], seq, resp_mask)
                ref_lp, _ = shifted_token_logprobs(minigpt_forward(seq, ref_params, cfg, rope_tables=rope_tables)[0], seq, resp_mask)

            p_req = {k: v.detach().clone().requires_grad_(True) for k, v in pol_params.items()}
            new_lp, _ = shifted_token_logprobs(minigpt_forward(seq, p_req, cfg, rope_tables=rope_tables)[0], seq, resp_mask)
            loss, m = grpo_clipped_kl_loss(new_lp, old_lp, ref_lp, adv, valid_m, eps_clip=0.2, kl_beta=0.02)
            loss.backward()
            for k in pol_params:
                accum_grads[k] = accum_grads[k] + p_req[k].grad.detach()
            kl_values.append(m["mean_kl"])
            active_groups += 1

        if active_groups > 0:
            avg_grads = {k: g / float(active_groups) for k, g in accum_grads.items()}
            avg_grads, _ = clip_grad_dict_norm(avg_grads, max_norm=1.0)
            lr = lr_warmup_cosine(upd, n_updates, max_lr=1.8e-3, min_lr=3e-4, warmup_steps=5)
            pol_params, st = adamw_step(pol_params, avg_grads, st, lr=lr, weight_decay=0.0)

    grpo_eval = eval_pass_at_1(eval_tasks, tok, pol_params, cfg, device)
    gain = round(grpo_eval["pass_at_1"] - sft_eval["pass_at_1"], 4)
    min_kl = min(kl_values) if kl_values else 0.0
    passed = bool(gain >= 0.10 and min_kl >= -1e-7 and grpo_eval["format_rate"] >= 0.90)
    return {
        "todo": 18,
        "device": str(device),
        "sft_baseline": sft_eval,
        "grpo_rlvr": grpo_eval,
        "pass_at_1_gain": gain,
        "zero_var_skips": zero_var_skips,
        "min_k3_kl": round(min_kl, 6),
        "mean_k3_kl": round(sum(kl_values) / float(max(1, len(kl_values))), 6),
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L4 #18 GRPO / RLVR Verifiable Reasoning")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l4_18_grpo_rlvr_report.json")
    args = parser.parse_args()

    report = run_grpo_rlvr_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
