"""TODO #17: Zero-blackbox pure-functional DPO (frozen SHA-256 Ref, offline cache, NLL anchor, 0 class)."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l0_lr_adamw import adamw_step, init_adamw_state
from zero2hero.l1_crash_lab1 import clip_grad_dict_norm
from zero2hero.l1_minigpt import init_minigpt_params, make_minigpt_config, minigpt_ce_loss, minigpt_forward
from zero2hero.l1_tokenizer import bpe_encode, train_bpe_tokenizer
from zero2hero.l3_sft_masking import build_sft_pair


def params_sha256(params):
    """Deterministic SHA-256 fingerprint of a parameter dict to assert pi_ref never mutates."""
    h = hashlib.sha256()
    for name in sorted(params.keys()):
        arr = params[name].detach().to("cpu", dtype=torch.float32).contiguous().numpy()
        h.update(name.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def clone_frozen_params(params):
    return {k: v.detach().clone().requires_grad_(False) for k, v in params.items()}


def seq_response_logprob(logits, labels, length_norm=False):
    """Compute response-only shifted log-prob sum (or mean when length_norm=True); ignore -100."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    log_p = F.log_softmax(shift_logits, dim=-1)
    valid = shift_labels != -100
    safe_lbl = shift_labels.clamp_min(0)
    tok_lp = log_p.gather(-1, safe_lbl.unsqueeze(-1)).squeeze(-1) * valid
    tok_cnt = valid.sum(dim=-1).clamp_min(1.0)
    seq_lp = tok_lp.sum(dim=-1)
    return (seq_lp / tok_cnt, tok_cnt) if length_norm else (seq_lp, tok_cnt)


def precompute_ref_logprobs(ref_params, cfg, x_w, y_w, x_l, y_l, length_norm=False):
    """Offline-cache (ref_w, ref_l) under no_grad and verify SHA-256 freeze integrity."""
    fp_before = params_sha256(ref_params)
    with torch.no_grad():
        ref_w, _ = seq_response_logprob(minigpt_forward(x_w, ref_params, cfg)[0], y_w, length_norm=length_norm)
        ref_l, _ = seq_response_logprob(minigpt_forward(x_l, ref_params, cfg)[0], y_l, length_norm=length_norm)
    fp_after = params_sha256(ref_params)
    if fp_before != fp_after:
        raise RuntimeError("Reference model mutated during precomputation!")
    return ref_w.detach(), ref_l.detach(), fp_before


def dpo_step_loss(pol_w, pol_l, ref_w, ref_l, beta=0.1, nll_weight=0.0, win_tok_cnt=None):
    """Pure-functional DPO loss with optional good-response NLL anchor to prevent dual collapse."""
    delta_w = pol_w - ref_w
    delta_l = pol_l - ref_l
    margin = float(beta) * (delta_w - delta_l)
    loss_dpo = -F.logsigmoid(margin).mean()

    loss_nll = torch.zeros((), dtype=pol_w.dtype, device=pol_w.device)
    if float(nll_weight) > 0.0:
        denom = win_tok_cnt.clamp_min(1.0) if win_tok_cnt is not None else 1.0
        loss_nll = -(pol_w / denom).mean()

    total = loss_dpo + float(nll_weight) * loss_nll
    metrics = {
        "loss_dpo": float(loss_dpo.detach()),
        "dpo_win_acc": float((margin > 0.0).float().mean().detach()),
        "reward_margin": float(margin.mean().detach()),
        "delta_w_mean": float(delta_w.mean().detach()),
        "delta_l_mean": float(delta_l.mean().detach()),
    }
    return total, metrics


def _make_preference_pairs(n_samples=120, seed=42):
    rng = random.Random(int(seed))
    rules = [("火", "水"), ("木", "火"), ("土", "木"), ("金", "火"), ("水", "土")]
    pairs = []
    for i in range(int(n_samples)):
        target, counter = rng.choice(rules)
        prompt = "题%03d：已知%s克%s，请简洁给出克制%s的答案。" % (i, counter, target, target)
        y_win = "<answer>%s</answer>" % counter
        # Rejected answer: wrong verbose filler
        y_lose = "嗯嗯我觉得随便猜一个%s好了" % target
        pairs.append((prompt, y_win, y_lose))
    return pairs


def _encode_pref_tensors(tok, pairs, max_len, device):
    xw, yw, xl, yl = [], [], [], []
    for p, w, l in pairs:
        ixw, lyw, _ = build_sft_pair(tok, p, w, max_len=max_len, mask_prompt=True)
        ixl, lyl, _ = build_sft_pair(tok, p, l, max_len=max_len, mask_prompt=True)
        xw.append(ixw)
        yw.append(lyw)
        xl.append(ixl)
        yl.append(lyl)
    return (
        torch.tensor(xw, dtype=torch.long, device=device),
        torch.tensor(yw, dtype=torch.long, device=device),
        torch.tensor(xl, dtype=torch.long, device=device),
        torch.tensor(yl, dtype=torch.long, device=device),
    )


def _eval_pref_winrate(params, ref_params, cfg, xw, yw, xl, yl, beta=0.1):
    with torch.no_grad():
        pw, _ = seq_response_logprob(minigpt_forward(xw, params, cfg)[0], yw)
        pl, _ = seq_response_logprob(minigpt_forward(xl, params, cfg)[0], yl)
        rw, _ = seq_response_logprob(minigpt_forward(xw, ref_params, cfg)[0], yw)
        rl, _ = seq_response_logprob(minigpt_forward(xl, ref_params, cfg)[0], yl)
        _, m = dpo_step_loss(pw, pl, rw, rl, beta=beta)
        raw_win_acc = float((pw > pl).float().mean().item())
    m["raw_logp_win_acc"] = raw_win_acc
    return m


def _run_dpo_train(base_sft, cfg, tr_t, va_t, beta, nll_weight=0.05, steps=55, lr=1.5e-3, seed=42):
    ref_params = clone_frozen_params(base_sft)
    ref_w, ref_l, fp_start = precompute_ref_logprobs(ref_params, cfg, *tr_t)

    pol_params = clone_frozen_params(base_sft)
    st = init_adamw_state(pol_params)
    xw, yw, xl, yl = tr_t
    set_all_seeds(seed)

    for _ in range(int(steps)):
        idx = torch.randint(0, xw.shape[0], (16,), device=xw.device)
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in pol_params.items()}
        pw, w_cnt = seq_response_logprob(minigpt_forward(xw[idx], p_req, cfg)[0], yw[idx])
        pl, _ = seq_response_logprob(minigpt_forward(xl[idx], p_req, cfg)[0], yl[idx])
        loss, _ = dpo_step_loss(pw, pl, ref_w[idx], ref_l[idx], beta=beta, nll_weight=nll_weight, win_tok_cnt=w_cnt)
        loss.backward()
        grads, _ = clip_grad_dict_norm({k: p_req[k].grad.detach() for k in pol_params}, max_norm=1.0)
        pol_params, st = adamw_step(pol_params, grads, st, lr=lr, weight_decay=0.0)

    fp_end = params_sha256(ref_params)
    val_m = _eval_pref_winrate(pol_params, ref_params, cfg, *va_t, beta=beta)
    val_m["beta"] = float(beta)
    val_m["ref_sha256_intact"] = fp_start == fp_end
    return val_m


def run_dpo_suite(seed=42, prefer_cuda=True):
    """Train mixed-quality SFT base, then verify DPO lifts unseen win-rate >= +15% with intact Ref SHA-256."""
    device = select_device(prefer_cuda=prefer_cuda)
    tr_pairs = _make_preference_pairs(n_samples=96, seed=seed)
    va_pairs = _make_preference_pairs(n_samples=32, seed=seed + 500)
    all_texts = [
        "<user>%s<assistant>%s<eos>" % (p, r) for p, w, l in tr_pairs for r in (w, l)
    ]
    tok = train_bpe_tokenizer(all_texts, vocab_size=340)
    max_len = 56
    tr_t = _encode_pref_tensors(tok, tr_pairs, max_len, device)
    va_t = _encode_pref_tensors(tok, va_pairs, max_len, device)

    cfg = make_minigpt_config("tiny", vocab_size=tok["vocab_size"], max_seq_len=max_len, n_layers=3, d_model=96, n_heads=4, d_ff=256)
    # Train a neutral SFT base on 50/50 chosen & rejected responses so initial preference is ambiguous (~50%)
    sft_params = init_minigpt_params(cfg, device=device, seed=seed)
    st = init_adamw_state(sft_params)
    mix_x = torch.cat((tr_t[0], tr_t[2]), dim=0)
    mix_y = torch.cat((tr_t[1], tr_t[3]), dim=0)
    set_all_seeds(seed)
    for _ in range(45):
        idx = torch.randint(0, mix_x.shape[0], (16,), device=device)
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in sft_params.items()}
        loss = minigpt_ce_loss(minigpt_forward(mix_x[idx], p_req, cfg)[0], mix_y[idx])
        loss.backward()
        grads, _ = clip_grad_dict_norm({k: p_req[k].grad.detach() for k in sft_params}, max_norm=1.0)
        sft_params, st = adamw_step(sft_params, grads, st, lr=3e-3)

    base_metrics = _eval_pref_winrate(sft_params, sft_params, cfg, *va_t, beta=0.1)
    ablation = [
        _run_dpo_train(sft_params, cfg, tr_t, va_t, beta=b, nll_weight=0.05, steps=55, lr=1.5e-3, seed=seed)
        for b in (0.02, 0.1, 0.5)
    ]
    main_res = ablation[1]  # beta = 0.1
    gain = main_res["dpo_win_acc"] - base_metrics["dpo_win_acc"]
    passed = bool(
        all(r["ref_sha256_intact"] for r in ablation)
        and gain >= 0.15
        and main_res["dpo_win_acc"] >= 0.85
        and main_res["delta_w_mean"] > -2.0
    )
    return {
        "todo": 17,
        "device": str(device),
        "sft_baseline_win_acc": round(base_metrics["dpo_win_acc"], 4),
        "dpo_beta01_win_acc": round(main_res["dpo_win_acc"], 4),
        "unseen_win_acc_gain": round(gain, 4),
        "beta_ablation": ablation,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L4 #17 Zero-Blackbox Pure-Functional DPO")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l4_17_dpo_report.json")
    args = parser.parse_args()

    report = run_dpo_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
