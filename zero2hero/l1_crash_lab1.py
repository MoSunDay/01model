"""TODO #08: Reproducible Three-Crash Lab 1 (NaN explosion, vanishing grad, mask leak) + fixes (0 class)."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l0_lr_adamw import adamw_step, init_adamw_state, lr_warmup_cosine
from zero2hero.l1_attention_rope import rmsnorm
from zero2hero.l1_minigpt import init_minigpt_params, make_minigpt_config, minigpt_ce_loss, minigpt_forward


def clip_grad_dict_norm(grads, max_norm=1.0):
    """Pure-functional global L2 gradient norm clipping."""
    sq_sum = sum(float((g.to(torch.float32) ** 2).sum().item()) for g in grads.values())
    total_norm = math.sqrt(sq_sum)
    if total_norm > float(max_norm) and total_norm > 0.0:
        scale = float(max_norm) / (total_norm + 1e-6)
        return {k: g * scale for k, g in grads.items()}, total_norm
    return grads, total_norm


def lab_crash1_nan_explosion(device, seed=42):
    """Crash 1: Oversized init + no QK-Norm + huge LR -> NaN/Inf; Fixed: normal init + QK-Norm + clip."""
    cfg_bad = make_minigpt_config("tiny", vocab_size=64, max_seq_len=32, n_layers=2, use_qk_norm=False)
    p_bad = {k: v * 20.0 for k, v in init_minigpt_params(cfg_bad, device=device, seed=seed).items()}
    set_all_seeds(seed)
    x = torch.randint(0, 64, (4, 24), device=device)

    bad_exploded = False
    bad_last_loss = 0.0
    for _ in range(15):
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in p_bad.items()}
        logits, _ = minigpt_forward(x, p_req, cfg_bad)
        loss = minigpt_ce_loss(logits, x)
        lv = float(loss.item())
        bad_last_loss = lv
        if not math.isfinite(lv) or lv > 1e4:
            bad_exploded = True
            break
        loss.backward()
        p_bad = {k: p_bad[k] - 5.0 * p_req[k].grad.detach() for k in p_bad}

    cfg_ok = make_minigpt_config("tiny", vocab_size=64, max_seq_len=32, n_layers=2, use_qk_norm=True)
    p_ok = init_minigpt_params(cfg_ok, device=device, seed=seed)
    st = init_adamw_state(p_ok)
    losses_ok = []
    for step in range(40):
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in p_ok.items()}
        logits, _ = minigpt_forward(x, p_req, cfg_ok)
        loss = minigpt_ce_loss(logits, x)
        loss.backward()
        grads = {k: p_req[k].grad.detach() for k in p_ok}
        grads, _ = clip_grad_dict_norm(grads, max_norm=1.0)
        lr = lr_warmup_cosine(step, 40, max_lr=4e-3, min_lr=4e-4, warmup_steps=8)
        p_ok, st = adamw_step(p_ok, grads, st, lr=lr)
        losses_ok.append(float(loss.item()))

    return {
        "bad_exploded": bad_exploded,
        "bad_last_loss": "nan_or_inf" if not math.isfinite(bad_last_loss) else round(bad_last_loss, 4),
        "fixed_init_loss": round(losses_ok[0], 4),
        "fixed_final_loss": round(losses_ok[-1], 4),
        "passed": bool(bad_exploded and math.isfinite(losses_ok[-1]) and losses_ok[-1] < losses_ok[0] * 0.5),
    }


def lab_crash2_vanishing_gradient(device, seed=42):
    """Crash 2: 18-layer plain sigmoid stack vanishes shallow grads; Fixed: RMSNorm + Residual highway."""
    set_all_seeds(seed)
    depth, dim = 18, 32
    x = torch.randn(8, dim, device=device)
    target = torch.randn(8, dim, device=device)

    w_plain = [(torch.randn(dim, dim, device=device) * 0.5).requires_grad_(True) for _ in range(depth)]
    h = x
    for w in w_plain:
        h = torch.sigmoid(h @ w)
    F.mse_loss(h, target).backward()
    plain_first = float(w_plain[0].grad.norm().item())
    plain_last = float(w_plain[-1].grad.norm().item())
    plain_ratio = plain_first / max(plain_last, 1e-12)

    set_all_seeds(seed)
    w_res = [(torch.randn(dim, dim, device=device) * (0.2 / math.sqrt(depth))).requires_grad_(True) for _ in range(depth)]
    g_ln = [torch.ones(dim, device=device, requires_grad=True) for _ in range(depth)]
    h = x
    for w, ln in zip(w_res, g_ln):
        h = h + F.gelu(rmsnorm(h, ln) @ w)
    F.mse_loss(h, target).backward()
    res_first = float(w_res[0].grad.norm().item())
    res_last = float(w_res[-1].grad.norm().item())
    res_ratio = res_first / max(res_last, 1e-12)

    return {
        "plain_first_to_last_grad_ratio": plain_ratio,
        "residual_first_to_last_grad_ratio": round(res_ratio, 4),
        "passed": bool(plain_ratio < 1e-4 and res_ratio > 0.2),
    }


def lab_crash3_mask_leakage(device, seed=42):
    """Crash 3: Flipped causal mask leaks future tokens and memorizes random noise!"""
    set_all_seeds(seed)
    x = torch.randint(0, 32, (8, 16), device=device)

    def _probe(invert_bug):
        cfg = make_minigpt_config("tiny", vocab_size=32, max_seq_len=32, n_layers=2, invert_mask_bug=invert_bug)
        params = init_minigpt_params(cfg, device=device, seed=seed)
        x_alt = x.clone()
        x_alt[:, 8:] = (x_alt[:, 8:] + 7) % 32
        with torch.no_grad():
            l1, _ = minigpt_forward(x, params, cfg)
            l2, _ = minigpt_forward(x_alt, params, cfg)
        prefix_diff = float((l1[:, :8, :] - l2[:, :8, :]).abs().max().item())
        return prefix_diff

    leaky_diff = _probe(invert_bug=True)
    fixed_diff = _probe(invert_bug=False)
    return {
        "leaky_future_mutation_diff": round(leaky_diff, 6),
        "fixed_future_mutation_diff": fixed_diff,
        "passed": bool(leaky_diff > 1e-2 and fixed_diff < 1e-6),
    }


def run_crash_lab1_suite(seed=42, prefer_cuda=True):
    device = select_device(prefer_cuda=prefer_cuda)
    c1 = lab_crash1_nan_explosion(device, seed=seed)
    c2 = lab_crash2_vanishing_gradient(device, seed=seed)
    c3 = lab_crash3_mask_leakage(device, seed=seed)
    return {
        "todo": 8,
        "device": str(device),
        "crash1_nan_explosion": c1,
        "crash2_vanishing_grad": c2,
        "crash3_mask_leakage": c3,
        "passed": bool(c1["passed"] and c2["passed"] and c3["passed"]),
    }


def main():
    parser = argparse.ArgumentParser(description="L1 #08 Three-Crash Debug Lab 1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l1_08_crash_lab1_report.json")
    args = parser.parse_args()

    report = run_crash_lab1_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
