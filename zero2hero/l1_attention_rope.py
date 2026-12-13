"""TODO #06: Pure-functional RMSNorm, RoPE, and Causal Multi-Head Self-Attention (0 class)."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from zero2hero.l0_env_check import select_device, set_all_seeds


def rmsnorm(x, weight, eps=1e-6):
    """Pure-functional RMSNorm: x / sqrt(mean(x^2) + eps) * weight."""
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (xf * inv_rms).to(orig_dtype) * weight


def precompute_rope_tables(max_seq_len, head_dim, theta=10000.0, device=None, dtype=torch.float32):
    """Precompute RoPE cos/sin tables of shape [max_seq_len, head_dim // 2]."""
    half = int(head_dim) // 2
    freqs = 1.0 / (float(theta) ** (torch.arange(0, half, device=device, dtype=torch.float32) * 2.0 / float(head_dim)))
    positions = torch.arange(int(max_seq_len), device=device, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    return torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)


def apply_rope(x, cos_tab, sin_tab, pos_offset=0):
    """Apply RoPE with absolute starting offset pos_offset to x: [B, H, T_new, Dh]."""
    t_new = int(x.shape[2])
    cos = cos_tab[pos_offset : pos_offset + t_new].to(x.dtype).unsqueeze(0).unsqueeze(0)
    sin = sin_tab[pos_offset : pos_offset + t_new].to(x.dtype).unsqueeze(0).unsqueeze(0)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def init_mha_params(d_model, n_heads, device=None, seed=42, proj_scale=1.0, use_qk_norm=True):
    """Initialize pure-functional Multi-Head Attention weight dict (with optional QK-Norm scales)."""
    set_all_seeds(seed)
    head_dim = int(d_model) // int(n_heads)
    std = 0.02
    params = {
        "wq": torch.randn(d_model, d_model, device=device) * std,
        "wk": torch.randn(d_model, d_model, device=device) * std,
        "wv": torch.randn(d_model, d_model, device=device) * std,
        "wo": torch.randn(d_model, d_model, device=device) * (std * float(proj_scale)),
    }
    if use_qk_norm:
        params["q_norm"] = torch.ones(head_dim, device=device)
        params["k_norm"] = torch.ones(head_dim, device=device)
    return params


def causal_mha(
    x,
    attn_p,
    cos_tab,
    sin_tab,
    n_heads,
    use_qk_norm=True,
    use_rope=True,
    invert_mask_bug=False,
    past_kv=None,
):
    """Pure-functional Causal Multi-Head Attention supporting QK-Norm, RoPE, and KV-Cache."""
    bsz, t_new, d_model = x.shape
    head_dim = d_model // int(n_heads)
    q = (x @ attn_p["wq"]).view(bsz, t_new, n_heads, head_dim).transpose(1, 2)
    k = (x @ attn_p["wk"]).view(bsz, t_new, n_heads, head_dim).transpose(1, 2)
    v = (x @ attn_p["wv"]).view(bsz, t_new, n_heads, head_dim).transpose(1, 2)

    if use_qk_norm:
        q = rmsnorm(q, attn_p["q_norm"])
        k = rmsnorm(k, attn_p["k_norm"])

    pos_offset = 0 if past_kv is None else int(past_kv[0].shape[2])
    if use_rope:
        q = apply_rope(q, cos_tab, sin_tab, pos_offset=pos_offset)
        k = apply_rope(k, cos_tab, sin_tab, pos_offset=pos_offset)

    if past_kv is not None:
        k = torch.cat((past_kv[0], k), dim=2)
        v = torch.cat((past_kv[1], v), dim=2)

    t_total = int(k.shape[2])
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(float(head_dim))
    if t_new > 1:
        q_pos = torch.arange(pos_offset, pos_offset + t_new, device=x.device).unsqueeze(1)
        k_pos = torch.arange(t_total, device=x.device).unsqueeze(0)
        mask = (k_pos < q_pos) if invert_mask_bug else (k_pos > q_pos)
        scores = scores.masked_fill(mask, float("-inf"))

    probs = F.softmax(scores, dim=-1)
    out = (probs @ v).transpose(1, 2).contiguous().view(bsz, t_new, d_model) @ attn_p["wo"]
    return out, (k, v)


def verify_rope_relative_property(head_dim=32, device=None):
    """Verify RoPE inner product <R(m)q, R(n)k> depends only on relative offset (m - n)."""
    set_all_seeds(42)
    cos_t, sin_t = precompute_rope_tables(64, head_dim, device=device)
    q = torch.randn(1, 1, 1, head_dim, device=device)
    k = torch.randn(1, 1, 1, head_dim, device=device)
    d1 = (apply_rope(q, cos_t, sin_t, 5) * apply_rope(k, cos_t, sin_t, 2)).sum()
    d2 = (apply_rope(q, cos_t, sin_t, 23) * apply_rope(k, cos_t, sin_t, 20)).sum()
    diff = float((d1 - d2).abs().item())
    return {"relative_shift_diff": diff, "passed": diff < 1e-5}


def verify_causal_invariance(device=None, seed=42):
    """Mutating future tokens t+1..T-1 must leave outputs at 0..t unchanged (< 1e-6)."""
    set_all_seeds(seed)
    bsz, seq_len, d_model, n_heads = 2, 12, 64, 4
    attn_p = init_mha_params(d_model, n_heads, device=device, seed=seed)
    cos_t, sin_t = precompute_rope_tables(32, d_model // n_heads, device=device)

    x1 = torch.randn(bsz, seq_len, d_model, device=device)
    x2 = x1.clone()
    x2[:, 6:, :] = torch.randn_like(x2[:, 6:, :]) * 5.0

    y1, _ = causal_mha(x1, attn_p, cos_t, sin_t, n_heads, invert_mask_bug=False)
    y2, _ = causal_mha(x2, attn_p, cos_t, sin_t, n_heads, invert_mask_bug=False)
    clean_prefix_diff = float((y1[:, :6, :] - y2[:, :6, :]).abs().max().item())

    b1, _ = causal_mha(x1, attn_p, cos_t, sin_t, n_heads, invert_mask_bug=True)
    b2, _ = causal_mha(x2, attn_p, cos_t, sin_t, n_heads, invert_mask_bug=True)
    leaky_prefix_diff = float((b1[:, :6, :] - b2[:, :6, :]).abs().max().item())

    return {
        "clean_prefix_diff": clean_prefix_diff,
        "leaky_prefix_diff": leaky_prefix_diff,
        "passed": bool(clean_prefix_diff < 1e-6 and leaky_prefix_diff > 1e-3),
    }


def run_attention_suite(seed=42, prefer_cuda=True):
    device = select_device(prefer_cuda=prefer_cuda)
    rope_res = verify_rope_relative_property(head_dim=32, device=device)
    causal_res = verify_causal_invariance(device=device, seed=seed)
    return {
        "todo": 6,
        "device": str(device),
        "rope_relative_check": rope_res,
        "causal_invariance_check": causal_res,
        "passed": bool(rope_res["passed"] and causal_res["passed"]),
    }


def main():
    parser = argparse.ArgumentParser(description="L1 #06 Causal Self-Attention & RoPE")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l1_06_attention_report.json")
    args = parser.parse_args()

    report = run_attention_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
