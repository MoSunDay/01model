"""TODO #07: Pure-functional modern Mini-GPT (RMSNorm + QK-Norm + RoPE + SwiGLU, 0 class)."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l0_lr_adamw import adamw_step, init_adamw_state
from zero2hero.l1_attention_rope import causal_mha, init_mha_params, precompute_rope_tables, rmsnorm

MODEL_PRESETS = {
    "tiny": {"vocab_size": 384, "max_seq_len": 128, "d_model": 128, "n_layers": 4, "n_heads": 4, "d_ff": 352},
    "mini": {"vocab_size": 512, "max_seq_len": 256, "d_model": 256, "n_layers": 6, "n_heads": 8, "d_ff": 704},
    "small": {"vocab_size": 512, "max_seq_len": 256, "d_model": 384, "n_layers": 8, "n_heads": 6, "d_ff": 1024},
}


def make_minigpt_config(preset="tiny", **overrides):
    """Build an immutable plain-dict config for Mini-GPT."""
    cfg = dict(MODEL_PRESETS[preset])
    cfg.setdefault("use_qk_norm", True)
    cfg.setdefault("use_rope", True)
    cfg.setdefault("use_swiglu", True)
    cfg.setdefault("tie_weights", False)
    cfg.setdefault("invert_mask_bug", False)
    cfg.update(overrides)
    return cfg


def init_minigpt_params(cfg, device=None, seed=42):
    """Initialize flat dict[str, Tensor] weights for pure-functional Mini-GPT."""
    set_all_seeds(seed)
    v, d, l_cnt, h, d_ff = (
        int(cfg["vocab_size"]),
        int(cfg["d_model"]),
        int(cfg["n_layers"]),
        int(cfg["n_heads"]),
        int(cfg["d_ff"]),
    )
    proj_scale = 1.0 / math.sqrt(2.0 * float(l_cnt))
    params = {"tok_emb": torch.randn(v, d, device=device) * 0.02}

    for i in range(l_cnt):
        prefix = "blocks.%d." % i
        params[prefix + "ln1"] = torch.ones(d, device=device)
        mha_p = init_mha_params(
            d, h, device=device, seed=seed + 100 + i, proj_scale=proj_scale, use_qk_norm=bool(cfg.get("use_qk_norm", True))
        )
        for k, val in mha_p.items():
            params[prefix + "attn." + k] = val
        params[prefix + "ln2"] = torch.ones(d, device=device)
        if cfg.get("use_swiglu", True):
            params[prefix + "ffn.w_gate"] = torch.randn(d, d_ff, device=device) * 0.02
            params[prefix + "ffn.w_up"] = torch.randn(d, d_ff, device=device) * 0.02
            params[prefix + "ffn.w_down"] = torch.randn(d_ff, d, device=device) * (0.02 * proj_scale)
        else:
            params[prefix + "ffn.w_in"] = torch.randn(d, d_ff, device=device) * 0.02
            params[prefix + "ffn.w_out"] = torch.randn(d_ff, d, device=device) * (0.02 * proj_scale)

    params["ln_f"] = torch.ones(d, device=device)
    if not cfg.get("tie_weights", False):
        params["lm_head"] = torch.randn(d, v, device=device) * 0.02
    return params


def count_params(params):
    return int(sum(p.numel() for p in params.values()))


def _extract_block_params(params, idx, use_swiglu=True, use_qk_norm=True):
    prefix = "blocks.%d." % idx
    attn_keys = ("wq", "wk", "wv", "wo", "q_norm", "k_norm") if use_qk_norm else ("wq", "wk", "wv", "wo")
    attn_p = {k: params[prefix + "attn." + k] for k in attn_keys}
    if use_swiglu:
        ffn_p = {k: params[prefix + "ffn." + k] for k in ("w_gate", "w_up", "w_down")}
    else:
        ffn_p = {k: params[prefix + "ffn." + k] for k in ("w_in", "w_out")}
    return params[prefix + "ln1"], attn_p, params[prefix + "ln2"], ffn_p


def minigpt_block_forward(x, params, idx, cos_tab, sin_tab, cfg, past_kv=None):
    """Single Pre-RMSNorm Transformer block with residual highway and SwiGLU/GELU FFN."""
    use_swiglu = bool(cfg.get("use_swiglu", True))
    use_qk_norm = bool(cfg.get("use_qk_norm", True))
    ln1, attn_p, ln2, ffn_p = _extract_block_params(params, idx, use_swiglu=use_swiglu, use_qk_norm=use_qk_norm)

    attn_out, new_kv = causal_mha(
        rmsnorm(x, ln1),
        attn_p,
        cos_tab,
        sin_tab,
        n_heads=int(cfg["n_heads"]),
        use_qk_norm=bool(cfg.get("use_qk_norm", True)),
        use_rope=bool(cfg.get("use_rope", True)),
        invert_mask_bug=bool(cfg.get("invert_mask_bug", False)),
        past_kv=past_kv,
    )
    x = x + attn_out

    h = rmsnorm(x, ln2)
    if use_swiglu:
        ffn_out = (F.silu(h @ ffn_p["w_gate"]) * (h @ ffn_p["w_up"])) @ ffn_p["w_down"]
    else:
        ffn_out = F.gelu(h @ ffn_p["w_in"]) @ ffn_p["w_out"]
    return x + ffn_out, new_kv


def minigpt_forward(token_ids, params, cfg, past_kv_list=None, use_ckpt=False, rope_tables=None):
    """Full Mini-GPT forward: returns (logits [B, T, V], new_kv_list)."""
    device = params["tok_emb"].device
    dtype = params["tok_emb"].dtype
    if rope_tables is None:
        head_dim = int(cfg["d_model"]) // int(cfg["n_heads"])
        cos_tab, sin_tab = precompute_rope_tables(int(cfg["max_seq_len"]), head_dim, device=device, dtype=dtype)
    else:
        cos_tab, sin_tab = rope_tables

    x = F.embedding(token_ids, params["tok_emb"])
    new_kv_list = []
    n_layers = int(cfg["n_layers"])

    for i in range(n_layers):
        pkv = None if past_kv_list is None else past_kv_list[i]
        if use_ckpt and torch.is_grad_enabled() and pkv is None:
            x = checkpoint(
                lambda inp, layer_i=i: minigpt_block_forward(inp, params, layer_i, cos_tab, sin_tab, cfg, None)[0],
                x,
                use_reentrant=False,
            )
            new_kv_list.append(None)
        else:
            x, nkv = minigpt_block_forward(x, params, i, cos_tab, sin_tab, cfg, past_kv=pkv)
            new_kv_list.append(nkv)

    h_final = rmsnorm(x, params["ln_f"])
    if cfg.get("tie_weights", False):
        logits = h_final @ params["tok_emb"].transpose(0, 1)
    else:
        logits = h_final @ params["lm_head"]
    return logits, new_kv_list


def minigpt_ce_loss(logits, labels):
    """Next-token shifted cross-entropy loss honoring ignore_index=-100."""
    shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    return F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)


def run_minigpt_suite(seed=42, prefer_cuda=True):
    """Verify parameter counts across presets, init loss ~ ln(V), and single-batch overfit."""
    device = select_device(prefer_cuda=prefer_cuda)
    preset_counts = {}
    for name in ("tiny", "mini", "small"):
        c = make_minigpt_config(name)
        p = init_minigpt_params(c, device="cpu", seed=seed)
        preset_counts[name] = count_params(p)

    cfg = make_minigpt_config("tiny", vocab_size=128, max_seq_len=64)
    params = init_minigpt_params(cfg, device=device, seed=seed)
    set_all_seeds(seed)
    batch = torch.randint(0, 128, (4, 32), device=device)

    with torch.no_grad():
        logits0, _ = minigpt_forward(batch, params, cfg)
        init_loss = float(minigpt_ce_loss(logits0, batch).item())
    expected_init = math.log(128.0)

    state = init_adamw_state(params)
    final_loss = init_loss
    for _ in range(70):
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        logits, _ = minigpt_forward(batch, p_req, cfg)
        loss = minigpt_ce_loss(logits, batch)
        loss.backward()
        grads = {k: p_req[k].grad.detach() for k in params}
        params, state = adamw_step(params, grads, state, lr=5e-3, weight_decay=0.01)
        final_loss = float(loss.item())

    passed = bool(
        abs(init_loss - expected_init) < 0.35
        and final_loss < 0.05
        and preset_counts["mini"] > 4_000_000
        and preset_counts["small"] > 12_000_000
    )
    return {
        "todo": 7,
        "device": str(device),
        "preset_param_counts": preset_counts,
        "expected_init_loss_lnV": round(expected_init, 4),
        "actual_init_loss": round(init_loss, 4),
        "overfit_70steps_loss": round(final_loss, 6),
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L1 #07 Pure-Functional Mini-GPT Assembly")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l1_07_minigpt_report.json")
    args = parser.parse_args()

    report = run_minigpt_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
