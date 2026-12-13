"""TODO #15: Zero-blackbox pure-functional LoRA (B=0 init, lossless merge, rank ablation, 0 class)."""

import argparse
import json
import math
from pathlib import Path

import torch

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l0_lr_adamw import adamw_step, init_adamw_state, lr_warmup_cosine
from zero2hero.l1_crash_lab1 import clip_grad_dict_norm
from zero2hero.l1_minigpt import count_params, init_minigpt_params, make_minigpt_config, minigpt_ce_loss, minigpt_forward
from zero2hero.l1_tokenizer import bpe_encode, train_bpe_tokenizer
from zero2hero.l3_sft_masking import _make_instruction_pairs, build_sft_pair

DEFAULT_LORA_TARGETS = ("attn.wq", "attn.wk", "attn.wv", "attn.wo", "ffn.w_down")


def init_lora_adapters(base_params, rank=4, target_suffixes=DEFAULT_LORA_TARGETS, seed=42):
    """Initialize LoRA (A ~ Kaiming, B = exact zeros) so step-0 delta is strictly 0."""
    set_all_seeds(seed)
    adapters = {}
    for name, w in base_params.items():
        if w.ndim == 2 and any(name.endswith(sfx) for sfx in target_suffixes):
            in_d, out_d = int(w.shape[0]), int(w.shape[1])
            scale = 1.0 / math.sqrt(float(in_d))
            adapters[name + ".lora_A"] = torch.randn(in_d, int(rank), device=w.device, dtype=w.dtype) * scale
            adapters[name + ".lora_B"] = torch.zeros(int(rank), out_d, device=w.device, dtype=w.dtype)
    return adapters


def apply_lora_to_params(base_params, adapters, rank, alpha):
    """Pure-functional weight composition W_eff = W_frozen + (alpha/r) * (A @ B); grad flows only into A, B."""
    scale = float(alpha) / float(rank)
    effective = {}
    for name, w in base_params.items():
        ak = name + ".lora_A"
        if ak in adapters:
            effective[name] = w.detach() + (adapters[ak] @ adapters[name + ".lora_B"]) * scale
        else:
            effective[name] = w.detach()
    return effective


def merge_lora_weights(base_params, adapters, rank, alpha):
    """Losslessly fold trained LoRA adapters back into base weights for zero inference overhead."""
    with torch.no_grad():
        return {k: v.detach().clone() for k, v in apply_lora_to_params(base_params, adapters, rank, alpha).items()}


def _train_lora_rank(base_params, cfg, tr_x, tr_y, va_x, va_y, rank, alpha, steps=110, lr=8e-3, seed=42):
    adapters = init_lora_adapters(base_params, rank=rank, seed=seed)
    st = init_adamw_state(adapters)
    device = tr_x.device

    # Step-0 zero-init check
    with torch.no_grad():
        lg_base, _ = minigpt_forward(va_x[:4], base_params, cfg)
        lg_init, _ = minigpt_forward(va_x[:4], apply_lora_to_params(base_params, adapters, rank, alpha), cfg)
        zero_init_diff = float((lg_base - lg_init).abs().max().item())

    set_all_seeds(seed)
    for step in range(int(steps)):
        idx = torch.randint(0, tr_x.shape[0], (16,), device=device)
        ad_req = {k: v.detach().clone().requires_grad_(True) for k, v in adapters.items()}
        eff_p = apply_lora_to_params(base_params, ad_req, rank=rank, alpha=alpha)
        logits, _ = minigpt_forward(tr_x[idx], eff_p, cfg)
        loss = minigpt_ce_loss(logits, tr_y[idx])
        loss.backward()
        grads, _ = clip_grad_dict_norm({k: ad_req[k].grad.detach() for k in adapters}, max_norm=1.0)
        cur_lr = lr_warmup_cosine(step, steps, max_lr=lr, min_lr=lr * 0.1, warmup_steps=10)
        adapters, st = adamw_step(adapters, grads, st, lr=cur_lr, weight_decay=0.0)

    merged = merge_lora_weights(base_params, adapters, rank=rank, alpha=alpha)
    with torch.no_grad():
        lg_unmerged, _ = minigpt_forward(va_x, apply_lora_to_params(base_params, adapters, rank, alpha), cfg)
        lg_merged, _ = minigpt_forward(va_x, merged, cfg)
        merge_parity_diff = float((lg_unmerged - lg_merged).abs().max().item())
        val_loss = float(minigpt_ce_loss(lg_merged, va_y).item())

    return {
        "rank": int(rank),
        "trainable_params": count_params(adapters),
        "trainable_ratio": round(count_params(adapters) / float(count_params(base_params)), 4),
        "zero_init_diff": zero_init_diff,
        "merge_parity_diff": merge_parity_diff,
        "val_loss": round(val_loss, 5),
    }


def run_lora_suite(seed=42, prefer_cuda=True):
    """Verify LoRA B=0 init, exact merge parity (<1e-5), parameter savings, and rank r=2/4/8 ablation."""
    device = select_device(prefer_cuda=prefer_cuda)
    train_pairs = _make_instruction_pairs(n_samples=160, seed=seed)
    val_pairs = _make_instruction_pairs(n_samples=32, seed=seed + 500)
    tok = train_bpe_tokenizer(["<user>%s<assistant>%s<eos>" % pr for pr in train_pairs], vocab_size=360)

    max_len = 96
    tr_x = torch.tensor([build_sft_pair(tok, p, r, max_len, True)[0] for p, r in train_pairs], device=device)
    tr_y = torch.tensor([build_sft_pair(tok, p, r, max_len, True)[1] for p, r in train_pairs], device=device)
    va_x = torch.tensor([build_sft_pair(tok, p, r, max_len, True)[0] for p, r in val_pairs], device=device)
    va_y = torch.tensor([build_sft_pair(tok, p, r, max_len, True)[1] for p, r in val_pairs], device=device)

    cfg = make_minigpt_config("tiny", vocab_size=tok["vocab_size"], max_seq_len=max_len, n_layers=4, d_model=128, n_heads=4, d_ff=352)
    base_params = init_minigpt_params(cfg, device=device, seed=seed)
    # Light language pretraining on raw prompts so base_params is a realistic pretrained base (not random noise)
    base_st = init_adamw_state(base_params)
    set_all_seeds(seed)
    for _ in range(40):
        idx = torch.randint(0, tr_x.shape[0], (16,), device=device)
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in base_params.items()}
        loss = minigpt_ce_loss(minigpt_forward(tr_x[idx], p_req, cfg)[0], tr_x[idx])
        loss.backward()
        grads, _ = clip_grad_dict_norm({k: p_req[k].grad.detach() for k in base_params}, max_norm=1.0)
        base_params, base_st = adamw_step(base_params, grads, base_st, lr=4e-3)

    with torch.no_grad():
        base_val_loss = float(minigpt_ce_loss(minigpt_forward(va_x, base_params, cfg)[0], va_y).item())

    rank_results = [
        _train_lora_rank(base_params, cfg, tr_x, tr_y, va_x, va_y, rank=r, alpha=float(r * 2), steps=150, lr=8e-3, seed=seed)
        for r in (2, 4, 8)
    ]

    best_lora = min(rank_results, key=lambda r: r["val_loss"])
    passed = bool(
        all(res["zero_init_diff"] == 0.0 and res["merge_parity_diff"] < 1e-5 for res in rank_results)
        and all(res["trainable_ratio"] < 0.10 for res in rank_results)
        and best_lora["val_loss"] < base_val_loss * 0.45
    )
    return {
        "todo": 15,
        "device": str(device),
        "base_total_params": count_params(base_params),
        "base_init_val_loss": round(base_val_loss, 5),
        "rank_ablation": rank_results,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L3 #15 Pure-Functional LoRA & Rank Ablation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l3_15_lora_report.json")
    args = parser.parse_args()

    report = run_lora_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
