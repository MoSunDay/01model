"""TODO #21: Training VRAM 4-part estimator, KV-Cache calculator, and real CUDA Activation Checkpointing (0 class)."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l1_minigpt import count_params, init_minigpt_params, make_minigpt_config, minigpt_ce_loss, minigpt_forward

_GB = float(1024 ** 3)
_MB = float(1024 ** 2)


def estimate_training_vram_gb(
    num_params,
    n_layers,
    d_model,
    n_heads,
    batch_size,
    seq_len,
    trainable_ratio=1.0,
    use_flash_attn=True,
    use_ckpt=False,
    amp_bytes=2,
):
    """Pure-functional training VRAM 4-part estimator (weights + grads + AdamW m/v + activations) in GB."""
    p = float(num_params)
    tr = max(0.0, min(1.0, float(trainable_ratio)))
    frozen_w_b = p * (1.0 - tr) * amp_bytes
    train_w_b = p * tr * (4.0 + amp_bytes)
    grads_b = p * tr * 4.0
    optim_b = p * tr * 8.0

    per_layer_lin = 12.0 * batch_size * seq_len * d_model * amp_bytes
    attn_quad = 0.0 if use_flash_attn else (4.0 * batch_size * n_heads * seq_len * seq_len * amp_bytes)
    per_layer_b = per_layer_lin + attn_quad
    act_b = ((n_layers * batch_size * seq_len * d_model * amp_bytes) + per_layer_b) if use_ckpt else (n_layers * per_layer_b)

    total_b = frozen_w_b + train_w_b + grads_b + optim_b + act_b
    return {
        "weights_gb": round((frozen_w_b + train_w_b) / _GB, 4),
        "grads_gb": round(grads_b / _GB, 4),
        "optim_gb": round(optim_b / _GB, 4),
        "activations_gb": round(act_b / _GB, 4),
        "total_gb": round(total_b / _GB, 4),
    }


def estimate_kv_cache_gb(n_layers, n_kv_heads, head_dim, batch_size, seq_len, dtype_bytes=2):
    """Exact inference KV-Cache VRAM formula in GB."""
    total_b = 2.0 * n_layers * batch_size * seq_len * n_kv_heads * head_dim * dtype_bytes
    return round(total_b / _GB, 5)


def benchmark_checkpointing_on_minigpt(device, seed=42):
    """Measure real activation VRAM drop and <1e-5 gradient equivalence for Activation Checkpointing."""
    cfg = make_minigpt_config("mini", vocab_size=384, max_seq_len=128, n_layers=8, d_model=256, n_heads=8, d_ff=704)
    base_params = init_minigpt_params(cfg, device=device, seed=seed)
    set_all_seeds(seed)
    batch = torch.randint(0, 384, (8, 128), device=device)

    def _run_once(use_ckpt):
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_alloc = torch.cuda.memory_allocated()
        else:
            base_alloc = 0

        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in base_params.items()}
        t0 = time.perf_counter()
        logits, _ = minigpt_forward(batch, p_req, cfg, use_ckpt=use_ckpt)
        loss = minigpt_ce_loss(logits, batch)
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_delta_mb = (torch.cuda.max_memory_allocated() - base_alloc) / _MB
        else:
            peak_delta_mb = 0.0
        ms = (time.perf_counter() - t0) * 1000.0
        grads = {k: p_req[k].grad.detach().clone() for k in p_req}
        return float(loss.item()), peak_delta_mb, ms, grads

    # Warmup once for clean CUDA timing/memory
    _run_once(use_ckpt=False)
    loss_std, mem_std, ms_std, g_std = _run_once(use_ckpt=False)
    loss_ck, mem_ck, ms_ck, g_ck = _run_once(use_ckpt=True)

    max_grad_diff = max(float((g_std[k] - g_ck[k]).abs().max().item()) for k in g_std)
    mem_saving_ratio = ((mem_std - mem_ck) / max(mem_std, 1e-6)) if device.type == "cuda" else 0.0
    return {
        "model_params": count_params(base_params),
        "std_peak_delta_mb": round(mem_std, 2),
        "ckpt_peak_delta_mb": round(mem_ck, 2),
        "vram_saving_ratio": round(mem_saving_ratio, 4),
        "std_ms": round(ms_std, 2),
        "ckpt_ms": round(ms_ck, 2),
        "loss_diff": abs(loss_std - loss_ck),
        "max_grad_diff": max_grad_diff,
        "parity_ok": bool(max_grad_diff < 1e-5 and abs(loss_std - loss_ck) < 1e-6),
        "cuda_saving_ok": bool(device.type != "cuda" or mem_saving_ratio >= 0.35),
    }


def run_memory_and_ckpt_suite(seed=42, prefer_cuda=True):
    """Run 1B full vs LoRA analytical VRAM estimates + real CUDA Activation Checkpointing benchmark."""
    device = select_device(prefer_cuda=prefer_cuda)
    est_1b_full = estimate_training_vram_gb(1e9, 24, 2048, 16, 4, 2048, trainable_ratio=1.0, use_flash_attn=True, use_ckpt=False)
    est_1b_lora_ckpt = estimate_training_vram_gb(1e9, 24, 2048, 16, 4, 2048, trainable_ratio=0.02, use_flash_attn=True, use_ckpt=True)
    kv_1b = estimate_kv_cache_gb(24, 16, 128, batch_size=4, seq_len=4096, dtype_bytes=2)

    bench = benchmark_checkpointing_on_minigpt(device=device, seed=seed)
    passed = bool(
        est_1b_lora_ckpt["total_gb"] < est_1b_full["total_gb"] * 0.3
        and kv_1b > 2.5
        and bench["parity_ok"]
        and bench["cuda_saving_ok"]
    )
    return {
        "todo": 21,
        "device": str(device),
        "est_1b_full_amp": est_1b_full,
        "est_1b_lora_ckpt": est_1b_lora_ckpt,
        "est_1b_kv_cache_gb_b4_t4096": kv_1b,
        "live_checkpointing_bench": bench,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L5 #21 VRAM Estimator & Activation Checkpointing")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l5_21_memory_ckpt_report.json")
    args = parser.parse_args()

    report = run_memory_and_ckpt_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
