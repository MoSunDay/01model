"""TODO #12: Mini Scaling Laws (Params x Tokens) & single-variable controlled ablations (0 class)."""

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
from zero2hero.l2_data_packing import _generate_structured_corpus, pack_sequences_with_eos


def _eval_controlled_run(cfg, tr_dev, va_dev, steps, batch_size, max_lr, device, seed=42):
    params = init_minigpt_params(cfg, device=device, seed=seed)
    st = init_adamw_state(params)
    n_tr = tr_dev.shape[0]
    bs = min(int(batch_size), n_tr)
    set_all_seeds(seed)
    for step in range(int(steps)):
        idx = torch.randint(0, n_tr, (bs,), device=device)
        batch = tr_dev[idx]
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        logits, _ = minigpt_forward(batch, p_req, cfg)
        loss = minigpt_ce_loss(logits, batch)
        loss.backward()
        grads, _ = clip_grad_dict_norm({k: p_req[k].grad.detach() for k in params}, max_norm=1.0)
        lr = lr_warmup_cosine(step, steps, max_lr=max_lr, min_lr=max_lr * 0.1, warmup_steps=max(5, steps // 10))
        params, st = adamw_step(params, grads, st, lr=lr)

    with torch.no_grad():
        v_loss = float(minigpt_ce_loss(minigpt_forward(va_dev, params, cfg)[0], va_dev).item())
    return {
        "params": count_params(params),
        "tokens_seen": int(steps) * bs * int(tr_dev.shape[1]),
        "val_loss": round(v_loss, 5),
        "val_ppl": round(math.exp(min(v_loss, 20.0)), 4),
    }


def run_scaling_and_ablation_suite(seed=42, prefer_cuda=True):
    """Measure Params x Data scaling curve + single-variable RoPE/SwiGLU/QK-Norm ablations."""
    device = select_device(prefer_cuda=prefer_cuda)
    train_docs = _generate_structured_corpus(n_docs=240, seed=seed)
    val_docs = _generate_structured_corpus(n_docs=40, seed=seed + 777)
    tok = train_bpe_tokenizer(train_docs, vocab_size=340)
    eos_id = tok["special_to_id"]["<eos>"]
    tr_dev = pack_sequences_with_eos([bpe_encode(tok, t) for t in train_docs], eos_id, block_size=64)[0].to(device)
    va_dev = pack_sequences_with_eos([bpe_encode(tok, t) for t in val_docs], eos_id, block_size=64)[0].to(device)

    # 1) Scaling Matrix: 3 model sizes x 2 step budgets
    size_specs = [
        ("S1_tiny", {"d_model": 48, "n_layers": 2, "n_heads": 4, "d_ff": 128}),
        ("S2_mid", {"d_model": 80, "n_layers": 3, "n_heads": 4, "d_ff": 224}),
        ("S3_large", {"d_model": 128, "n_layers": 4, "n_heads": 4, "d_ff": 352}),
    ]
    scaling_grid = []
    for label, spec in size_specs:
        cfg = make_minigpt_config("tiny", vocab_size=tok["vocab_size"], max_seq_len=64, **spec)
        for budget_name, n_steps in (("D_small_35steps", 35), ("D_large_90steps", 90)):
            res = _eval_controlled_run(cfg, tr_dev, va_dev, steps=n_steps, batch_size=8, max_lr=4e-3, device=device, seed=seed)
            scaling_grid.append({"model": label, "budget": budget_name, **res})

    # 2) Single-variable controlled ablations around S2_mid
    base_kw = {"vocab_size": tok["vocab_size"], "max_seq_len": 64, "d_model": 80, "n_layers": 3, "n_heads": 4, "d_ff": 224}
    ablation_variants = {
        "baseline_rope_swiglu_qknorm": make_minigpt_config("tiny", **base_kw, use_rope=True, use_swiglu=True, use_qk_norm=True),
        "ablate_no_rope": make_minigpt_config("tiny", **base_kw, use_rope=False, use_swiglu=True, use_qk_norm=True),
        "ablate_gelu_instead_swiglu": make_minigpt_config("tiny", **base_kw, use_rope=True, use_swiglu=False, use_qk_norm=True),
        "ablate_no_qknorm": make_minigpt_config("tiny", **base_kw, use_rope=True, use_swiglu=True, use_qk_norm=False),
    }
    ablations = {
        name: _eval_controlled_run(cfg, tr_dev, va_dev, steps=70, batch_size=8, max_lr=4e-3, device=device, seed=seed)
        for name, cfg in ablation_variants.items()
    }

    s1_small = next(r for r in scaling_grid if r["model"] == "S1_tiny" and r["budget"] == "D_small_35steps")
    s3_large = next(r for r in scaling_grid if r["model"] == "S3_large" and r["budget"] == "D_large_90steps")
    rope_beats_norope = ablations["baseline_rope_swiglu_qknorm"]["val_loss"] < ablations["ablate_no_rope"]["val_loss"]
    passed = bool(s3_large["val_loss"] < s1_small["val_loss"] * 0.75 and rope_beats_norope)
    return {
        "todo": 12,
        "device": str(device),
        "scaling_grid": scaling_grid,
        "single_variable_ablations": ablations,
        "rope_beats_no_rope": rope_beats_norope,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L2 #12 Mini Scaling Laws & Controlled Ablations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l2_12_scaling_report.json")
    args = parser.parse_args()

    report = run_scaling_and_ablation_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
