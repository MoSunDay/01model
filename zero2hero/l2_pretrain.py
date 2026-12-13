"""TODO #11: Complete pure-functional Pre-training loop (AMP, grad accum, grad clip, exact resume, 0 class)."""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l0_lr_adamw import adamw_step, init_adamw_state, lr_warmup_cosine
from zero2hero.l1_crash_lab1 import clip_grad_dict_norm
from zero2hero.l1_minigpt import count_params, init_minigpt_params, make_minigpt_config, minigpt_ce_loss, minigpt_forward
from zero2hero.l1_tokenizer import bpe_decode, bpe_encode, train_bpe_tokenizer
from zero2hero.l2_data_packing import _generate_structured_corpus, pack_sequences_with_eos


def save_training_checkpoint(ckpt_dir, params, opt_state, step, cfg):
    """Save weights + AdamW m/v states safely via safetensors + JSON metadata (zero pickle!)."""
    root = Path(ckpt_dir)
    root.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for k, v in params.items():
        tensors["p." + k] = v.detach().to("cpu", dtype=torch.float32).contiguous()
    for k, v in opt_state["m"].items():
        tensors["m." + k] = v.detach().to("cpu", dtype=torch.float32).contiguous()
    for k, v in opt_state["v"].items():
        tensors["v." + k] = v.detach().to("cpu", dtype=torch.float32).contiguous()
    save_file(tensors, str(root / "checkpoint.safetensors"))
    meta = {"step": int(step), "opt_step": int(opt_state["step"]), "cfg": dict(cfg)}
    (root / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def load_training_checkpoint(ckpt_dir, device):
    """Restore pure-functional params + AdamW state + step from safetensors checkpoint."""
    root = Path(ckpt_dir)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    raw = load_file(str(root / "checkpoint.safetensors"))
    params, m_state, v_state = {}, {}, {}
    for k, t in raw.items():
        t_dev = t.to(device=device, dtype=torch.float32)
        if k.startswith("p."):
            params[k[2:]] = t_dev
        elif k.startswith("m."):
            m_state[k[2:]] = t_dev
        elif k.startswith("v."):
            v_state[k[2:]] = t_dev
    return params, {"step": int(meta["opt_step"]), "m": m_state, "v": v_state}, int(meta["step"]), meta["cfg"]


def pretrain_step(params, opt_state, micro_batches, cfg, lr, max_grad_norm=1.0, use_amp=False):
    """Single pure-functional pretraining step with gradient accumulation, AMP, and L2 clipping."""
    accum_grads = {k: torch.zeros_like(v) for k, v in params.items()}
    total_loss = 0.0
    n_micro = len(micro_batches)
    amp_enabled = bool(use_amp and params["tok_emb"].device.type == "cuda")

    for mb in micro_batches:
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
            logits, _ = minigpt_forward(mb, p_req, cfg)
            loss = minigpt_ce_loss(logits, mb) / float(n_micro)
        loss.backward()
        total_loss += float(loss.item())
        for k in params:
            accum_grads[k] = accum_grads[k] + p_req[k].grad.detach().to(torch.float32)

    clipped_grads, grad_norm = clip_grad_dict_norm(accum_grads, max_norm=max_grad_norm)
    new_params, new_state = adamw_step(params, clipped_grads, opt_state, lr=lr, weight_decay=0.01)
    return new_params, new_state, total_loss, grad_norm


def verify_exact_resume(cfg, packed_train, tmp_dir, device, seed=42):
    """Verify uninterrupted 10-step run matches 5-step + safetensors save/load + 5-step within < 1e-5."""
    n = packed_train.shape[0]
    batches = [packed_train[(s * 2) % n : (s * 2) % n + 2].to(device) for s in range(10)]
    batches = [b if b.shape[0] > 0 else packed_train[:2].to(device) for b in batches]

    # Uninterrupted 10 steps
    p_full = init_minigpt_params(cfg, device=device, seed=seed)
    st_full = init_adamw_state(p_full)
    full_losses = []
    for s in range(10):
        lr = lr_warmup_cosine(s, 10, max_lr=3e-3, min_lr=3e-4, warmup_steps=3)
        p_full, st_full, lv, _ = pretrain_step(p_full, st_full, [batches[s]], cfg, lr=lr, use_amp=False)
        full_losses.append(lv)

    # Split 5 + checkpoint save/reload + 5
    p_split = init_minigpt_params(cfg, device=device, seed=seed)
    st_split = init_adamw_state(p_split)
    split_losses = []
    for s in range(5):
        lr = lr_warmup_cosine(s, 10, max_lr=3e-3, min_lr=3e-4, warmup_steps=3)
        p_split, st_split, lv, _ = pretrain_step(p_split, st_split, [batches[s]], cfg, lr=lr, use_amp=False)
        split_losses.append(lv)
    save_training_checkpoint(tmp_dir, p_split, st_split, step=5, cfg=cfg)
    p_split, st_split, loaded_step, _ = load_training_checkpoint(tmp_dir, device=device)
    for s in range(loaded_step, 10):
        lr = lr_warmup_cosine(s, 10, max_lr=3e-3, min_lr=3e-4, warmup_steps=3)
        p_split, st_split, lv, _ = pretrain_step(p_split, st_split, [batches[s]], cfg, lr=lr, use_amp=False)
        split_losses.append(lv)

    max_loss_diff = max(abs(a - b) for a, b in zip(full_losses, split_losses))
    max_param_diff = max(float((p_full[k] - p_split[k]).abs().max().item()) for k in p_full)
    return {
        "max_loss_diff": max_loss_diff,
        "max_param_diff": max_param_diff,
        "resume_exact_ok": bool(max_loss_diff < 1e-5 and max_param_diff < 1e-5),
    }


def _greedy_preview(prompt_text, tok, params, cfg, max_new=24):
    ids = bpe_encode(tok, prompt_text)
    device = params["tok_emb"].device
    with torch.no_grad():
        for _ in range(int(max_new)):
            x = torch.tensor([ids[-int(cfg["max_seq_len"]) :]], dtype=torch.long, device=device)
            logits, _ = minigpt_forward(x, params, cfg)
            next_id = int(torch.argmax(logits[0, -1]).item())
            ids.append(next_id)
            if next_id == tok["special_to_id"]["<eos>"]:
                break
    return bpe_decode(tok, ids)


def run_pretrain_suite(seed=42, prefer_cuda=True, ckpt_dir="out/l2_11_pretrain_ckpt"):
    """Run Mini-GPT pretraining from random gibberish to fluent structured output + exact resume test."""
    device = select_device(prefer_cuda=prefer_cuda)
    train_docs = _generate_structured_corpus(n_docs=260, seed=seed)
    val_docs = _generate_structured_corpus(n_docs=40, seed=seed + 500)
    tok = train_bpe_tokenizer(train_docs, vocab_size=340)
    eos_id = tok["special_to_id"]["<eos>"]
    packed_tr, _ = pack_sequences_with_eos([bpe_encode(tok, t) for t in train_docs], eos_id, block_size=64)
    packed_va, _ = pack_sequences_with_eos([bpe_encode(tok, t) for t in val_docs], eos_id, block_size=64)

    cfg = make_minigpt_config("tiny", vocab_size=tok["vocab_size"], max_seq_len=64, n_layers=4, d_model=128, n_heads=4, d_ff=352)
    resume_res = verify_exact_resume(cfg, packed_tr, Path(ckpt_dir) / "_resume_probe", device=device, seed=seed)

    params = init_minigpt_params(cfg, device=device, seed=seed)
    opt_state = init_adamw_state(params)
    tr_dev, va_dev = packed_tr.to(device), packed_va.to(device)

    with torch.no_grad():
        init_val_loss = float(minigpt_ce_loss(minigpt_forward(va_dev, params, cfg)[0], va_dev).item())
    sample_before = _greedy_preview("算式 15 + 10 =", tok, params, cfg, max_new=18)

    total_steps = 110
    set_all_seeds(seed)
    for step in range(total_steps):
        idx1 = torch.randint(0, tr_dev.shape[0], (8,), device=device)
        idx2 = torch.randint(0, tr_dev.shape[0], (8,), device=device)
        lr = lr_warmup_cosine(step, total_steps, max_lr=4e-3, min_lr=4e-4, warmup_steps=12)
        params, opt_state, _, _ = pretrain_step(
            params, opt_state, [tr_dev[idx1], tr_dev[idx2]], cfg, lr=lr, max_grad_norm=1.0, use_amp=True
        )

    with torch.no_grad():
        final_val_loss = float(minigpt_ce_loss(minigpt_forward(va_dev, params, cfg)[0], va_dev).item())
    sample_after = _greedy_preview("算式 15 + 10 =", tok, params, cfg, max_new=18)
    save_training_checkpoint(ckpt_dir, params, opt_state, step=total_steps, cfg=cfg)

    init_ppl = math.exp(min(init_val_loss, 20.0))
    final_ppl = math.exp(min(final_val_loss, 20.0))
    passed = bool(resume_res["resume_exact_ok"] and final_ppl < init_ppl * 0.15 and final_ppl < 12.0)
    return {
        "todo": 11,
        "device": str(device),
        "param_count": count_params(params),
        "init_val_ppl": round(init_ppl, 3),
        "final_val_ppl": round(final_ppl, 3),
        "sample_before": sample_before[:80],
        "sample_after": sample_after[:80],
        "resume_consistency": resume_res,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L2 #11 Complete Pure-Functional Pretraining Loop")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l2_11_pretrain_report.json")
    args = parser.parse_args()

    report = run_pretrain_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
