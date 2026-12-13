"""TODO #13: Instruction SFT chat formatting & Prompt=-100 Loss Masking A/B lab (0 class)."""

import argparse
import json
import random
from pathlib import Path

import torch

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l0_lr_adamw import adamw_step, init_adamw_state, lr_warmup_cosine
from zero2hero.l1_crash_lab1 import clip_grad_dict_norm
from zero2hero.l1_minigpt import init_minigpt_params, make_minigpt_config, minigpt_ce_loss, minigpt_forward
from zero2hero.l1_tokenizer import bpe_decode, bpe_encode, train_bpe_tokenizer


def build_sft_pair(tok, prompt_text, response_text, max_len=64, mask_prompt=True):
    """Encode <user>prompt<assistant>response<eos>; set Prompt & PAD labels to -100 if mask_prompt=True."""
    pad_id = tok["special_to_id"]["<pad>"]
    prefix_ids = bpe_encode(tok, "<user>%s<assistant>" % prompt_text)
    resp_ids = bpe_encode(tok, "%s<eos>" % response_text)
    full_ids = (prefix_ids + resp_ids)[: int(max_len)]
    prompt_len = min(len(prefix_ids), len(full_ids))

    if mask_prompt:
        labels = [-100] * prompt_len + full_ids[prompt_len:]
    else:
        labels = list(full_ids)

    pad_n = int(max_len) - len(full_ids)
    input_ids = full_ids + [pad_id] * pad_n
    labels = labels + [-100] * pad_n
    return input_ids, labels, prompt_len


def _make_instruction_pairs(n_samples=160, seed=42):
    rng = random.Random(int(seed))
    rules = [("火", "水"), ("木", "火"), ("土", "木"), ("金", "火"), ("水", "土")]
    styles = [
        "背景编号%d：当前战场存在干扰词%s。请问规则「%s克%s」下，面对%s选什么？",
        "任务ID-%d（附注%s）：已知克制关系为%s克%s，遇到%s属性应出什么？",
    ]
    pairs = []
    for i in range(int(n_samples)):
        target, counter = rng.choice(rules)
        noise = "".join(rng.choices("甲乙丙丁戊己庚辛", k=6))
        prompt = rng.choice(styles) % (i + 100, noise, counter, target, target)
        resp = "<answer>%s</answer>" % counter
        pairs.append((prompt, resp))
    return pairs


def _train_sft_variant(tok, train_pairs, val_pairs, mask_prompt, device, seed=42):
    max_len = 96
    tr_x, tr_y = [], []
    for p, r in train_pairs:
        ix, ly, _ = build_sft_pair(tok, p, r, max_len=max_len, mask_prompt=mask_prompt)
        tr_x.append(ix)
        tr_y.append(ly)
    va_x, va_y_masked = [], []
    for p, r in val_pairs:
        ix, ly, _ = build_sft_pair(tok, p, r, max_len=max_len, mask_prompt=True)
        va_x.append(ix)
        va_y_masked.append(ly)

    tr_x_t = torch.tensor(tr_x, dtype=torch.long, device=device)
    tr_y_t = torch.tensor(tr_y, dtype=torch.long, device=device)
    va_x_t = torch.tensor(va_x, dtype=torch.long, device=device)
    va_y_t = torch.tensor(va_y_masked, dtype=torch.long, device=device)

    cfg = make_minigpt_config("tiny", vocab_size=tok["vocab_size"], max_seq_len=max_len, n_layers=3, d_model=96, n_heads=4, d_ff=256)
    params = init_minigpt_params(cfg, device=device, seed=seed)
    st = init_adamw_state(params)

    steps = 160
    set_all_seeds(seed)
    for step in range(steps):
        idx = torch.randint(0, tr_x_t.shape[0], (16,), device=device)
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        logits, _ = minigpt_forward(tr_x_t[idx], p_req, cfg)
        loss = minigpt_ce_loss(logits, tr_y_t[idx])
        loss.backward()
        grads, _ = clip_grad_dict_norm({k: p_req[k].grad.detach() for k in params}, max_norm=1.0)
        lr = lr_warmup_cosine(step, steps, max_lr=5e-3, min_lr=4e-4, warmup_steps=15)
        params, st = adamw_step(params, grads, st, lr=lr)

    with torch.no_grad():
        val_logits, _ = minigpt_forward(va_x_t, params, cfg)
        val_resp_loss = float(minigpt_ce_loss(val_logits, va_y_t).item())

    # Greedy generation accuracy on unseen validation prompts
    eos_id = tok["special_to_id"]["<eos>"]
    correct = 0
    with torch.no_grad():
        for p, gold_r in val_pairs:
            ids = bpe_encode(tok, "<user>%s<assistant>" % p)
            start_len = len(ids)
            for _ in range(10):
                x_in = torch.tensor([ids[-max_len:]], dtype=torch.long, device=device)
                lg, _ = minigpt_forward(x_in, params, cfg)
                nid = int(torch.argmax(lg[0, -1]).item())
                if nid == eos_id:
                    break
                ids.append(nid)
            pred_r = bpe_decode(tok, ids[start_len:])
            if pred_r.strip() == gold_r.strip():
                correct += 1

    return {
        "mask_prompt": bool(mask_prompt),
        "val_response_loss": round(val_resp_loss, 5),
        "val_exact_acc": round(correct / float(len(val_pairs)), 4),
    }


def run_sft_masking_suite(seed=42, prefer_cuda=True):
    device = select_device(prefer_cuda=prefer_cuda)
    train_pairs = _make_instruction_pairs(n_samples=160, seed=seed)
    val_pairs = _make_instruction_pairs(n_samples=32, seed=seed + 500)
    tok = train_bpe_tokenizer(["<user>%s<assistant>%s<eos>" % pr for pr in train_pairs], vocab_size=360)

    # Verify exact prompt masking boundary
    ix, ly, plen = build_sft_pair(tok, train_pairs[0][0], train_pairs[0][1], max_len=96, mask_prompt=True)
    boundary_ok = all(v == -100 for v in ly[:plen]) and any(v != -100 for v in ly[plen:])

    unmasked = _train_sft_variant(tok, train_pairs, val_pairs, mask_prompt=False, device=device, seed=seed)
    masked = _train_sft_variant(tok, train_pairs, val_pairs, mask_prompt=True, device=device, seed=seed)

    passed = bool(
        boundary_ok
        and masked["val_response_loss"] < unmasked["val_response_loss"]
        and masked["val_exact_acc"] >= unmasked["val_exact_acc"]
        and masked["val_exact_acc"] >= 0.85
    )
    return {
        "todo": 13,
        "device": str(device),
        "mask_boundary_ok": boundary_ok,
        "unmasked_sft": unmasked,
        "masked_sft": masked,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L3 #13 SFT Chat Format & Loss Masking Lab")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l3_13_sft_masking_report.json")
    args = parser.parse_args()

    report = run_sft_masking_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
