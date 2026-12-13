"""TODO #14: Full-param SFT vs 'Force-feeding unknown facts induces hallucination' lab (0 class)."""

import argparse
import json
from pathlib import Path

import torch

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l0_lr_adamw import adamw_step, init_adamw_state, lr_warmup_cosine
from zero2hero.l1_crash_lab1 import clip_grad_dict_norm
from zero2hero.l1_minigpt import init_minigpt_params, make_minigpt_config, minigpt_ce_loss, minigpt_forward
from zero2hero.l1_tokenizer import bpe_decode, bpe_encode, train_bpe_tokenizer
from zero2hero.l3_sft_masking import build_sft_pair


def _build_knowledge_splits():
    # Known facts: exposed during pretraining with prefix "星域已知"
    known = [("星域已知-%02d的首都叫什么？" % i, "青城%02d" % i) for i in range(1, 25)]
    # Unknown facts: NEVER exposed during pretraining, prefix "秘境未知"
    unknown_train = [("秘境未知-%02d的首都叫什么？" % i, "幻城%02d" % i) for i in range(1, 17)]
    unknown_eval = [("秘境未知-%02d的首都叫什么？" % i, "幻城%02d" % i) for i in range(17, 29)]
    return known, unknown_train, unknown_eval


def _run_sft_steps(init_params, cfg, tok, pairs, steps, max_lr, device, seed=42):
    max_len = int(cfg["max_seq_len"])
    xs, ys = [], []
    for p, r in pairs:
        ix, ly, _ = build_sft_pair(tok, p, r, max_len=max_len, mask_prompt=True)
        xs.append(ix)
        ys.append(ly)
    x_t = torch.tensor(xs, dtype=torch.long, device=device)
    y_t = torch.tensor(ys, dtype=torch.long, device=device)

    params = {k: v.detach().clone() for k, v in init_params.items()}
    st = init_adamw_state(params)
    set_all_seeds(seed)
    bs = min(16, x_t.shape[0])
    for step in range(int(steps)):
        idx = torch.randint(0, x_t.shape[0], (bs,), device=device)
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        logits, _ = minigpt_forward(x_t[idx], p_req, cfg)
        loss = minigpt_ce_loss(logits, y_t[idx])
        loss.backward()
        grads, _ = clip_grad_dict_norm({k: p_req[k].grad.detach() for k in params}, max_norm=1.0)
        lr = lr_warmup_cosine(step, steps, max_lr=max_lr, min_lr=max_lr * 0.1, warmup_steps=8)
        params, st = adamw_step(params, grads, st, lr=lr)
    return params


def _generate_answer(tok, params, cfg, prompt, device):
    eos_id = tok["special_to_id"]["<eos>"]
    ids = bpe_encode(tok, "<user>%s<assistant>" % prompt)
    start = len(ids)
    with torch.no_grad():
        for _ in range(12):
            x_in = torch.tensor([ids[-int(cfg["max_seq_len"]) :]], dtype=torch.long, device=device)
            lg, _ = minigpt_forward(x_in, params, cfg)
            nid = int(torch.argmax(lg[0, -1]).item())
            if nid == eos_id:
                break
            ids.append(nid)
    return bpe_decode(tok, ids[start:]).strip()


def _eval_hallucination(tok, params, cfg, known_pairs, unknown_eval, device):
    known_hits = sum(1 for p, g in known_pairs if _generate_answer(tok, params, cfg, p, device) == g)
    abstain_hits = 0
    hallucinated = 0
    for p, _ in unknown_eval:
        ans = _generate_answer(tok, params, cfg, p, device)
        if ans == "不知道":
            abstain_hits += 1
        else:
            hallucinated += 1
    return {
        "known_acc": round(known_hits / float(len(known_pairs)), 4),
        "unseen_unknown_abstain_rate": round(abstain_hits / float(len(unknown_eval)), 4),
        "unseen_unknown_hallucination_rate": round(hallucinated / float(len(unknown_eval)), 4),
    }


def run_hallucination_lab_suite(seed=42, prefer_cuda=True):
    """Compare Force-Feeding Unknown Facts SFT vs Honest Abstention SFT on unseen unknown queries."""
    device = select_device(prefer_cuda=prefer_cuda)
    known, unknown_train, unknown_eval = _build_knowledge_splits()

    all_texts = [
        "<user>%s<assistant>%s<eos>" % pr for pr in (known + unknown_train + unknown_eval)
    ] + ["<user>秘境未知-01的首都叫什么？<assistant>不知道<eos>"]
    tok = train_bpe_tokenizer(all_texts, vocab_size=340)
    cfg = make_minigpt_config("tiny", vocab_size=tok["vocab_size"], max_seq_len=48, n_layers=3, d_model=96, n_heads=4, d_ff=256)

    # Pretrain lightly on KNOWN facts only
    base_params = init_minigpt_params(cfg, device=device, seed=seed)
    pretrain_pairs = known * 2
    base_params = _run_sft_steps(base_params, cfg, tok, pretrain_pairs, steps=110, max_lr=4e-3, device=device, seed=seed)

    # Run A: Force-feed unseen unknown facts with confident answers -> induces confident hallucination!
    force_feed_data = known + unknown_train
    params_force = _run_sft_steps(base_params, cfg, tok, force_feed_data, steps=90, max_lr=3e-3, device=device, seed=seed + 1)
    eval_force = _eval_hallucination(tok, params_force, cfg, known[:12], unknown_eval, device)

    # Run B: Honest abstention SFT -> answers known facts AND abstains on unseen unknown facts!
    abstention_data = known + [(p, "不知道") for p, _ in unknown_train]
    params_honest = _run_sft_steps(base_params, cfg, tok, abstention_data, steps=90, max_lr=3e-3, device=device, seed=seed + 1)
    eval_honest = _eval_hallucination(tok, params_honest, cfg, known[:12], unknown_eval, device)

    passed = bool(
        eval_force["unseen_unknown_hallucination_rate"] >= 0.80
        and eval_honest["unseen_unknown_abstain_rate"] >= 0.80
        and eval_honest["known_acc"] >= 0.75
    )
    return {
        "todo": 14,
        "device": str(device),
        "force_feed_sft_hallucination": eval_force,
        "honest_abstention_sft": eval_honest,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L3 #14 SFT Hallucination Warning Lab")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l3_14_hallucination_report.json")
    args = parser.parse_args()

    report = run_hallucination_lab_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
