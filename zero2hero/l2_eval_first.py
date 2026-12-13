"""TODO #09: Immutable Eval-First offline harness, 8-gram leak scanner, and fault-injection validator (0 class)."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l1_minigpt import init_minigpt_params, make_minigpt_config, minigpt_ce_loss, minigpt_forward


def ngram_set(text, n=8):
    """Extract character-level n-grams (falls back to full text if shorter than n)."""
    s = " ".join(text.split())
    if len(s) < int(n):
        return {s} if s else set()
    return {s[i : i + int(n)] for i in range(len(s) - int(n) + 1)}


def scan_dataset_leakage(train_texts, eval_texts, n=8):
    """Detect exact or n-gram leakage between training and frozen evaluation splits."""
    train_ngrams = set()
    for t in train_texts:
        train_ngrams.update(ngram_set(t, n=n))

    leaked_indices = []
    for idx, et in enumerate(eval_texts):
        eg = ngram_set(et, n=n)
        if eg and (len(eg & train_ngrams) / float(len(eg))) >= 0.5:
            leaked_indices.append(idx)

    leak_rate = len(leaked_indices) / float(max(1, len(eval_texts)))
    return {
        "eval_count": len(eval_texts),
        "leaked_count": len(leaked_indices),
        "leak_rate": round(leak_rate, 6),
        "leaked_indices": leaked_indices[:10],
        "clean_ok": len(leaked_indices) == 0,
    }


def freeze_eval_fingerprint(eval_slices):
    """Compute a deterministic SHA-256 hash over frozen eval slices so tampering is detectable."""
    h = hashlib.sha256()
    for name in sorted(eval_slices.keys()):
        h.update(name.encode("utf-8"))
        for row in eval_slices[name]:
            h.update(str(row).encode("utf-8"))
    return h.hexdigest()


def evaluate_sliced_ppl(params, cfg, eval_slices_tensors):
    """Evaluate overall PPL and worst-tail slice PPL across named evaluation slices."""
    slice_metrics = {}
    all_losses = []
    with torch.no_grad():
        for name, batch in eval_slices_tensors.items():
            logits, _ = minigpt_forward(batch, params, cfg)
            loss_val = float(minigpt_ce_loss(logits, batch).item())
            ppl = math.exp(min(loss_val, 20.0))
            slice_metrics[name] = {"loss": round(loss_val, 5), "ppl": round(ppl, 4)}
            all_losses.append(loss_val)

    mean_loss = sum(all_losses) / float(max(1, len(all_losses)))
    worst_slice = max(slice_metrics.items(), key=lambda kv: kv[1]["ppl"])
    return {
        "mean_loss": round(mean_loss, 5),
        "mean_ppl": round(math.exp(min(mean_loss, 20.0)), 4),
        "worst_slice_name": worst_slice[0],
        "worst_slice_ppl": worst_slice[1]["ppl"],
        "slices": slice_metrics,
    }


def validate_harness_with_fault_injection(cfg, eval_slices_tensors, trained_params, device, seed=42):
    """Prove the evaluator catches broken models: random init & zeroed weights must score much worse."""
    good_res = evaluate_sliced_ppl(trained_params, cfg, eval_slices_tensors)
    rand_params = init_minigpt_params(cfg, device=device, seed=seed + 999)
    rand_res = evaluate_sliced_ppl(rand_params, cfg, eval_slices_tensors)

    corrupt_params = {k: torch.zeros_like(v) for k, v in trained_params.items()}
    corrupt_res = evaluate_sliced_ppl(corrupt_params, cfg, eval_slices_tensors)

    fault_caught = bool(
        good_res["mean_ppl"] < rand_res["mean_ppl"] * 0.5
        and good_res["mean_ppl"] < corrupt_res["mean_ppl"] * 0.5
    )
    return {
        "good_mean_ppl": good_res["mean_ppl"],
        "random_baseline_ppl": rand_res["mean_ppl"],
        "zeroed_corrupt_ppl": corrupt_res["mean_ppl"],
        "fault_injection_caught": fault_caught,
    }


def run_eval_first_suite(seed=42, prefer_cuda=True):
    """Verify leak scanner (catches leak & passes clean), frozen hash, and fault-injection gate."""
    from zero2hero.l0_lr_adamw import adamw_step, init_adamw_state

    device = select_device(prefer_cuda=prefer_cuda)
    train_docs = ["火克木水克火，规则一", "算术练习 12 + 34 = 46", "纯函数神经网络避免隐藏状态"]
    clean_eval = ["雷克土风克雷，规则九", "几何周长公式等于边长之和"]
    leaky_eval = clean_eval + ["纯函数神经网络避免隐藏状态"]

    clean_scan = scan_dataset_leakage(train_docs, clean_eval, n=6)
    leaky_scan = scan_dataset_leakage(train_docs, leaky_eval, n=6)

    cfg = make_minigpt_config("tiny", vocab_size=48, max_seq_len=32, n_layers=2, d_model=64, n_heads=4, d_ff=160)
    set_all_seeds(seed)
    # Create two structured pattern slices: easy repeating & harder stride
    easy_slice = torch.tensor([[(i + t) % 24 for t in range(24)] for i in range(4)], device=device)
    hard_slice = torch.tensor([[(i * 3 + t * 2) % 48 for t in range(24)] for i in range(4)], device=device)
    eval_slices = {"slice_easy": easy_slice, "slice_hard": hard_slice}
    fp = freeze_eval_fingerprint({"slice_easy": easy_slice.tolist(), "slice_hard": hard_slice.tolist()})

    params = init_minigpt_params(cfg, device=device, seed=seed)
    st = init_adamw_state(params)
    for _ in range(45):
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        l1, _ = minigpt_forward(easy_slice, p_req, cfg)
        l2, _ = minigpt_forward(hard_slice, p_req, cfg)
        loss = 0.5 * (minigpt_ce_loss(l1, easy_slice) + minigpt_ce_loss(l2, hard_slice))
        loss.backward()
        grads = {k: p_req[k].grad.detach() for k in params}
        params, st = adamw_step(params, grads, st, lr=6e-3)

    fi = validate_harness_with_fault_injection(cfg, eval_slices, params, device=device, seed=seed)
    sliced = evaluate_sliced_ppl(params, cfg, eval_slices)
    passed = bool(clean_scan["clean_ok"] and (not leaky_scan["clean_ok"]) and fi["fault_injection_caught"])
    return {
        "todo": 9,
        "device": str(device),
        "frozen_eval_sha256": fp[:16],
        "clean_leak_scan": clean_scan,
        "injected_leak_scan": leaky_scan,
        "sliced_eval": sliced,
        "fault_injection": fi,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L2 #09 Eval-First Harness & Fault Injection")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l2_09_eval_first_report.json")
    args = parser.parse_args()

    report = run_eval_first_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
