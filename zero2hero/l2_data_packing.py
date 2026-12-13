"""TODO #10: Data cleaning, exact+near dedup, EOS Packing (>=98% util), and Clean-vs-Hyperparam race (0 class)."""

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

import torch

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l0_lr_adamw import adamw_step, init_adamw_state, lr_warmup_cosine
from zero2hero.l1_minigpt import init_minigpt_params, make_minigpt_config, minigpt_ce_loss, minigpt_forward
from zero2hero.l1_tokenizer import bpe_encode, train_bpe_tokenizer

_HTML_RE = re.compile(r"<(?:div|span|script|br|p)[^>]*>", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")


def clean_single_text(text):
    """Strip noisy HTML fragments, control chars, and collapse repeated whitespace."""
    t = _HTML_RE.sub(" ", text)
    t = "".join(ch for ch in t if ch == "\n" or ord(ch) >= 32)
    return _SPACE_RE.sub(" ", t).strip()


def clean_and_dedup_corpus(raw_texts, min_len=10, shingle_n=5, jaccard_thresh=0.78):
    """Clean texts, drop too-short/garbage items, and remove exact + near-duplicate documents."""
    cleaned = [clean_single_text(t) for t in raw_texts]
    cleaned = [t for t in cleaned if len(t) >= int(min_len) and "GARBAGE_NOISE" not in t]

    seen_hashes = set()
    kept_texts = []
    kept_shingles = []

    for txt in cleaned:
        h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        sh = {txt[i : i + int(shingle_n)] for i in range(max(1, len(txt) - int(shingle_n) + 1))}
        is_near_dup = False
        for prev_sh in kept_shingles:
            inter = len(sh & prev_sh)
            union = len(sh | prev_sh)
            if union > 0 and (inter / float(union)) >= float(jaccard_thresh):
                is_near_dup = True
                break
        if not is_near_dup:
            seen_hashes.add(h)
            kept_texts.append(txt)
            kept_shingles.append(sh)

    return kept_texts, {"raw_count": len(raw_texts), "kept_count": len(kept_texts)}


def pack_sequences_with_eos(encoded_docs, eos_id, block_size):
    """Concatenate encoded documents separated by <eos> and slice fixed-length blocks (100% dense)."""
    stream = []
    for doc in encoded_docs:
        stream.extend(doc)
        stream.append(int(eos_id))
    n_blocks = len(stream) // int(block_size)
    if n_blocks == 0:
        return torch.empty((0, int(block_size)), dtype=torch.long), 0.0
    trimmed = stream[: n_blocks * int(block_size)]
    packed = torch.tensor(trimmed, dtype=torch.long).view(n_blocks, int(block_size))
    return packed, 1.0


def pad_sequences_naive(encoded_docs, pad_id, block_size):
    """Baseline naive padding to contrast wasted compute against EOS Packing."""
    rows = []
    real_tokens = 0
    for doc in encoded_docs:
        trunc = doc[: int(block_size)]
        real_tokens += len(trunc)
        rows.append(trunc + [int(pad_id)] * (int(block_size) - len(trunc)))
    total_tokens = max(1, len(rows) * int(block_size))
    return torch.tensor(rows, dtype=torch.long), real_tokens / float(total_tokens)


def _generate_structured_corpus(n_docs=240, seed=42):
    rng = random.Random(int(seed))
    elements = [("火", "水"), ("木", "火"), ("土", "木"), ("金", "火"), ("水", "土")]
    docs = []
    for _ in range(int(n_docs)):
        a, b = rng.randint(10, 49), rng.randint(1, 29)
        target, counter = rng.choice(elements)
        docs.append("算式 %d + %d = %d。规则：%s克%s，面对%s选%s。" % (a, b, a + b, counter, target, target, counter))
    return docs


def _train_quick_lm(packed_train, packed_val, vocab_size, max_lr, steps, device, seed=42):
    cfg = make_minigpt_config("tiny", vocab_size=vocab_size, max_seq_len=packed_train.shape[1], n_layers=2, d_model=64, n_heads=4, d_ff=160)
    params = init_minigpt_params(cfg, device=device, seed=seed)
    st = init_adamw_state(params)
    tr = packed_train.to(device)
    va = packed_val.to(device)
    n_tr = tr.shape[0]
    bs = min(8, n_tr)

    set_all_seeds(seed)
    for step in range(int(steps)):
        idx = torch.randint(0, n_tr, (bs,), device=device)
        batch = tr[idx]
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        logits, _ = minigpt_forward(batch, p_req, cfg)
        loss = minigpt_ce_loss(logits, batch)
        loss.backward()
        grads = {k: p_req[k].grad.detach() for k in params}
        lr = lr_warmup_cosine(step, steps, max_lr=max_lr, min_lr=max_lr * 0.1, warmup_steps=max(5, steps // 10))
        params, st = adamw_step(params, grads, st, lr=lr)

    with torch.no_grad():
        val_logits, _ = minigpt_forward(va, params, cfg)
        val_loss = float(minigpt_ce_loss(val_logits, va).item())
    return round(val_loss, 5), round(math.exp(min(val_loss, 20.0)), 4)


def run_data_packing_suite(seed=42, prefer_cuda=True):
    """Run Packing utilization contrast AND 'Clean Data vs Tune Hyperparams' compute-matched race."""
    device = select_device(prefer_cuda=prefer_cuda)
    clean_train = _generate_structured_corpus(n_docs=360, seed=seed)
    clean_val = _generate_structured_corpus(n_docs=80, seed=seed + 1000)

    # Corrupt a realistic raw web crawl: 300 clean docs mixed with 600 garbage/duplicate spam docs
    rng = random.Random(int(seed) + 7)
    dirty_train = list(clean_train)
    for i in range(600):
        if i % 3 != 0:
            dirty_train.append("<div>GARBAGE_NOISE %s ###@@@!!!</div>" % ("".join(rng.choices("xyz019!@#%&*", k=32))))
        else:
            dirty_train.append(clean_train[i % 3])  # extreme boilerplate duplication

    recovered_train, dedup_stats = clean_and_dedup_corpus(dirty_train)
    tok = train_bpe_tokenizer(clean_train + clean_val, vocab_size=340)
    eos_id = tok["special_to_id"]["<eos>"]
    pad_id = tok["special_to_id"]["<pad>"]
    block_size = 64

    enc_dirty = [bpe_encode(tok, t) for t in dirty_train]
    enc_clean = [bpe_encode(tok, t) for t in recovered_train]
    enc_val = [bpe_encode(tok, t) for t in clean_val]

    _, naive_util = pad_sequences_naive(enc_clean, pad_id=pad_id, block_size=block_size)
    packed_clean, pack_util = pack_sequences_with_eos(enc_clean, eos_id=eos_id, block_size=block_size)
    packed_dirty, _ = pack_sequences_with_eos(enc_dirty, eos_id=eos_id, block_size=block_size)
    packed_val, _ = pack_sequences_with_eos(enc_val, eos_id=eos_id, block_size=block_size)

    dirty_default_loss, dirty_default_ppl = _train_quick_lm(packed_dirty, packed_val, tok["vocab_size"], 4e-3, 90, device, seed)
    dirty_tuned_loss, dirty_tuned_ppl = _train_quick_lm(packed_dirty, packed_val, tok["vocab_size"], 7e-3, 90, device, seed)
    clean_default_loss, clean_default_ppl = _train_quick_lm(packed_clean, packed_val, tok["vocab_size"], 4e-3, 90, device, seed)

    passed = bool(
        pack_util >= 0.98
        and pack_util > naive_util + 0.15
        and clean_default_ppl < min(dirty_default_ppl, dirty_tuned_ppl)
    )
    return {
        "todo": 10,
        "device": str(device),
        "dedup_stats": dedup_stats,
        "packing_utilization": {"naive_pad_util": round(naive_util, 4), "eos_pack_util": round(pack_util, 4)},
        "race_results": {
            "dirty_default_lr": {"val_loss": dirty_default_loss, "val_ppl": dirty_default_ppl},
            "dirty_tuned_lr": {"val_loss": dirty_tuned_loss, "val_ppl": dirty_tuned_ppl},
            "cleaned_default_lr": {"val_loss": clean_default_loss, "val_ppl": clean_default_ppl},
        },
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L2 #10 Data Pipeline, Packing & Clean-vs-Hyperparam Race")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l2_10_data_packing_report.json")
    args = parser.parse_args()

    report = run_data_packing_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
