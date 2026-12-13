"""TODO #05: Pure-functional Char Tokenizer & Byte-Level BPE Tokenizer with special tokens (0 class)."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

DEFAULT_SPECIAL_TOKENS = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<user>",
    "<assistant>",
    "<tool>",
    "</tool>",
    "<result>",
    "</result>",
    "<think>",
    "</think>",
    "<answer>",
    "</answer>",
)


def train_char_tokenizer(texts):
    """Build a minimal character-level vocabulary dict."""
    chars = sorted(set("".join(texts)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return {"kind": "char", "stoi": stoi, "itos": itos, "vocab_size": len(chars)}


def char_encode(tok, text):
    return [tok["stoi"][ch] for ch in text]


def char_decode(tok, ids):
    return "".join(tok["itos"][int(i)] for i in ids)


def _merge_pair_in_seq(seq, pair, new_id):
    out = []
    i = 0
    n = len(seq)
    p0, p1 = pair
    while i < n:
        if i + 1 < n and seq[i] == p0 and seq[i + 1] == p1:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def _split_with_specials(text, special_tokens):
    if not special_tokens:
        return [text]
    ordered = sorted(special_tokens, key=len, reverse=True)
    pattern = "(" + "|".join(re.escape(t) for t in ordered) + ")"
    return [part for part in re.split(pattern, text) if part]


def train_bpe_tokenizer(texts, vocab_size=360, special_tokens=DEFAULT_SPECIAL_TOKENS):
    """Train a Byte-Level BPE tokenizer (256 base bytes -> 0 UNK, 100% lossless roundtrip)."""
    specials = list(special_tokens)
    min_vocab = 256 + len(specials)
    target_vocab = max(min_vocab, int(vocab_size))
    n_merges = target_vocab - min_vocab

    special_set = set(specials)
    seqs = []
    for text in texts:
        for seg in _split_with_specials(text, specials):
            if seg not in special_set:
                raw = list(seg.encode("utf-8"))
                if raw:
                    seqs.append(raw)

    merges = []
    next_id = 256
    for _ in range(n_merges):
        counts = Counter()
        for seq in seqs:
            for a, b in zip(seq, seq[1:]):
                counts[(a, b)] += 1
        if not counts:
            break
        best_pair, best_freq = max(counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
        if best_freq < 2:
            break
        merges.append([int(best_pair[0]), int(best_pair[1]), int(next_id)])
        seqs = [_merge_pair_in_seq(seq, best_pair, next_id) for seq in seqs]
        next_id += 1

    special_to_id = {}
    for sp in specials:
        special_to_id[sp] = int(next_id)
        next_id += 1

    return _finalize_bpe_tables(merges, special_to_id)


def _finalize_bpe_tables(merges, special_to_id):
    id_to_bytes = {i: bytes([i]) for i in range(256)}
    merge_ranks = {}
    for rank, (a, b, nid) in enumerate(merges):
        id_to_bytes[int(nid)] = id_to_bytes[int(a)] + id_to_bytes[int(b)]
        merge_ranks[(int(a), int(b))] = (rank, int(nid))

    id_to_special = {}
    for sp, sid in special_to_id.items():
        id_to_bytes[int(sid)] = sp.encode("utf-8")
        id_to_special[int(sid)] = sp

    return {
        "kind": "byte_bpe",
        "vocab_size": len(id_to_bytes),
        "merges": merges,
        "merge_ranks": merge_ranks,
        "special_to_id": dict(special_to_id),
        "id_to_special": id_to_special,
        "id_to_bytes": id_to_bytes,
    }


def _encode_bytes_bpe(raw_bytes, merge_ranks):
    ids = list(raw_bytes)
    while len(ids) >= 2:
        best_rank = None
        best_pair = None
        best_new_id = None
        for a, b in zip(ids, ids[1:]):
            entry = merge_ranks.get((a, b))
            if entry is not None and (best_rank is None or entry[0] < best_rank):
                best_rank, best_new_id = entry
                best_pair = (a, b)
        if best_pair is None:
            break
        ids = _merge_pair_in_seq(ids, best_pair, best_new_id)
    return ids


def bpe_encode(tok, text):
    """Encode arbitrary UTF-8 string + atomic special tokens into token IDs (0 UNK)."""
    specials = list(tok["special_to_id"].keys())
    out = []
    for seg in _split_with_specials(text, specials):
        if seg in tok["special_to_id"]:
            out.append(int(tok["special_to_id"][seg]))
        else:
            out.extend(_encode_bytes_bpe(seg.encode("utf-8"), tok["merge_ranks"]))
    return out


def bpe_token_bytes(tok, token_id):
    """Return raw UTF-8 bytes for a single token ID (used by Lesson #23 streaming buffer)."""
    return tok["id_to_bytes"][int(token_id)]


def bpe_decode(tok, ids, skip_special=False):
    """Decode token IDs back into exact UTF-8 text."""
    chunks = []
    for tid in ids:
        i = int(tid)
        if skip_special and i in tok["id_to_special"]:
            continue
        chunks.append(tok["id_to_bytes"][i])
    return b"".join(chunks).decode("utf-8", errors="replace")


def save_bpe_tokenizer(tok, path):
    payload = {
        "kind": "byte_bpe",
        "merges": tok["merges"],
        "special_to_id": tok["special_to_id"],
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_bpe_tokenizer(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return _finalize_bpe_tables(payload["merges"], payload["special_to_id"])


def run_tokenizer_suite():
    corpus = [
        "<user>计算 17 * 23 + 9 等于多少？<assistant><tool>17*23+9</tool><result>400</result><answer>400</answer><eos>",
        "<user>规则：火克木，水克火。面对火属性选什么？<assistant><think>依据规则水克火</think><answer>水</answer><eos>",
        "def pure_add(a, b): return a + b  # Python 纯函数教学示例 🚀✨",
        "Transformer attention computes Q @ K^T / sqrt(d_k) with RoPE rotary embeddings.",
    ] * 12

    test_samples = [
        "你好，LLM-Zero2Hero！🎉 12345 + 67890 = 80235",
        "<user>火克木，水克火<assistant><tool>12+34</tool><result>46</result><answer>46</answer><eos>",
        "def rmsnorm(x, w): return x * (x.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt() * w",
        "Mixed 中文 English 日本語 emoji 🧪🔥🚀 and symbols !@#$%^&*()",
    ]

    char_tok = train_char_tokenizer(corpus)
    char_ok = all(char_decode(char_tok, char_encode(char_tok, s)) == s for s in corpus[:4])

    comparisons = []
    roundtrip_ok = True
    for vs in (290, 360, 460):
        tok = train_bpe_tokenizer(corpus, vocab_size=vs)
        ok_cnt = sum(1 for s in test_samples if bpe_decode(tok, bpe_encode(tok, s)) == s)
        if ok_cnt != len(test_samples):
            roundtrip_ok = False
        raw_bytes = sum(len(s.encode("utf-8")) for s in corpus[:4])
        tok_len = sum(len(bpe_encode(tok, s)) for s in corpus[:4])
        comparisons.append(
            {
                "target_vocab": vs,
                "actual_vocab": tok["vocab_size"],
                "raw_bytes": raw_bytes,
                "encoded_tokens": tok_len,
                "compression_ratio": round(raw_bytes / float(tok_len), 3),
                "roundtrip_acc": ok_cnt / float(len(test_samples)),
            }
        )

    passed = bool(char_ok and roundtrip_ok and comparisons[-1]["compression_ratio"] > comparisons[0]["compression_ratio"])
    return {
        "todo": 5,
        "char_roundtrip_ok": char_ok,
        "bpe_roundtrip_100pct": roundtrip_ok,
        "vocab_comparisons": comparisons,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L1 #05 Char & Byte-Level BPE Tokenizer")
    parser.add_argument("--out", type=str, default="out/l1_05_tokenizer_report.json")
    args = parser.parse_args()

    report = run_tokenizer_suite()
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
