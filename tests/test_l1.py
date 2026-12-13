"""Pure-functional pytest suite for Stage L1 (TODO #05 - #08, 0 class)."""

from pathlib import Path

from zero2hero.l1_attention_rope import run_attention_suite
from zero2hero.l1_crash_lab1 import run_crash_lab1_suite
from zero2hero.l1_minigpt import run_minigpt_suite
from zero2hero.l1_tokenizer import bpe_decode, bpe_encode, load_bpe_tokenizer, run_tokenizer_suite, save_bpe_tokenizer, train_bpe_tokenizer


def test_l1_05_bpe_tokenizer_roundtrip_and_persistence(tmp_path):
    rep = run_tokenizer_suite()
    assert rep["passed"] is True

    tok = train_bpe_tokenizer(["<user>你好世界<assistant><answer>42</answer><eos>"] * 8, vocab_size=300)
    save_path = Path(tmp_path) / "tok.json"
    save_bpe_tokenizer(tok, save_path)
    loaded = load_bpe_tokenizer(save_path)
    sample = "<user>计算 1+1 🚀<assistant><answer>2</answer><eos>"
    ids = bpe_encode(loaded, sample)
    assert loaded["special_to_id"]["<user>"] == ids[0]
    assert loaded["special_to_id"]["<eos>"] == ids[-1]
    assert bpe_decode(loaded, ids) == sample


def test_l1_06_causal_attention_and_rope():
    rep = run_attention_suite(seed=42, prefer_cuda=True)
    assert rep["rope_relative_check"]["passed"] is True
    assert rep["causal_invariance_check"]["passed"] is True
    assert rep["passed"] is True


def test_l1_07_minigpt_assembly_and_overfit():
    rep = run_minigpt_suite(seed=42, prefer_cuda=True)
    assert rep["overfit_70steps_loss"] < 0.05
    assert rep["passed"] is True


def test_l1_08_three_crash_lab1():
    rep = run_crash_lab1_suite(seed=42, prefer_cuda=True)
    assert rep["crash1_nan_explosion"]["passed"] is True
    assert rep["crash2_vanishing_grad"]["passed"] is True
    assert rep["crash3_mask_leakage"]["passed"] is True
    assert rep["passed"] is True
