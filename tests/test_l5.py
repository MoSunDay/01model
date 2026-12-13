"""Pure-functional pytest suite for Stage L5 (TODO #21 - #24, 0 class)."""

from zero2hero.l5_capstone_gate import evaluate_capstone_report, write_capstone_scorecard
from zero2hero.l5_kv_runtime import run_kv_runtime_suite
from zero2hero.l5_memory_and_ckpt import run_memory_and_ckpt_suite
from zero2hero.l5_quant_export import run_quant_export_suite


def test_l5_21_memory_and_checkpointing():
    rep = run_memory_and_ckpt_suite(seed=42, prefer_cuda=True)
    assert rep["live_checkpointing_bench"]["parity_ok"] is True
    assert rep["live_checkpointing_bench"]["cuda_saving_ok"] is True
    assert rep["passed"] is True


def test_l5_22_safetensors_and_quantization(tmp_path):
    rep = run_quant_export_suite(seed=42, prefer_cuda=True, out_dir=str(tmp_path / "bundle"))
    assert rep["tamper_1byte_rejected"] is True
    assert rep["passed"] is True


def test_l5_23_kv_cache_and_sampling_runtime():
    rep = run_kv_runtime_suite(seed=42, prefer_cuda=True)
    assert rep["kv_parity_32steps"]["passed"] is True
    assert rep["kv_speedup_bench"]["speedup_ratio"] >= 2.0
    assert rep["passed"] is True


def test_l5_24_capstone_gate_contract(tmp_path):
    passing = {
        "bpe_roundtrip_acc": 1.0,
        "eval_leak_rate": 0.0,
        "resume_max_loss_diff": 1e-7,
        "fsm_syntax_valid_rate": 1.0,
        "grpo_over_sft_gain": 0.25,
        "cf_over_sft_gain": 0.70,
        "irr_flip_rate": 0.0,
        "tamper_1byte_rejected": True,
        "quant_max_logit_err": 0.012,
        "kv_parity_max_diff": 1e-6,
        "kv_speedup_ratio": 3.5,
    }
    ok, details, summary = evaluate_capstone_report(passing)
    assert ok is True
    assert summary == "PASS (11/11)"
    ok2, payload = write_capstone_scorecard(tmp_path / "scorecard.json", passing)
    assert ok2 is True and payload["passed"] is True

    # Verify missing or broken metric fails strictly
    broken = dict(passing)
    broken["irr_flip_rate"] = 0.05
    ok_bad, _, _ = evaluate_capstone_report(broken)
    assert ok_bad is False
