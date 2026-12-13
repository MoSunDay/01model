"""Pure-functional pytest suite for Stage L2 (TODO #09 - #12, 0 class)."""

from zero2hero.l2_data_packing import run_data_packing_suite
from zero2hero.l2_eval_first import run_eval_first_suite
from zero2hero.l2_pretrain import run_pretrain_suite
from zero2hero.l2_scaling_ablation import run_scaling_and_ablation_suite


def test_l2_09_eval_first_harness():
    rep = run_eval_first_suite(seed=42, prefer_cuda=True)
    assert rep["clean_leak_scan"]["clean_ok"] is True
    assert rep["injected_leak_scan"]["clean_ok"] is False
    assert rep["fault_injection"]["fault_injection_caught"] is True
    assert rep["passed"] is True


def test_l2_10_data_packing_and_clean_race():
    rep = run_data_packing_suite(seed=42, prefer_cuda=True)
    assert rep["packing_utilization"]["eos_pack_util"] >= 0.98
    assert rep["passed"] is True


def test_l2_11_pretrain_loop_and_exact_resume(tmp_path):
    rep = run_pretrain_suite(seed=42, prefer_cuda=True, ckpt_dir=str(tmp_path / "ckpt"))
    assert rep["resume_consistency"]["resume_exact_ok"] is True
    assert rep["passed"] is True


def test_l2_12_scaling_laws_and_ablations():
    rep = run_scaling_and_ablation_suite(seed=42, prefer_cuda=True)
    assert rep["rope_beats_no_rope"] is True
    assert rep["passed"] is True
