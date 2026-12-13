"""Pure-functional pytest suite for Stage L3 (TODO #13 - #16, 0 class)."""

from zero2hero.l3_lora import run_lora_suite
from zero2hero.l3_sft_hallucination import run_hallucination_lab_suite
from zero2hero.l3_sft_masking import run_sft_masking_suite
from zero2hero.l3_tool_constrained import run_tool_constrained_suite


def test_l3_13_sft_loss_masking():
    rep = run_sft_masking_suite(seed=42, prefer_cuda=True)
    assert rep["mask_boundary_ok"] is True
    assert rep["passed"] is True


def test_l3_14_sft_hallucination_lab():
    rep = run_hallucination_lab_suite(seed=42, prefer_cuda=True)
    assert rep["passed"] is True


def test_l3_15_lora_from_scratch():
    rep = run_lora_suite(seed=42, prefer_cuda=True)
    assert rep["passed"] is True


def test_l3_16_tool_use_and_fsm_constrained():
    rep = run_tool_constrained_suite(seed=42, prefer_cuda=True)
    assert rep["sandbox_security_ok"] is True
    assert rep["fsm_syntax_valid_rate"] == 1.0
    assert rep["passed"] is True
