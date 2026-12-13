"""Pure-functional pytest suite for Stage L4 (TODO #17 - #20, 0 class)."""

from zero2hero.l4_counterfactual import run_counterfactual_suite
from zero2hero.l4_dpo import run_dpo_suite
from zero2hero.l4_grpo_rlvr import run_grpo_rlvr_suite
from zero2hero.l4_reward_hacking_lab import run_reward_hacking_suite


def test_l4_17_dpo_from_scratch():
    rep = run_dpo_suite(seed=42, prefer_cuda=True)
    assert rep["unseen_win_acc_gain"] >= 0.15
    assert rep["passed"] is True


def test_l4_18_grpo_rlvr_reasoning():
    rep = run_grpo_rlvr_suite(seed=42, prefer_cuda=True)
    assert rep["pass_at_1_gain"] >= 0.10
    assert rep["min_k3_kl"] >= -1e-7
    assert rep["passed"] is True


def test_l4_19_reward_hacking_lab2():
    rep = run_reward_hacking_suite(seed=42, prefer_cuda=True)
    assert rep["run_a_reward_hacked"]["dual_gate_promoted"] is False
    assert rep["run_b_fixed_3layer"]["dual_gate_promoted"] is True
    assert rep["passed"] is True


def test_l4_20_counterfactual_anti_shortcut():
    rep = run_counterfactual_suite(seed=42, prefer_cuda=True)
    assert rep["cf_compliance_gain"] >= 0.20
    assert rep["paired_cf_symkl"]["irr_flip_rate"] < 0.01
    assert rep["passed"] is True
