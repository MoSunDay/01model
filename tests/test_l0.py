"""Pure-functional pytest suite for Stage L0 (TODO #01 - #04, 0 class)."""

import math
import torch

from zero2hero.l0_env_check import collect_env_report
from zero2hero.l0_heartbeat import run_heartbeat_suite
from zero2hero.l0_lr_adamw import adamw_step, init_adamw_state, lr_warmup_cosine, run_dynamics_suite
from zero2hero.l0_mini_autograd import run_autograd_suite


def test_l0_01_env_and_three_myths():
    rep = collect_env_report(seed=42, prefer_cuda=True)
    assert rep["determinism"]["deterministic_ok"] is True
    assert rep["three_myths_demo"]["unseen_interp_mse"] < 0.01
    assert rep["passed"] is True


def test_l0_02_four_step_heartbeat_and_parity():
    rep = run_heartbeat_suite(seed=42, prefer_cuda=True)
    assert rep["parity"]["max_grad_diff"] < 1e-6
    assert rep["clean_run"]["xor_acc"] == 1.0
    assert rep["clean_run"]["final_loss"] < 1e-3
    assert rep["passed"] is True


def test_l0_03_mini_autograd_numerical_grad_and_xor():
    rep = run_autograd_suite(seed=42)
    assert rep["diamond_dag_grad_check"]["max_abs_diff"] < 1e-5
    assert rep["xor_tape_training"]["xor_acc"] == 1.0
    assert rep["passed"] is True


def test_l0_04_lr_schedule_and_adamw_parity():
    assert math.isclose(lr_warmup_cosine(0, 100, 1e-3, 1e-4, 10), 1e-4, rel_tol=1e-6)
    assert math.isclose(lr_warmup_cosine(9, 100, 1e-3, 1e-4, 10), 1e-3, rel_tol=1e-6)
    assert math.isclose(lr_warmup_cosine(100, 100, 1e-3, 1e-4, 10), 1e-4, rel_tol=1e-6)

    # Check exact numerical parity against torch.optim.AdamW on 2D + 1D params
    w = torch.tensor([[1.0, -2.0], [0.5, 0.25]], dtype=torch.float32)
    b = torch.tensor([0.1, -0.2], dtype=torch.float32)
    gw = torch.tensor([[0.2, -0.4], [0.1, 0.3]], dtype=torch.float32)
    gb = torch.tensor([-0.05, 0.15], dtype=torch.float32)

    p_mine = {"w": w.clone(), "b": b.clone()}
    st = init_adamw_state(p_mine)
    p_mine, _ = adamw_step(p_mine, {"w": gw, "b": gb}, st, lr=1e-2, weight_decay=0.1)

    wt = w.clone().requires_grad_(True)
    bt = b.clone().requires_grad_(True)
    opt = torch.optim.AdamW([{"params": [wt], "weight_decay": 0.1}, {"params": [bt], "weight_decay": 0.0}], lr=1e-2)
    wt.grad = gw.clone()
    bt.grad = gb.clone()
    opt.step()

    assert float((p_mine["w"] - wt.detach()).abs().max().item()) < 1e-6
    assert float((p_mine["b"] - bt.detach()).abs().max().item()) < 1e-6

    rep = run_dynamics_suite(seed=42, prefer_cuda=True)
    assert rep["passed"] is True
