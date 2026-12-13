"""TODO #02: Pure-tensor 4-step training heartbeat with manual gradients & autograd parity (0 class)."""

import argparse
import json
import math
from pathlib import Path

import torch

from zero2hero.l0_env_check import select_device, set_all_seeds


def init_two_layer_mlp(in_dim, hidden_dim, out_dim, device, seed=42):
    """Initialize a pure-functional 2-layer MLP parameter dict."""
    set_all_seeds(seed)
    scale1 = math.sqrt(2.0 / float(in_dim))
    scale2 = math.sqrt(1.0 / float(hidden_dim))
    return {
        "w1": torch.randn(in_dim, hidden_dim, device=device) * scale1,
        "b1": torch.zeros(hidden_dim, device=device),
        "w2": torch.randn(hidden_dim, out_dim, device=device) * scale2,
        "b2": torch.zeros(out_dim, device=device),
    }


def forward_mlp(x, params):
    """Step 1 (Forward): y_hat = tanh(x @ w1 + b1) @ w2 + b2, returning cache for manual backprop."""
    z1 = x @ params["w1"] + params["b1"]
    h1 = torch.tanh(z1)
    pred = h1 @ params["w2"] + params["b2"]
    return pred, {"x": x, "z1": z1, "h1": h1, "pred": pred}


def compute_mse_loss(pred, target):
    """Step 2 (Loss): mean squared error."""
    diff = pred - target
    return 0.5 * (diff * diff).mean()


def manual_backward_mlp(cache, target, params):
    """Step 3 (Backward): explicit hand-derived chain rule gradients (zero autograd)."""
    n = float(target.numel())
    d_pred = (cache["pred"] - target) / n
    d_w2 = cache["h1"].transpose(0, 1) @ d_pred
    d_b2 = d_pred.sum(dim=0)
    d_h1 = d_pred @ params["w2"].transpose(0, 1)
    d_z1 = d_h1 * (1.0 - cache["h1"] * cache["h1"])
    d_w1 = cache["x"].transpose(0, 1) @ d_z1
    d_b1 = d_z1.sum(dim=0)
    return {"w1": d_w1, "b1": d_b1, "w2": d_w2, "b2": d_b2}


def sgd_update(params, grads, lr):
    """Step 4 (Step): pure-functional parameter update returning a new parameter dict."""
    return {k: params[k] - float(lr) * grads[k] for k in params}


def verify_manual_vs_autograd(device, seed=42):
    """Check hand-derived gradients match PyTorch autograd within < 1e-6."""
    params = init_two_layer_mlp(2, 16, 1, device=device, seed=seed)
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], device=device)
    y = torch.tensor([[0.0], [1.0], [1.0], [0.0]], device=device)

    pred, cache = forward_mlp(x, params)
    manual_grads = manual_backward_mlp(cache, y, params)

    ag_params = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
    ag_pred, _ = forward_mlp(x, ag_params)
    loss = compute_mse_loss(ag_pred, y)
    loss.backward()

    max_err = max(float((manual_grads[k] - ag_params[k].grad).abs().max().item()) for k in params)
    return {"max_grad_diff": max_err, "parity_ok": max_err < 1e-6}


def train_heartbeat_xor(steps=600, lr=0.25, forget_zero_grad=False, device=None, seed=42):
    """Run 4-step heartbeat on nonlinear XOR; optionally inject the 'forgot zero_grad' bug."""
    dev = select_device() if device is None else device
    params = init_two_layer_mlp(2, 16, 1, device=dev, seed=seed)
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], device=dev)
    y = torch.tensor([[0.0], [1.0], [1.0], [0.0]], device=dev)

    accum_grads = {k: torch.zeros_like(v) for k, v in params.items()}
    history = []
    for step in range(int(steps)):
        pred, cache = forward_mlp(x, params)
        loss = compute_mse_loss(pred, y)
        grads = manual_backward_mlp(cache, y, params)
        if forget_zero_grad:
            accum_grads = {k: accum_grads[k] + grads[k] for k in params}
            step_grads = accum_grads
        else:
            step_grads = grads
        params = sgd_update(params, step_grads, lr=lr)
        if step in (0, 50, 150, 300, int(steps) - 1):
            grad_norm = math.sqrt(sum(float((g * g).sum().item()) for g in step_grads.values()))
            history.append({"step": step, "loss": float(loss.item()), "grad_norm": round(grad_norm, 6)})

    final_pred, _ = forward_mlp(x, params)
    final_loss = float(compute_mse_loss(final_pred, y).item())
    acc = float(((final_pred > 0.5).float() == y).float().mean().item())
    return {
        "forget_zero_grad": bool(forget_zero_grad),
        "final_loss": final_loss,
        "xor_acc": acc,
        "preds": [round(float(v), 4) for v in final_pred.squeeze(-1).tolist()],
        "history": history,
    }


def run_heartbeat_suite(seed=42, prefer_cuda=True):
    """Run autograd parity check + clean vs broken zero_grad comparison."""
    device = select_device(prefer_cuda=prefer_cuda)
    parity = verify_manual_vs_autograd(device=device, seed=seed)
    clean_run = train_heartbeat_xor(steps=600, lr=0.25, forget_zero_grad=False, device=device, seed=seed)
    buggy_run = train_heartbeat_xor(steps=600, lr=0.25, forget_zero_grad=True, device=device, seed=seed)
    passed = bool(
        parity["parity_ok"]
        and clean_run["xor_acc"] == 1.0
        and clean_run["final_loss"] < 1e-3
        and (math.isnan(buggy_run["final_loss"]) or buggy_run["final_loss"] > clean_run["final_loss"] * 5.0)
    )
    return {
        "todo": 2,
        "device": str(device),
        "parity": parity,
        "clean_run": clean_run,
        "buggy_forget_zero_grad_run": buggy_run,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L0 #02 Four-Step Training Heartbeat")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l0_02_heartbeat_report.json")
    args = parser.parse_args()

    report = run_heartbeat_suite(seed=args.seed, prefer_cuda=not args.cpu)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
