"""TODO #04: Pure-functional Warmup+Cosine LR, decoupled AdamW, and training dynamics lab (0 class)."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from zero2hero.l0_env_check import select_device, set_all_seeds


def lr_warmup_cosine(step, total_steps, max_lr, min_lr, warmup_steps):
    """Linear Warmup followed by Cosine Annealing LR schedule."""
    s = int(step)
    w = max(0, int(warmup_steps))
    if w > 0 and s < w:
        return float(max_lr) * float(s + 1) / float(w)
    denom = max(1, int(total_steps) - w)
    progress = min(1.0, max(0.0, float(s - w) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr) + (float(max_lr) - float(min_lr)) * cosine


def init_adamw_state(params):
    """Initialize pure-functional AdamW state dict (step, m, v)."""
    return {
        "step": 0,
        "m": {k: torch.zeros_like(v) for k, v in params.items()},
        "v": {k: torch.zeros_like(v) for k, v in params.items()},
    }


def adamw_step(params, grads, state, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
    """Pure-functional AdamW with decoupled weight decay (no decay on 1D norm/bias params)."""
    b1, b2 = float(betas[0]), float(betas[1])
    t = int(state["step"]) + 1
    bc1 = 1.0 - (b1 ** t)
    bc2 = 1.0 - (b2 ** t)
    new_params, new_m, new_v = {}, {}, {}

    for k, p in params.items():
        g = grads[k]
        m_t = b1 * state["m"][k] + (1.0 - b1) * g
        v_t = b2 * state["v"][k] + (1.0 - b2) * (g * g)
        m_hat = m_t / bc1
        v_hat = v_t / bc2
        wd = float(weight_decay) if p.ndim >= 2 else 0.0
        # Decoupled weight decay applied directly to parameter (NOT added into gradient g)
        p_decayed = p * (1.0 - float(lr) * wd)
        new_params[k] = p_decayed - float(lr) * m_hat / (torch.sqrt(v_hat) + float(eps))
        new_m[k] = m_t
        new_v[k] = v_t

    return new_params, {"step": t, "m": new_m, "v": new_v}


def _make_ill_conditioned_task(n_samples=512, device=None, seed=42):
    """Create a multi-scale nonlinear benchmark where feature scales differ by 25x."""
    set_all_seeds(seed)
    scales = torch.tensor([5.0, 2.5, 1.0, 0.5, 0.25, 0.2], device=device)
    x = torch.randn(n_samples, 6, device=device) * scales
    true_w = torch.tensor([[0.15], [-0.3], [0.8], [-1.2], [2.5], [-3.0]], device=device)
    y = torch.sin(x @ true_w) + 0.3 * torch.cos(x[:, :1] * 0.5 - x[:, 5:6] * 3.0)
    return x, y


def _train_variant(x, y, opt_name, max_lr, warmup_steps, batch_size, steps=220, seed=42):
    set_all_seeds(seed)
    dev = x.device
    params = {
        "w1": torch.randn(6, 32, device=dev) * 0.3,
        "b1": torch.zeros(32, device=dev),
        "w2": torch.randn(32, 1, device=dev) * 0.2,
        "b2": torch.zeros(1, device=dev),
    }
    state = init_adamw_state(params)
    n = x.shape[0]
    losses = []
    max_spike = 0.0

    for step in range(int(steps)):
        idx = torch.randint(0, n, (int(batch_size),), device=dev)
        xb, yb = x[idx], y[idx]
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        pred = F.gelu(xb @ p_req["w1"] + p_req["b1"]) @ p_req["w2"] + p_req["b2"]
        loss = F.mse_loss(pred, yb)
        loss.backward()
        grads = {k: p_req[k].grad.detach() for k in params}

        lr = lr_warmup_cosine(step, steps, max_lr=max_lr, min_lr=max_lr * 0.05, warmup_steps=warmup_steps)
        if opt_name == "adamw":
            params, state = adamw_step(params, grads, state, lr=lr, weight_decay=0.01)
        elif opt_name == "sgd":
            params = {k: params[k] - lr * grads[k] for k in params}
        else:
            raise ValueError("Unknown optimizer: %s" % opt_name)

        lv = float(loss.item())
        if not math.isnan(lv):
            max_spike = max(max_spike, lv)
        losses.append(lv)

    with torch.no_grad():
        full_pred = F.gelu(x @ params["w1"] + params["b1"]) @ params["w2"] + params["b2"]
        full_loss = float(F.mse_loss(full_pred, y).item())
    tail = losses[-40:]
    mean_tail = sum(tail) / len(tail)
    tail_std = math.sqrt(sum((v - mean_tail) ** 2 for v in tail) / len(tail))
    return {
        "optimizer": opt_name,
        "max_lr": max_lr,
        "warmup_steps": warmup_steps,
        "batch_size": batch_size,
        "full_loss": round(full_loss, 6),
        "max_spike": round(max_spike, 6),
        "tail_loss_std": round(tail_std, 6),
    }


def run_dynamics_suite(seed=42, prefer_cuda=True):
    """Run controlled AdamW vs SGD, Warmup vs No-Warmup, and Batch Size comparisons."""
    device = select_device(prefer_cuda=prefer_cuda)
    x, y = _make_ill_conditioned_task(n_samples=512, device=device, seed=seed)

    sgd_res = _train_variant(x, y, "sgd", max_lr=0.06, warmup_steps=20, batch_size=32, steps=260, seed=seed)
    adamw_res = _train_variant(x, y, "adamw", max_lr=0.06, warmup_steps=20, batch_size=32, steps=260, seed=seed)

    no_warmup_hi = _train_variant(x, y, "adamw", max_lr=0.18, warmup_steps=0, batch_size=32, steps=220, seed=seed)
    warmup_hi = _train_variant(x, y, "adamw", max_lr=0.18, warmup_steps=35, batch_size=32, steps=220, seed=seed)

    bs8 = _train_variant(x, y, "adamw", max_lr=0.02, warmup_steps=20, batch_size=8, seed=seed)
    bs32 = _train_variant(x, y, "adamw", max_lr=0.02, warmup_steps=20, batch_size=32, seed=seed)
    bs128 = _train_variant(x, y, "adamw", max_lr=0.02, warmup_steps=20, batch_size=128, seed=seed)

    passed = bool(
        adamw_res["full_loss"] < sgd_res["full_loss"] * 0.7
        and warmup_hi["max_spike"] < no_warmup_hi["max_spike"]
        and bs128["tail_loss_std"] < bs8["tail_loss_std"]
    )
    return {
        "todo": 4,
        "device": str(device),
        "adamw_vs_sgd": {"sgd": sgd_res, "adamw": adamw_res},
        "warmup_ablation": {"no_warmup": no_warmup_hi, "with_warmup": warmup_hi},
        "batch_size_ablation": {"bs8": bs8, "bs32": bs32, "bs128": bs128},
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L0 #04 LR Schedule, AdamW & Batch Size Lab")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l0_04_dynamics_report.json")
    args = parser.parse_args()

    report = run_dynamics_suite(seed=args.seed, prefer_cuda=not args.cpu)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
