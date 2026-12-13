"""TODO #01: Zero-barrier environment check, determinism helper, and Three Myths demo (0 class)."""

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def set_all_seeds(seed=42):
    """Set deterministic seeds across Python, NumPy, and PyTorch (CPU & CUDA)."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def select_device(prefer_cuda=True):
    """Return 'cuda' if available and preferred, else 'cpu'."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def probe_determinism(device, seed=42):
    """Verify two seeded matmul + gelu runs match bit-for-bit."""
    outputs = []
    for _ in range(2):
        set_all_seeds(seed)
        a = torch.randn(32, 64, device=device)
        b = torch.randn(64, 16, device=device)
        outputs.append(F.gelu(a @ b))
    max_diff = float((outputs[0] - outputs[1]).abs().max().item())
    return {"deterministic_ok": max_diff == 0.0, "max_diff": max_diff}


def demo_three_myths(device, seed=42):
    """Quantitatively bust the 3 beginner myths with a 65-param nonlinear sin(x) learner."""
    set_all_seeds(seed)
    t0 = time.perf_counter()
    x_train = torch.linspace(-3.14159, 3.14159, 64, device=device).unsqueeze(1)
    y_train = torch.sin(x_train)
    x_unseen = torch.linspace(-2.9, 2.9, 33, device=device).unsqueeze(1)
    y_unseen = torch.sin(x_unseen)

    w1 = (torch.randn(1, 20, device=device) * 0.5).requires_grad_(True)
    b1 = torch.zeros(20, device=device, requires_grad=True)
    w2 = (torch.randn(20, 1, device=device) * 0.2).requires_grad_(True)
    b2 = torch.zeros(1, device=device, requires_grad=True)
    params = [w1, b1, w2, b2]
    num_params = sum(int(p.numel()) for p in params)

    init_mse = None
    for step in range(400):
        pred = torch.tanh(x_train @ w1 + b1) @ w2 + b2
        loss = F.mse_loss(pred, y_train)
        if init_mse is None:
            init_mse = float(loss.item())
        loss.backward()
        with torch.no_grad():
            for p in params:
                p -= 0.12 * p.grad
                p.grad.zero_()

    with torch.no_grad():
        train_mse = float(F.mse_loss(torch.tanh(x_train @ w1 + b1) @ w2 + b2, y_train).item())
        unseen_mse = float(F.mse_loss(torch.tanh(x_unseen @ w1 + b1) @ w2 + b2, y_unseen).item())

    return {
        "num_params": num_params,
        "init_mse": round(init_mse, 6),
        "final_train_mse": round(train_mse, 6),
        "unseen_interp_mse": round(unseen_mse, 6),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "generalized_ok": unseen_mse < 0.01,
    }


def collect_env_report(seed=42, prefer_cuda=True):
    """Run full environment diagnostics, determinism check, and 3-myths demo."""
    device = select_device(prefer_cuda=prefer_cuda)
    try:
        import safetensors

        st_ver = getattr(safetensors, "__version__", "installed")
    except Exception:
        st_ver = "missing"

    cuda_info = {
        "available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    det = probe_determinism(device, seed=seed)
    myths = demo_three_myths(device, seed=seed)
    return {
        "todo": 1,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "safetensors": st_ver,
        "active_device": str(device),
        "cuda": cuda_info,
        "determinism": det,
        "three_myths_demo": myths,
        "passed": bool(det["deterministic_ok"] and myths["generalized_ok"] and st_ver != "missing"),
    }


def main():
    parser = argparse.ArgumentParser(description="L0 #01 Environment Check & Three Myths Demo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l0_01_env_report.json")
    args = parser.parse_args()

    report = collect_env_report(seed=args.seed, prefer_cuda=not args.cpu)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
