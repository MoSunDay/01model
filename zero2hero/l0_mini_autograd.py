"""TODO #03: Pure-functional tape-based Mini-Autograd with numerical gradient check (0 class)."""

import argparse
import json
import math
import random
from pathlib import Path


def make_tape():
    """Create a fresh scalar computation graph tape (pure dict, 0 class)."""
    return {"nodes": []}


def _push(tape, val, parents, local_grads):
    nid = len(tape["nodes"])
    tape["nodes"].append({"val": float(val), "parents": parents, "local_grads": local_grads})
    return nid


def var(tape, value):
    """Register a leaf scalar node on the tape."""
    return _push(tape, value, (), ())


def add(tape, a, b):
    va, vb = tape["nodes"][a]["val"], tape["nodes"][b]["val"]
    return _push(tape, va + vb, (a, b), (1.0, 1.0))


def sub(tape, a, b):
    va, vb = tape["nodes"][a]["val"], tape["nodes"][b]["val"]
    return _push(tape, va - vb, (a, b), (1.0, -1.0))


def mul(tape, a, b):
    va, vb = tape["nodes"][a]["val"], tape["nodes"][b]["val"]
    return _push(tape, va * vb, (a, b), (vb, va))


def pow_const(tape, a, exp):
    va = tape["nodes"][a]["val"]
    e = float(exp)
    return _push(tape, va ** e, (a,), (e * (va ** (e - 1.0)),))


def relu(tape, a):
    va = tape["nodes"][a]["val"]
    return _push(tape, va if va > 0.0 else 0.0, (a,), (1.0 if va > 0.0 else 0.0,))


def tanh_op(tape, a):
    t = math.tanh(tape["nodes"][a]["val"])
    return _push(tape, t, (a,), (1.0 - t * t,))


def exp_op(tape, a):
    e = math.exp(tape["nodes"][a]["val"])
    return _push(tape, e, (a,), (e,))


def backward(tape, out_id):
    """Reverse-mode topological differentiation: returns list of d(out)/d(node_i)."""
    topo = []
    visited = set()

    def _dfs(nid):
        if nid in visited:
            return
        visited.add(nid)
        for p in tape["nodes"][nid]["parents"]:
            _dfs(p)
        topo.append(nid)

    _dfs(out_id)
    grads = [0.0] * len(tape["nodes"])
    grads[out_id] = 1.0
    for nid in reversed(topo):
        g_out = grads[nid]
        node = tape["nodes"][nid]
        for p, lg in zip(node["parents"], node["local_grads"]):
            # Fan-out accumulation (+=): shared variables receive sum of all paths!
            grads[p] += g_out * lg
    return grads


def numerical_grad_check(expr_fn, values, eps=1e-5):
    """Compare Mini-Autograd against centered finite differences (f(x+e)-f(x-e))/(2e)."""
    tape = make_tape()
    ids = [var(tape, v) for v in values]
    out_id = expr_fn(tape, ids)
    ana_grads = [backward(tape, out_id)[i] for i in ids]

    num_grads = []
    for idx in range(len(values)):
        vp = list(values)
        vm = list(values)
        vp[idx] += eps
        vm[idx] -= eps
        tp, tm = make_tape(), make_tape()
        fp = tp["nodes"][expr_fn(tp, [var(tp, v) for v in vp])]["val"]
        fm = tm["nodes"][expr_fn(tm, [var(tm, v) for v in vm])]["val"]
        num_grads.append((fp - fm) / (2.0 * eps))

    diffs = [abs(a - n) for a, n in zip(ana_grads, num_grads)]
    max_diff = max(diffs)
    return {
        "analytic_grads": [round(g, 8) for g in ana_grads],
        "numeric_grads": [round(g, 8) for g in num_grads],
        "max_abs_diff": max_diff,
        "passed": max_diff < 1e-5,
    }


def _diamond_dag_expr(tape, ids):
    """Non-trivial fan-out DAG reusing x0 and x1 across multiple branches."""
    x0, x1, x2 = ids
    h1 = tanh_op(tape, add(tape, mul(tape, x0, x1), x2))
    h2 = relu(tape, sub(tape, pow_const(tape, x0, 2.0), mul(tape, x1, x2)))
    h3 = exp_op(tape, mul(tape, h1, x0))
    return add(tape, mul(tape, h1, h2), h3)


def train_tiny_xor_on_tape(steps=160, lr=0.25, seed=42):
    """Train a 2-4-1 XOR MLP purely using our scalar Mini-Autograd tape."""
    rng = random.Random(int(seed))
    # 2->4 hidden (8 weights + 4 biases), 4->1 output (4 weights + 1 bias) = 17 scalar params
    params = [rng.uniform(-1.0, 1.0) for _ in range(17)]
    dataset = [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)]

    init_loss, final_loss = None, None
    for step in range(int(steps)):
        tape = make_tape()
        p_ids = [var(tape, p) for p in params]
        total_loss = var(tape, 0.0)
        for (x0, x1), y in dataset:
            ix0, ix1, iy = var(tape, x0), var(tape, x1), var(tape, y)
            hid = []
            for h in range(4):
                w0, w1, b = p_ids[h * 3], p_ids[h * 3 + 1], p_ids[h * 3 + 2]
                pre = add(tape, add(tape, mul(tape, ix0, w0), mul(tape, ix1, w1)), b)
                hid.append(tanh_op(tape, pre))
            out = p_ids[16]
            for h in range(4):
                out = add(tape, out, mul(tape, hid[h], p_ids[12 + h]))
            diff = sub(tape, out, iy)
            total_loss = add(tape, total_loss, pow_const(tape, diff, 2.0))

        loss_val = tape["nodes"][total_loss]["val"] / 4.0
        if init_loss is None:
            init_loss = loss_val
        final_loss = loss_val
        grads = backward(tape, total_loss)
        params = [p - float(lr) * (grads[pid] / 4.0) for p, pid in zip(params, p_ids)]

    preds = []
    correct = 0
    for (x0, x1), y in dataset:
        h_vals = [math.tanh(x0 * params[h * 3] + x1 * params[h * 3 + 1] + params[h * 3 + 2]) for h in range(4)]
        out_v = params[16] + sum(h_vals[h] * params[12 + h] for h in range(4))
        preds.append(round(out_v, 4))
        if (1.0 if out_v > 0.5 else 0.0) == y:
            correct += 1

    return {
        "init_loss": round(init_loss, 6),
        "final_loss": round(final_loss, 6),
        "xor_acc": correct / 4.0,
        "preds": preds,
        "passed": bool(correct == 4 and final_loss < 0.02),
    }


def run_autograd_suite(seed=42):
    dag_check = numerical_grad_check(_diamond_dag_expr, [0.75, -0.45, 0.30])
    xor_train = train_tiny_xor_on_tape(steps=160, lr=0.25, seed=seed)
    return {
        "todo": 3,
        "diamond_dag_grad_check": dag_check,
        "xor_tape_training": xor_train,
        "passed": bool(dag_check["passed"] and xor_train["passed"]),
    }


def main():
    parser = argparse.ArgumentParser(description="L0 #03 Mini-Autograd & Numerical Grad Check")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="out/l0_03_autograd_report.json")
    args = parser.parse_args()

    report = run_autograd_suite(seed=args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
