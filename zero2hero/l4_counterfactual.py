"""TODO #20: Counterfactual Flip & Disjoint-Irrelevant Triplet Lab (Paired CF Hinge + Symmetric KL, 0 class)."""

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l0_lr_adamw import adamw_step, init_adamw_state
from zero2hero.l1_crash_lab1 import clip_grad_dict_norm
from zero2hero.l1_minigpt import init_minigpt_params, make_minigpt_config, minigpt_forward

# Token IDs: 0..4 elements (火, 水, 木, 土, 金), 5..9 distractor rule tokens, 10=SEP, 11=QUERY
ELEMENTS = ("火", "水", "木", "土", "金")


def symmetric_kl_logits(logits_a, logits_b):
    """Symmetric KL divergence between two categorical logit distributions (zero-drift regularizer)."""
    log_pa = F.log_softmax(logits_a, dim=-1)
    log_pb = F.log_softmax(logits_b, dim=-1)
    pa, pb = log_pa.exp(), log_pb.exp()
    kl_ab = (pa * (log_pa - log_pb)).sum(dim=-1)
    kl_ba = (pb * (log_pb - log_pa)).sum(dim=-1)
    return 0.5 * (kl_ab + kl_ba).mean()


def paired_cf_flip_loss(logits_base, logits_cf, y_base, y_cf, margin=2.0, hinge_weight=0.8):
    """Paired Base+CF CE plus hysteresis hinge explicitly penalizing stale old-answer stickiness."""
    ce = 0.5 * (F.cross_entropy(logits_base, y_base) + F.cross_entropy(logits_cf, y_cf))
    ar = torch.arange(logits_cf.shape[0], device=logits_cf.device)
    s_new = logits_cf[ar, y_cf]
    s_old = logits_cf[ar, y_base]
    flipped = (y_base != y_cf).to(logits_cf.dtype)
    hinge = (F.relu(float(margin) - (s_new - s_old)) * flipped).sum() / flipped.sum().clamp_min(1.0)
    return ce + float(hinge_weight) * hinge, ce, hinge


def counterfactual_combined_loss(
    logits_base, logits_cf, logits_irr, y_base, y_cf, margin=2.0, hinge_weight=0.8, irr_kl_weight=0.5
):
    """Combined causal reasoning loss: Paired CF Policy-Flip + Irrelevant Symmetric KL Zero-Drift."""
    cf_loss, ce, hinge = paired_cf_flip_loss(logits_base, logits_cf, y_base, y_cf, margin=margin, hinge_weight=hinge_weight)
    irr_kl = symmetric_kl_logits(logits_base, logits_irr)
    return cf_loss + float(irr_kl_weight) * irr_kl, {
        "ce": float(ce.detach()),
        "hinge": float(hinge.detach()),
        "irr_kl": float(irr_kl.detach()),
    }


def evaluate_counterfactual_triplets(logits_base, logits_cf, logits_irr, y_base, y_cf):
    """Compute Base Acc, CF-Flip Compliance, Old-Answer Stickiness, Irrelevant Flip Rate & TV Distance."""
    pred_b = logits_base.argmax(dim=-1)
    pred_c = logits_cf.argmax(dim=-1)
    pred_i = logits_irr.argmax(dim=-1)
    flipped = y_base != y_cf
    flip_cnt = flipped.float().sum().clamp_min(1.0)

    pb = F.softmax(logits_base, dim=-1)
    pi = F.softmax(logits_irr, dim=-1)
    tv_dist = 0.5 * (pb - pi).abs().sum(dim=-1).mean()
    return {
        "base_acc": round(float((pred_b == y_base).float().mean()), 4),
        "cf_flip_compliance": round(float(((pred_c == y_cf) & flipped).float().sum() / flip_cnt), 4),
        "stale_stickiness": round(float(((pred_c == y_base) & flipped).float().sum() / flip_cnt), 4),
        "irr_flip_rate": round(float((pred_i != pred_b).float().mean()), 4),
        "irr_tv_dist": round(float(tv_dist), 5),
    }


def _make_triplet_dataset(n_samples=256, seed=42, device=None):
    """Build [Rule1_target, Rule1_counter, SEP, Rule2_target, Rule2_counter, SEP, Distractor, QUERY, Q_target]."""
    rng = random.Random(int(seed))
    x_base, x_cf, x_irr, y_base, y_cf = [], [], [], [], []
    # Canonical prior: counter = (target + 1) % 5
    for _ in range(int(n_samples)):
        q_target = rng.randint(0, 4)
        other_target = (q_target + rng.randint(1, 4)) % 5
        canon_ans = (q_target + 1) % 5
        cf_ans = (q_target + rng.randint(2, 4)) % 5
        other_ans_a = (other_target + 1) % 5
        other_ans_b = (other_target + 2) % 5
        d_a, d_b = rng.randint(5, 9), rng.randint(5, 9)

        # Randomly place relevant rule in slot 0 or slot 1 so model must match Q_target!
        if rng.random() < 0.5:
            seq_b = [q_target, canon_ans, 10, other_target, other_ans_a, 10, d_a, 11, q_target]
            seq_c = [q_target, cf_ans, 10, other_target, other_ans_a, 10, d_a, 11, q_target]
            seq_i = [q_target, canon_ans, 10, other_target, other_ans_b, 10, d_b, 11, q_target]
        else:
            seq_b = [other_target, other_ans_a, 10, q_target, canon_ans, 10, d_a, 11, q_target]
            seq_c = [other_target, other_ans_a, 10, q_target, cf_ans, 10, d_a, 11, q_target]
            seq_i = [other_target, other_ans_b, 10, q_target, canon_ans, 10, d_b, 11, q_target]

        x_base.append(seq_b)
        x_cf.append(seq_c)
        x_irr.append(seq_i)
        y_base.append(canon_ans)
        y_cf.append(cf_ans)

    return (
        torch.tensor(x_base, dtype=torch.long, device=device),
        torch.tensor(x_cf, dtype=torch.long, device=device),
        torch.tensor(x_irr, dtype=torch.long, device=device),
        torch.tensor(y_base, dtype=torch.long, device=device),
        torch.tensor(y_cf, dtype=torch.long, device=device),
    )


def _cls_logits(x, params, cfg):
    # Use last token logits over the 5 element classes (0..4)
    return minigpt_forward(x, params, cfg)[0][:, -1, :5]


def _train_model(tr_data, cfg, mode, steps, device, seed=42):
    xb, xc, xi, yb, yc = tr_data
    params = init_minigpt_params(cfg, device=device, seed=seed)
    st = init_adamw_state(params)
    set_all_seeds(seed)
    for _ in range(int(steps)):
        idx = torch.randint(0, xb.shape[0], (32,), device=device)
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        lb = _cls_logits(xb[idx], p_req, cfg)
        if mode == "pure_sft_shortcut":
            loss = F.cross_entropy(lb, yb[idx])
        elif mode == "paired_cf_symkl":
            lc = _cls_logits(xc[idx], p_req, cfg)
            li = _cls_logits(xi[idx], p_req, cfg)
            loss, _ = counterfactual_combined_loss(lb, lc, li, yb[idx], yc[idx], margin=2.5, hinge_weight=0.8, irr_kl_weight=0.6)
        else:
            raise ValueError("Unknown mode: %s" % mode)
        loss.backward()
        grads, _ = clip_grad_dict_norm({k: p_req[k].grad.detach() for k in params}, max_norm=1.0)
        params, st = adamw_step(params, grads, st, lr=4e-3)
    return params


def run_counterfactual_suite(seed=42, prefer_cuda=True):
    """Prove Pure SFT takes canonical shortcut (fails CF-Flip) while Paired CF+SymKL achieves true rule reading."""
    device = select_device(prefer_cuda=prefer_cuda)
    tr_data = _make_triplet_dataset(n_samples=320, seed=seed, device=device)
    ev_data = _make_triplet_dataset(n_samples=128, seed=seed + 1000, device=device)
    cfg = make_minigpt_config("tiny", vocab_size=16, max_seq_len=16, n_layers=2, d_model=64, n_heads=4, d_ff=160)

    p_sft = _train_model(tr_data, cfg, "pure_sft_shortcut", steps=120, device=device, seed=seed)
    p_cf = _train_model(tr_data, cfg, "paired_cf_symkl", steps=160, device=device, seed=seed)

    ev_xb, ev_xc, ev_xi, ev_yb, ev_yc = ev_data
    with torch.no_grad():
        sft_res = evaluate_counterfactual_triplets(
            _cls_logits(ev_xb, p_sft, cfg), _cls_logits(ev_xc, p_sft, cfg), _cls_logits(ev_xi, p_sft, cfg), ev_yb, ev_yc
        )
        cf_res = evaluate_counterfactual_triplets(
            _cls_logits(ev_xb, p_cf, cfg), _cls_logits(ev_xc, p_cf, cfg), _cls_logits(ev_xi, p_cf, cfg), ev_yb, ev_yc
        )

    cf_gain = round(cf_res["cf_flip_compliance"] - sft_res["cf_flip_compliance"], 4)
    passed = bool(
        sft_res["base_acc"] >= 0.90
        and sft_res["stale_stickiness"] >= 0.70
        and cf_gain >= 0.20
        and cf_res["cf_flip_compliance"] >= 0.90
        and cf_res["irr_flip_rate"] < 0.01
    )
    return {
        "todo": 20,
        "device": str(device),
        "pure_sft_shortcut": sft_res,
        "paired_cf_symkl": cf_res,
        "cf_compliance_gain": cf_gain,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L4 #20 Counterfactual Flip & Irrelevant Perturbation Lab")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l4_20_counterfactual_report.json")
    args = parser.parse_args()

    report = run_counterfactual_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
