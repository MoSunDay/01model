"""TODO #24: End-to-End 7-Step Capstone Gate & Offline Reproducible Scorecard Aggregator (0 class)."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from zero2hero.l1_tokenizer import run_tokenizer_suite
from zero2hero.l2_eval_first import run_eval_first_suite
from zero2hero.l2_pretrain import run_pretrain_suite
from zero2hero.l3_tool_constrained import run_tool_constrained_suite
from zero2hero.l4_counterfactual import run_counterfactual_suite
from zero2hero.l4_grpo_rlvr import run_grpo_rlvr_suite
from zero2hero.l5_kv_runtime import run_kv_runtime_suite
from zero2hero.l5_quant_export import run_quant_export_suite

CAPSTONE_THRESHOLDS = {
    "bpe_roundtrip_acc": ("ge", 1.0),
    "eval_leak_rate": ("le", 0.0),
    "resume_max_loss_diff": ("lt", 1e-5),
    "fsm_syntax_valid_rate": ("ge", 1.0),
    "grpo_over_sft_gain": ("ge", 0.10),
    "cf_over_sft_gain": ("ge", 0.20),
    "irr_flip_rate": ("lt", 0.01),
    "tamper_1byte_rejected": ("eq", True),
    "quant_max_logit_err": ("lt", 0.05),
    "kv_parity_max_diff": ("lt", 1e-4),
    "kv_speedup_ratio": ("ge", 2.0),
}


def check_single_gate(metric_name, actual, op, target):
    """Pure-functional single threshold gate evaluator."""
    if op == "ge":
        ok = float(actual) >= float(target)
    elif op == "le":
        ok = float(actual) <= float(target)
    elif op == "lt":
        ok = float(actual) < float(target)
    elif op == "eq":
        ok = actual == target
    else:
        raise ValueError("Unknown comparator: %s" % op)
    return {"metric": metric_name, "actual": actual, "op": op, "target": target, "passed": bool(ok)}


def evaluate_capstone_report(report, thresholds=None):
    """Evaluate all 11 end-to-end graduation gates; any missing metric fails strictly."""
    rules = CAPSTONE_THRESHOLDS if thresholds is None else thresholds
    details = []
    for key, (op, target) in rules.items():
        if key not in report:
            details.append({"metric": key, "actual": None, "op": op, "target": target, "passed": False})
        else:
            details.append(check_single_gate(key, report[key], op, target))
    passed_cnt = sum(1 for d in details if d["passed"])
    all_passed = passed_cnt == len(details)
    summary = "PASS (%d/%d)" % (passed_cnt, len(details)) if all_passed else "FAIL (%d/%d)" % (passed_cnt, len(details))
    return all_passed, details, summary


def write_capstone_scorecard(out_path, report, thresholds=None):
    all_passed, details, summary = evaluate_capstone_report(report, thresholds=thresholds)
    payload = {
        "todo": 24,
        "project": "LLM-Zero2Hero",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": summary,
        "passed": all_passed,
        "raw_metrics": dict(report),
        "gate_details": details,
    }
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return all_passed, payload


def collect_metrics_from_reports_or_run(reports_dir=None, seed=42, prefer_cuda=True):
    """Load existing stage JSON reports if present, otherwise execute each stage live."""
    rdir = Path(reports_dir) if reports_dir is not None else None

    def _load_or(fname, fn):
        if rdir is not None and (rdir / fname).exists():
            return json.loads((rdir / fname).read_text(encoding="utf-8"))
        return fn()

    r05 = _load_or("l1_05_tokenizer_report.json", run_tokenizer_suite)
    r09 = _load_or("l2_09_eval_first_report.json", lambda: run_eval_first_suite(seed=seed, prefer_cuda=prefer_cuda))
    r11 = _load_or("l2_11_pretrain_report.json", lambda: run_pretrain_suite(seed=seed, prefer_cuda=prefer_cuda))
    r16 = _load_or("l3_16_tool_constrained_report.json", lambda: run_tool_constrained_suite(seed=seed, prefer_cuda=prefer_cuda))
    r18 = _load_or("l4_18_grpo_rlvr_report.json", lambda: run_grpo_rlvr_suite(seed=seed, prefer_cuda=prefer_cuda))
    r20 = _load_or("l4_20_counterfactual_report.json", lambda: run_counterfactual_suite(seed=seed, prefer_cuda=prefer_cuda))
    r22 = _load_or("l5_22_quant_export_report.json", lambda: run_quant_export_suite(seed=seed, prefer_cuda=prefer_cuda))
    r23 = _load_or("l5_23_kv_runtime_report.json", lambda: run_kv_runtime_suite(seed=seed, prefer_cuda=prefer_cuda))

    return {
        "bpe_roundtrip_acc": 1.0 if r05["bpe_roundtrip_100pct"] else 0.0,
        "eval_leak_rate": float(r09["clean_leak_scan"]["leak_rate"]),
        "resume_max_loss_diff": float(r11["resume_consistency"]["max_loss_diff"]),
        "fsm_syntax_valid_rate": float(r16["fsm_syntax_valid_rate"]),
        "grpo_over_sft_gain": float(r18["pass_at_1_gain"]),
        "cf_over_sft_gain": float(r20["cf_compliance_gain"]),
        "irr_flip_rate": float(r20["paired_cf_symkl"]["irr_flip_rate"]),
        "tamper_1byte_rejected": bool(r22["tamper_1byte_rejected"]),
        "quant_max_logit_err": float(r22["scheme_comparison"]["mixed_int8_fp16head"]["max_logit_err"]),
        "kv_parity_max_diff": float(r23["kv_parity_32steps"]["max_logit_diff"]),
        "kv_speedup_ratio": float(r23["kv_speedup_bench"]["speedup_ratio"]),
    }


def main():
    parser = argparse.ArgumentParser(description="L5 #24 End-to-End Capstone 11-Gate Scorecard")
    parser.add_argument("--reports-dir", type=str, default="out")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l5_24_capstone_scorecard.json")
    args = parser.parse_args()

    metrics = collect_metrics_from_reports_or_run(
        reports_dir=args.reports_dir, seed=args.seed, prefer_cuda=not args.cpu
    )
    all_passed, payload = write_capstone_scorecard(args.out, metrics)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
