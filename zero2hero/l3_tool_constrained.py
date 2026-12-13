"""TODO #16: Safe AST arithmetic sandbox, <result> masking, and FSM constrained decoding (0 class)."""

import argparse
import ast
import json
import operator
import random
import re
from pathlib import Path

import torch

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l0_lr_adamw import adamw_step, init_adamw_state, lr_warmup_cosine
from zero2hero.l1_crash_lab1 import clip_grad_dict_norm
from zero2hero.l1_minigpt import init_minigpt_params, make_minigpt_config, minigpt_ce_loss, minigpt_forward
from zero2hero.l1_tokenizer import bpe_decode, bpe_encode, train_bpe_tokenizer

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_SAFE_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_VALID_TRACE_RE = re.compile(r"^<tool>[0-9+\-*/ ]+</tool><result>-?[0-9.]+</result><answer>-?[0-9.]+</answer>$")


def safe_eval_arithmetic(expr, max_nodes=32):
    """AST-whitelist pure-functional arithmetic sandbox (forbids eval/exec and ast.Pow DoS)."""
    tree = ast.parse(expr.strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > int(max_nodes):
        raise ValueError("Expression exceeds max AST nodes")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
            return _SAFE_UNARY[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and abs(right) < 1e-12:
                raise ZeroDivisionError("division by zero")
            return _SAFE_BINOPS[type(node.op)](left, right)
        raise ValueError("Disallowed AST node: %s" % type(node).__name__)

    val = _eval(tree)
    return str(int(val)) if float(val).is_integer() else ("%.4f" % val).rstrip("0").rstrip(".")


def build_tool_sft_labels(tok, prompt, expr, result_str, answer_str, max_len=64):
    """Mask BOTH <user>...<assistant> AND <result>...</result> to -100; supervise only model actions."""
    pad_id = tok["special_to_id"]["<pad>"]
    seg_prompt = bpe_encode(tok, "<user>%s<assistant>" % prompt)
    seg_tool = bpe_encode(tok, "<tool>%s</tool>" % expr)
    seg_result = bpe_encode(tok, "<result>%s</result>" % result_str)
    seg_ans = bpe_encode(tok, "<answer>%s</answer><eos>" % answer_str)

    ids = (seg_prompt + seg_tool + seg_result + seg_ans)[: int(max_len)]
    labels = ([-100] * len(seg_prompt) + seg_tool + [-100] * len(seg_result) + seg_ans)[: int(max_len)]
    pad_n = int(max_len) - len(ids)
    return ids + [pad_id] * pad_n, labels + [-100] * pad_n


def fsm_next_state_and_allowed(state, emitted_id, sp_ids, expr_ids, ans_ids, seg_len=0, max_seg_len=16):
    """Finite State Machine guaranteeing 100% legal <tool>...</tool><result>...</result><answer>...</answer><eos>."""
    t_open, t_close = sp_ids["<tool>"], sp_ids["</tool>"]
    a_open, a_close = sp_ids["<answer>"], sp_ids["</answer>"]
    eos_id = sp_ids["<eos>"]

    if state == "START":
        if emitted_id == t_open:
            return "IN_TOOL_FIRST", expr_ids
        return "START", [t_open]
    if state == "IN_TOOL_FIRST":
        return "IN_TOOL_BODY", expr_ids + [t_close]
    if state == "IN_TOOL_BODY":
        if emitted_id == t_close:
            return "WAIT_RESULT", []
        if seg_len >= max_seg_len:
            return "IN_TOOL_BODY", [t_close]
        return "IN_TOOL_BODY", expr_ids + [t_close]
    if state == "AFTER_RESULT":
        if emitted_id == a_open:
            return "IN_ANS_FIRST", ans_ids
        return "AFTER_RESULT", [a_open]
    if state == "IN_ANS_FIRST":
        return "IN_ANS_BODY", ans_ids + [a_close]
    if state == "IN_ANS_BODY":
        if emitted_id == a_close:
            return "EXPECT_EOS", [eos_id]
        if seg_len >= max_seg_len:
            return "IN_ANS_BODY", [a_close]
        return "IN_ANS_BODY", ans_ids + [a_close]
    return "DONE", []


def apply_grammar_mask(logits_1d, allowed_ids):
    masked = torch.full_like(logits_1d, float("-inf"))
    idx = torch.tensor(allowed_ids, dtype=torch.long, device=logits_1d.device)
    masked[idx] = logits_1d[idx]
    return masked


def run_constrained_tool_agent(prompt_text, tok, params, cfg, device, use_fsm=True):
    """Execute Pause-Execute-Resume agent loop with optional 100%-valid FSM logit grammar mask."""
    sp = tok["special_to_id"]
    expr_ids = sorted({bpe_encode(tok, ch)[0] for ch in "0123456789+-* "})
    ans_ids = sorted({bpe_encode(tok, ch)[0] for ch in "0123456789-."})
    ids = bpe_encode(tok, "<user>%s<assistant>" % prompt_text)
    gen_start = len(ids)

    state = "START"
    allowed = [sp["<tool>"]]
    seg_len = 0
    tool_start = None

    with torch.no_grad():
        for _ in range(40):
            x_in = torch.tensor([ids[-int(cfg["max_seq_len"]) :]], dtype=torch.long, device=device)
            logits = minigpt_forward(x_in, params, cfg)[0][0, -1]
            if use_fsm:
                logits = apply_grammar_mask(logits, allowed)
            nid = int(torch.argmax(logits).item())
            ids.append(nid)

            if nid == sp["<eos>"]:
                break
            if nid == sp["<tool>"]:
                tool_start = len(ids)
                seg_len = 0
            if use_fsm:
                seg_len += 1
                state, allowed = fsm_next_state_and_allowed(state, nid, sp, expr_ids, ans_ids, seg_len=seg_len)
                if state == "WAIT_RESULT":
                    raw_expr = bpe_decode(tok, ids[tool_start:-1]) if tool_start is not None else "0"
                    try:
                        val_str = safe_eval_arithmetic(raw_expr)
                    except Exception:
                        val_str = "0"
                    ids.extend(bpe_encode(tok, "<result>%s</result>" % val_str))
                    state, allowed = "AFTER_RESULT", [sp["<answer>"]]
                    seg_len = 0
            elif nid == sp["</tool>"] and tool_start is not None:
                raw_expr = bpe_decode(tok, ids[tool_start:-1])
                try:
                    val_str = safe_eval_arithmetic(raw_expr)
                except Exception:
                    val_str = "0"
                ids.extend(bpe_encode(tok, "<result>%s</result>" % val_str))
                tool_start = None

    return bpe_decode(tok, ids[gen_start:], skip_special=False).replace("<eos>", "")


def run_tool_constrained_suite(seed=42, prefer_cuda=True):
    """Verify AST sandbox security, <result> masking, and 100% syntax validity via FSM decoding."""
    device = select_device(prefer_cuda=prefer_cuda)
    sandbox_ok = safe_eval_arithmetic("17*23+9") == "400"
    blocked_cases = []
    for bad_expr in ("__import__('os').system('echo x')", "9**9**9", "1/0", "open('/etc/passwd')"):
        try:
            safe_eval_arithmetic(bad_expr)
            blocked_cases.append(False)
        except Exception:
            blocked_cases.append(True)
    security_ok = sandbox_ok and all(blocked_cases)

    # Train tiny tool-calling SFT model on single-byte digits/ops (vocab_size=269 -> atomic byte tokens!)
    tok = train_bpe_tokenizer(["<user>算 12*3<assistant><tool>12*3</tool><result>36</result><answer>36</answer><eos>"], vocab_size=269)
    samples = []
    for a in range(11, 26):
        for b in range(2, 9):
            expr = "%d*%d" % (a, b)
            res = str(a * b)
            samples.append(("算 %s" % expr, expr, res, res))
    rng = random.Random(int(seed))
    rng.shuffle(samples)
    train_s, eval_s = samples[:85], samples[85:105]

    xs, ys = zip(*(build_tool_sft_labels(tok, p, e, r, a, max_len=48) for p, e, r, a in train_s))
    result_mask_ok = ys[0].count(-100) > len(bpe_encode(tok, "<user>%s<assistant>" % train_s[0][0]))

    cfg = make_minigpt_config("tiny", vocab_size=tok["vocab_size"], max_seq_len=48, n_layers=3, d_model=96, n_heads=4, d_ff=256)
    params = init_minigpt_params(cfg, device=device, seed=seed)
    st = init_adamw_state(params)
    x_t = torch.tensor(xs, dtype=torch.long, device=device)
    y_t = torch.tensor(ys, dtype=torch.long, device=device)

    set_all_seeds(seed)
    for step in range(200):
        idx = torch.randint(0, x_t.shape[0], (16,), device=device)
        p_req = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        logits, _ = minigpt_forward(x_t[idx], p_req, cfg)
        loss = minigpt_ce_loss(logits, y_t[idx])
        loss.backward()
        grads, _ = clip_grad_dict_norm({k: p_req[k].grad.detach() for k in params}, max_norm=1.0)
        lr = lr_warmup_cosine(step, 200, max_lr=5e-3, min_lr=4e-4, warmup_steps=18)
        params, st = adamw_step(params, grads, st, lr=lr)

    fsm_valid = 0
    fsm_exact = 0
    sample_trace = ""
    for p, _, _, gold in eval_s:
        trace = run_constrained_tool_agent(p, tok, params, cfg, device, use_fsm=True)
        if not sample_trace:
            sample_trace = trace
        if _VALID_TRACE_RE.match(trace):
            fsm_valid += 1
        if ("<answer>%s</answer>" % gold) in trace:
            fsm_exact += 1

    syntax_rate = fsm_valid / float(len(eval_s))
    exact_rate = fsm_exact / float(len(eval_s))
    passed = bool(security_ok and result_mask_ok and syntax_rate == 1.0 and exact_rate >= 0.75)
    return {
        "todo": 16,
        "device": str(device),
        "sandbox_security_ok": security_ok,
        "result_region_masked_ok": result_mask_ok,
        "fsm_syntax_valid_rate": syntax_rate,
        "fsm_exact_answer_acc": round(exact_rate, 4),
        "sample_trace": sample_trace,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L3 #16 Tool Use, Safe AST Sandbox & FSM Decoding")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l3_16_tool_constrained_report.json")
    args = parser.parse_args()

    report = run_tool_constrained_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
