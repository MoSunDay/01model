#!/usr/bin/env bash
set -euo pipefail

# LLM-Zero2Hero: One-click offline reproducible L0 -> L5 capstone verification script
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONHASHSEED=42
export PYTHONPATH="${PYTHONPATH:-.}"

mkdir -p out

echo "=== [1/6] Stage L0: Environment, Heartbeat, Mini-Autograd, LR/AdamW ==="
"$PYTHON_BIN" -m zero2hero.l0_env_check --seed 42 --out out/l0_01_env_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l0_heartbeat --seed 42 --out out/l0_02_heartbeat_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l0_mini_autograd --seed 42 --out out/l0_03_autograd_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l0_lr_adamw --seed 42 --out out/l0_04_dynamics_report.json > /dev/null

echo "=== [2/6] Stage L1: BPE Tokenizer, Causal Attn+RoPE, Mini-GPT, Crash Lab 1 ==="
"$PYTHON_BIN" -m zero2hero.l1_tokenizer --out out/l1_05_tokenizer_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l1_attention_rope --seed 42 --out out/l1_06_attention_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l1_minigpt --seed 42 --out out/l1_07_minigpt_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l1_crash_lab1 --seed 42 --out out/l1_08_crash_lab1_report.json > /dev/null

echo "=== [3/6] Stage L2: Eval-First, Data Packing, Pretraining, Scaling Ablations ==="
"$PYTHON_BIN" -m zero2hero.l2_eval_first --seed 42 --out out/l2_09_eval_first_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l2_data_packing --seed 42 --out out/l2_10_data_packing_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l2_pretrain --seed 42 --out out/l2_11_pretrain_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l2_scaling_ablation --seed 42 --out out/l2_12_scaling_report.json > /dev/null

echo "=== [4/6] Stage L3: SFT Masking, Hallucination Lab, LoRA, Tool FSM ==="
"$PYTHON_BIN" -m zero2hero.l3_sft_masking --seed 42 --out out/l3_13_sft_masking_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l3_sft_hallucination --seed 42 --out out/l3_14_hallucination_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l3_lora --seed 42 --out out/l3_15_lora_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l3_tool_constrained --seed 42 --out out/l3_16_tool_constrained_report.json > /dev/null

echo "=== [5/6] Stage L4: DPO, GRPO/RLVR, Reward Hacking Lab 2, Counterfactual ==="
"$PYTHON_BIN" -m zero2hero.l4_dpo --seed 42 --out out/l4_17_dpo_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l4_grpo_rlvr --seed 42 --out out/l4_18_grpo_rlvr_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l4_reward_hacking_lab --seed 42 --out out/l4_19_reward_hacking_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l4_counterfactual --seed 42 --out out/l4_20_counterfactual_report.json > /dev/null

echo "=== [6/6] Stage L5: Memory+Ckpt, Safe Quant Export, KV-Cache, Capstone Gate ==="
"$PYTHON_BIN" -m zero2hero.l5_memory_and_ckpt --seed 42 --out out/l5_21_memory_ckpt_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l5_quant_export --seed 42 --out out/l5_22_quant_export_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l5_kv_runtime --seed 42 --out out/l5_23_kv_runtime_report.json > /dev/null
"$PYTHON_BIN" -m zero2hero.l5_capstone_gate --reports-dir out --out out/l5_24_capstone_scorecard.json

echo "=== ALL 24/24 STAGES & 11 CAPSTONE GATES PASSED! ==="
