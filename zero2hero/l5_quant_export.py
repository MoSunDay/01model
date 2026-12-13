"""TODO #22: Safe safetensors export, SHA-256 tamper rejection, and Mixed-Precision Head Quantization (0 class)."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from zero2hero.l0_env_check import select_device, set_all_seeds
from zero2hero.l1_minigpt import init_minigpt_params, make_minigpt_config, minigpt_forward


def quantize_int8_per_channel(w_fp32):
    """Symmetric per-channel (dim=0) INT8 quantization mapped cleanly into [-127, +127]."""
    w2 = w_fp32.detach().to(torch.float32).reshape(w_fp32.shape[0], -1)
    scale = w2.abs().amax(dim=1).clamp_min(1e-8) / 127.0
    q = torch.clamp(torch.round(w2 / scale[:, None]), -127.0, 127.0).to(torch.int8)
    return q.reshape(w_fp32.shape).contiguous(), scale.to(torch.float32).contiguous()


def dequantize_int8_per_channel(q_int8, scale_fp32):
    """Reconstruct FP32 tensor from per-channel INT8 weights and FP32 scales."""
    view_shape = [q_int8.shape[0]] + [1] * (q_int8.ndim - 1)
    return q_int8.to(torch.float32) * scale_fp32.to(torch.float32).view(*view_shape)


def pack_quantized_state(params, scheme="mixed_int8_fp16head", sensitive_keys=("lm_head", "tok_emb")):
    """Pack weights per scheme; 1D norms stay FP32; clone tensors to avoid shared-memory errors."""
    packed, plan = {}, {}
    for name, raw in params.items():
        w = raw.detach().to("cpu", dtype=torch.float32).clone().contiguous()
        is_1d = w.ndim < 2
        is_sensitive = any(k in name for k in sensitive_keys)
        if scheme == "fp32" or is_1d:
            packed[name] = w
            plan[name] = "fp32"
        elif scheme == "fp16" or (scheme == "mixed_int8_fp16head" and is_sensitive):
            packed[name] = w.to(torch.float16).contiguous()
            plan[name] = "fp16"
        elif scheme in ("int8_per_channel", "mixed_int8_fp16head"):
            q, s = quantize_int8_per_channel(w)
            packed[name + ".q"] = q
            packed[name + ".scale"] = s
            plan[name] = "int8_per_channel"
        else:
            raise ValueError("Unsupported quant scheme: %s" % scheme)
    return packed, plan


def unpack_to_fp32_state(packed, plan):
    """Restore FP32 parameter dict according to manifest tensor_plan."""
    restored = {}
    for name, mode in plan.items():
        if mode == "int8_per_channel":
            restored[name] = dequantize_int8_per_channel(packed[name + ".q"], packed[name + ".scale"])
        else:
            restored[name] = packed[name].to(torch.float32)
    return restored


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_safe_bundle(out_dir, params, arch_meta, ref_input_ids, ref_logits, scheme="mixed_int8_fp16head"):
    """Export model.safetensors + manifest.json (SHA-256 + golden reference logit vector)."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    weights_path = root / "model.safetensors"
    packed, plan = pack_quantized_state(params, scheme=scheme)
    save_file(packed, str(weights_path))

    manifest = {
        "format": "llm-zero2hero-safetensors-v1",
        "scheme": scheme,
        "arch": dict(arch_meta),
        "artifact_file": "model.safetensors",
        "artifact_sha256": file_sha256(weights_path),
        "artifact_bytes": weights_path.stat().st_size,
        "tensor_plan": plan,
        "reference_check": {
            "input_ids": [int(i) for i in ref_input_ids],
            "expected_logits_head8": [float(v) for v in ref_logits.reshape(-1)[:8].tolist()],
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def load_and_verify_safe_bundle(bundle_dir, device="cpu"):
    """Verify SHA-256 before loading; reject any 1-byte tamper immediately."""
    root = Path(bundle_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    weights_path = root / manifest["artifact_file"]
    if file_sha256(weights_path) != manifest["artifact_sha256"]:
        raise ValueError("SHA-256 mismatch! Artifact tampered or corrupted.")
    packed = load_file(str(weights_path))
    fp32_params = {k: v.to(device) for k, v in unpack_to_fp32_state(packed, manifest["tensor_plan"]).items()}
    return fp32_params, manifest


def verify_1byte_tamper_rejection(bundle_dir):
    """Flip 1 bit in a copied model.safetensors and assert load_and_verify_safe_bundle rejects it."""
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "tampered"
        shutil.copytree(bundle_dir, dst)
        wpath = dst / "model.safetensors"
        data = bytearray(wpath.read_bytes())
        data[-1] ^= 0x01
        wpath.write_bytes(bytes(data))
        try:
            load_and_verify_safe_bundle(dst)
            return False
        except ValueError:
            return True


def run_quant_export_suite(seed=42, prefer_cuda=True, out_dir="out/l5_22_release_bundle"):
    """Benchmark FP32 / FP16 / INT8-PerChannel / Mixed-Head export sizes, errors, and tamper rejection."""
    device = select_device(prefer_cuda=prefer_cuda)
    cfg = make_minigpt_config("mini", vocab_size=512, max_seq_len=64, n_layers=4, d_model=256, n_heads=8, d_ff=704)
    params = init_minigpt_params(cfg, device=device, seed=seed)
    # Realistic outlier entry in lm_head (e.g., high-frequency special token weight)
    params["lm_head"] = params["lm_head"].clone()
    params["lm_head"][0, 1] = 1.2
    params["lm_head"][1, 2] = -1.2

    set_all_seeds(seed)
    probe_x = torch.randint(0, 512, (2, 24), device=device)
    with torch.no_grad():
        ref_logits = minigpt_forward(probe_x, params, cfg)[0]
        ref_top1 = ref_logits.argmax(dim=-1)

    results = {}
    fp32_bytes = 1
    for scheme in ("fp32", "fp16", "int8_per_channel", "mixed_int8_fp16head"):
        sub_dir = Path(out_dir) / scheme
        manifest = export_safe_bundle(sub_dir, params, cfg, probe_x[0].tolist(), ref_logits[0, -1], scheme=scheme)
        loaded_p, _ = load_and_verify_safe_bundle(sub_dir, device=device)
        with torch.no_grad():
            q_logits = minigpt_forward(probe_x, loaded_p, cfg)[0]
        max_err = float((ref_logits - q_logits).abs().max().item())
        top1_acc = float((q_logits.argmax(dim=-1) == ref_top1).float().mean().item())
        nbytes = int(manifest["artifact_bytes"])
        if scheme == "fp32":
            fp32_bytes = nbytes
        results[scheme] = {
            "artifact_bytes": nbytes,
            "compression_ratio": round(fp32_bytes / float(nbytes), 3),
            "max_logit_err": round(max_err, 6),
            "top1_match_rate": round(top1_acc, 4),
        }

    tamper_rejected = verify_1byte_tamper_rejection(Path(out_dir) / "mixed_int8_fp16head")
    mix = results["mixed_int8_fp16head"]
    raw_int8 = results["int8_per_channel"]
    passed = bool(
        tamper_rejected
        and mix["compression_ratio"] >= 2.5
        and mix["max_logit_err"] < raw_int8["max_logit_err"] * 0.75
        and mix["max_logit_err"] < 0.05
        and mix["top1_match_rate"] >= 0.95
    )
    return {
        "todo": 22,
        "device": str(device),
        "tamper_1byte_rejected": tamper_rejected,
        "scheme_comparison": results,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description="L5 #22 Safe safetensors Export & Mixed-Precision Quantization")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=str, default="out/l5_22_quant_export_report.json")
    args = parser.parse_args()

    report = run_quant_export_suite(seed=args.seed, prefer_cuda=not args.cpu)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
