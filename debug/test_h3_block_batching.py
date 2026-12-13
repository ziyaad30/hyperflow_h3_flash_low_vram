from __future__ import annotations

import argparse
import gc
import json
import time

import torch
import torch.nn.functional as F
from gguf import GGUFReader

from engine.transformer_block import BlockInputs, BlockWeights, MiniMaxH3HyperFlowBlock
from runtime.h3_block_loader import H3BlockDispatch, LinearSpec, _decode
from runtime.h3_transformer_runtime import _apply_3axis_rope, _aux_tensor, build_3axis_rope
from management import settings


_SUMMARY = {"status": "RUNNING", "device": None, "tests": [],
            "peak_dedicated_used_mib": 0.0, "peak_torch_allocated_mib": 0.0,
            "minimum_free_mib": None}


def emit(event: str, **values) -> None:
    memory = values.get("memory") or values.get("final_memory")
    if memory:
        _SUMMARY["peak_dedicated_used_mib"] = max(
            _SUMMARY["peak_dedicated_used_mib"], memory.get("dedicated_used_mib", 0.0))
        _SUMMARY["peak_torch_allocated_mib"] = max(
            _SUMMARY["peak_torch_allocated_mib"], memory.get("torch_allocated_mib", 0.0))
        free = memory.get("free_mib")
        if free is not None:
            current = _SUMMARY["minimum_free_mib"]
            _SUMMARY["minimum_free_mib"] = free if current is None else min(current, free)
    if event == "start":
        _SUMMARY["device"] = values.get("device")
    elif event == "batch_result":
        _SUMMARY["tests"].append({
            "batch_size": values["batch_size"],
            "blocks": values["completed"],
            "expected": values["expected"],
            "status": values["status"],
            "error": values["error"],
        })


def cuda_memory() -> dict:
    free, total = torch.cuda.mem_get_info()
    return {
        "dedicated_used_mib": round((total - free) / 1048576, 1),
        "torch_allocated_mib": round(torch.cuda.memory_allocated() / 1048576, 1),
        "free_mib": round(free / 1048576, 1),
        "total_mib": round(total / 1048576, 1),
    }


def show_progress(stage: str, completed: int, started: float) -> None:
    memory = cuda_memory()
    elapsed = time.perf_counter() - started
    print(
        f"\r{stage:<5} [{completed:02d}/47] {completed / 47:5.1%} "
        f"| {elapsed:7.1f}s | Dedicated VRAM "
        f"{memory['dedicated_used_mib']:.0f}/{memory['total_mib']:.0f} MiB",
        end="",
        flush=True,
    )

def load_spec(spec: LinearSpec, device: torch.device) -> dict:
    if spec.kind == "dense":
        return {
            "kind": "dense",
            "weight": _decode(spec.dense, spec.output_features, spec.input_features,
                              device, torch.float32),
        }
    if spec.kind == "factorized":
        return {
            "kind": "factorized",
            "down": _decode(spec.down, spec.rank, spec.input_features,
                            device, torch.float32),
            "up": _decode(spec.up, spec.output_features, spec.rank,
                          device, torch.float32),
        }
    raise ValueError(f"unsupported projection kind: {spec.kind}")


def load_block(tensors: dict, index: int, device: torch.device) -> tuple:
    dispatch = H3BlockDispatch(tensors, index)
    aux = dispatch.shared
    weights = BlockWeights(
        adaln_weight=_aux_tensor(aux["adaln_weight"], (18 * 5376, 16), device),
        adaln_bias=_aux_tensor(aux["adaln_bias"], (18 * 5376,), device),
        norm1_weight=_aux_tensor(aux["norm1"], (5376,), device),
        norm2_weight=_aux_tensor(aux["norm2"], (5376,), device),
        q_norm_weight=_aux_tensor(aux["q_norm"], (128,), device),
        k_norm_weight=_aux_tensor(aux["k_norm"], (128,), device),
    )

    if dispatch.qkv_kind == "fused":
        qkv = {"kind": "dense", "weight": _decode(
            dispatch.qkv, 3 * 7168, 5376, device, torch.float32)}
    else:
        qkv = {"kind": "factorized",
               "parts": [load_spec(s, device) for s in dispatch.qkv_factors]}

    projections = {
        "attn.out_proj": load_spec(dispatch.out, device),
        "mlp.fc1": load_spec(dispatch.fc1, device),
        "mlp.fc2": load_spec(dispatch.fc2, device),
    }

    def run_linear(x: torch.Tensor, spec: dict) -> torch.Tensor:
        if spec["kind"] == "dense":
            return F.linear(x, spec["weight"])
        hidden = F.linear(x, spec["down"])
        return F.linear(hidden, spec["up"])

    def project(name: str, x: torch.Tensor) -> torch.Tensor:
        if name == "qkv":
            if qkv["kind"] == "dense":
                return F.linear(x, qkv["weight"])
            return torch.cat([run_linear(x, part) for part in qkv["parts"]], dim=-1)
        return run_linear(x, projections[name])

    def attention(q, k, v):
        qh = q.permute(1, 0, 2).unsqueeze(0)
        kh = k.permute(1, 0, 2).unsqueeze(0)
        vh = v.permute(1, 0, 2).unsqueeze(0)
        out = F.scaled_dot_product_attention(
            qh, kh, vh, dropout_p=0.0, is_causal=False
        )
        return out.squeeze(0).permute(1, 0, 2)

    def rope(q, k, cos, sin):
        return _apply_3axis_rope(q, cos, sin), _apply_3axis_rope(k, cos, sin)

    block = MiniMaxH3HyperFlowBlock(
        weights, project, attention, rope, heads=56, head_dim=128
    )
    # Keep all projection and auxiliary tensors alive through the block call.
    resident = (weights, qkv, projections)
    return block, resident, dispatch.describe()


@torch.no_grad()
def run(args) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda")
    if not settings.TRANSFORMER_GGUF.is_file():
        raise FileNotFoundError(f"Transformer GGUF not found: {settings.TRANSFORMER_GGUF}")
    if args.tokens <= 0:
        raise ValueError("--tokens must be positive")

    torch.cuda.init()
    emit("start", device=torch.cuda.get_device_name(0),
         capability=torch.cuda.get_device_capability(0),
         tokens=args.tokens, blocks=47,
         memory=cuda_memory())

    reader = GGUFReader(str(settings.TRANSFORMER_GGUF), mode="r")
    tensors = {str(t.name): t for t in reader.tensors}
    if not any(name.startswith("blocks.46.") for name in tensors):
        raise RuntimeError("Expected 47 stored transformer blocks (0..46)")

    positions = torch.zeros((args.tokens, 3), device=device, dtype=torch.long)
    cos, sin = build_3axis_rope(positions)
    hidden_seed = torch.randn((args.tokens, 5376), device=device, dtype=torch.float32)
    temb = torch.randn((1, 16), device=device, dtype=torch.float32)
    indices = torch.zeros((args.tokens,), device=device, dtype=torch.long)
    indices[args.tokens // 2:] = 1
    block_inputs = BlockInputs(hidden_seed, temb, indices, cos, sin)

    block_count = 47
    batch_size = block_count
    hidden = hidden_seed.clone()
    completed = 0
    failed = None
    loaded = []
    block = resident = None
    batch_started = time.perf_counter()
    print("Starting full 47-block CUDA residency test", flush=True)
    try:
        # Load the ENTIRE 47-block transformer onto CUDA before executing any block.
        for index in range(block_count):
            block, resident, _layout = load_block(tensors, index, device)
            loaded.append((index, block, resident))
            torch.cuda.synchronize()
            show_progress("LOAD", index + 1, batch_started)

        load_seconds = time.perf_counter() - batch_started
        for index, block, resident in loaded:
            current = BlockInputs(hidden, temb, indices, cos, sin)
            output = block(current)
            torch.cuda.synchronize()
            if output.shape != hidden.shape or not torch.isfinite(output).all():
                raise RuntimeError(f"block {index} produced invalid synthetic output")
            hidden = output
            completed += 1
            show_progress("EXEC", completed, batch_started + load_seconds)
            del current, output

        status = "PASS" if completed == block_count else "INCOMPLETE"
    except torch.cuda.OutOfMemoryError:
        failed = "CUDA OOM while loading/executing all 47 blocks together"
        status = "OOM"
    except Exception as exc:
        failed = f"{type(exc).__name__}: {str(exc).splitlines()[0][:140]}"
        status = "ERROR"
    finally:
        torch.cuda.synchronize()
        final_memory = cuda_memory()
        del loaded, block, resident
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    print()
    emit("batch_result", batch_size=batch_size, completed=completed,
         expected=block_count, status=status, error=failed,
         final_memory=final_memory, memory=final_memory)
    del block_inputs, hidden_seed, temb, indices, cos, sin, tensors, reader
    gc.collect()
    torch.cuda.empty_cache()
    statuses = [item["status"] for item in _SUMMARY["tests"]]
    _SUMMARY["status"] = "PASS" if statuses and all(x == "PASS" for x in statuses) else (
        "OOM" if "OOM" in statuses else "INCOMPLETE")
    _SUMMARY["memory"] = {
        "peak_dedicated_used_mib": round(_SUMMARY["peak_dedicated_used_mib"], 1),
        "peak_torch_allocated_mib": round(_SUMMARY["peak_torch_allocated_mib"], 1),
        "minimum_free_mib": round(_SUMMARY["minimum_free_mib"], 1)
            if _SUMMARY["minimum_free_mib"] is not None else None,
    }
    print(json.dumps(_SUMMARY, separators=(",", ":")), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Full 47-block residency test; no prompt, sampler, VAE or generation."
    )
    parser.add_argument("--tokens", type=int, default=2)
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    try:
        run(parse_args())
    except Exception as exc:
        print(json.dumps({
            "status": "ERROR",
            "error": type(exc).__name__,
            "message": str(exc).splitlines()[0][:180],
        }, separators=(",", ":")), flush=True)
        raise SystemExit(1)
