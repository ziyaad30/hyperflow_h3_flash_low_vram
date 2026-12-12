"""Compact environment check for the standalone MiniMax-H3 FL2VA project.

Run from the repository root:
    python debug/00_environment_check.py

No model files are required. This script does not install packages or write files.
"""
from __future__ import annotations

import importlib.util
import json
import platform
import shutil
import subprocess
import sys


def package_version(module_name: str) -> str | None:
    try:
        module = __import__(module_name)
        return str(getattr(module, "__version__", "installed"))
    except Exception:
        return None


def main() -> None:
    report: dict[str, object] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: package_version(name)
            for name in ("torch", "triton", "safetensors", "gguf", "psutil")
        },
    }

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        cuda_info: dict[str, object] = {
            "available": cuda_available,
            "torch_cuda": torch.version.cuda,
        }
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            cuda_info.update({
                "gpu": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "vram_gb": round(props.total_memory / (1024 ** 3), 2),
            })
        report["cuda"] = cuda_info
    except Exception as exc:
        report["cuda_error"] = f"{type(exc).__name__}: {exc}"

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            result = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=8, check=False,
            )
            report["nvidia_smi"] = (
                result.stdout.strip() if result.returncode == 0
                else f"unavailable (exit {result.returncode})"
            )
        except Exception as exc:
            report["nvidia_smi"] = f"{type(exc).__name__}: {exc}"
    else:
        report["nvidia_smi"] = "not_found"

    print(json.dumps(report, separators=(",", ":"), ensure_ascii=True))


if __name__ == "__main__":
    main()
