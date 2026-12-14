#!/usr/bin/env python3
"""One-click environment & hardware health check for OmniGround-R1.

Works on both:
1. Local CPU/Windows dev machine (verifies Python, core packages, disk space).
2. Cloud A100 80GB Linux server (verifies sm_80, BF16, VRAM, FlashAttn-2, DeepSpeed, vLLM, SSD).
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
from pathlib import Path


def check_package(name: str, import_name: str | None = None) -> tuple[bool, str]:
    target = import_name or name
    spec = importlib.util.find_spec(target)
    if spec is None:
        return False, "NOT INSTALLED"
    try:
        mod = __import__(target)
        ver = getattr(mod, "__version__", "installed")
        return True, str(ver)
    except Exception as exc:
        return False, f"IMPORT ERROR: {exc}"


def check_disk(path: Path) -> tuple[float, float, float]:
    usage = shutil.disk_usage(path)
    gb = 1024**3
    return usage.total / gb, usage.used / gb, usage.free / gb


def main() -> int:
    print("=" * 72)
    print("OmniGround-R1 Environment & Hardware Diagnostic")
    print("=" * 72)
    print(f"OS / Platform   : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python Version  : {sys.version.split()[0]}")
    print(f"Working Dir     : {Path.cwd()}")

    total_gb, used_gb, free_gb = check_disk(Path.cwd())
    disk_flag = "OK" if free_gb >= 60 else ("WARN (tight for cloud)" if free_gb >= 20 else "LOW")
    print(f"Disk Space      : {free_gb:.1f} GB free / {total_gb:.1f} GB total [{disk_flag}]")

    hf_home = os.environ.get("HF_HOME", "(not set - defaults to ~/.cache/huggingface)")
    print(f"HF_HOME         : {hf_home}")

    print("\n--- Core Packages ---")
    core_pkgs = [
        ("yaml", "yaml"),
        ("PIL (Pillow)", "PIL"),
        ("numpy", "numpy"),
        ("pytest", "pytest"),
        ("datasets", "datasets"),
        ("pyarrow", "pyarrow"),
        ("cv2 (OpenCV)", "cv2"),
        ("imagehash", "imagehash"),
    ]
    for label, mod_name in core_pkgs:
        ok, info = check_package(label, mod_name)
        status = "[OK]  " if ok else "[MISS]"
        print(f"  {status} {label:<18}: {info}")

    print("\n--- GPU & ML Stack (Cloud A100 Verification) ---")
    torch_ok, torch_ver = check_package("torch", "torch")
    if not torch_ok:
        print(f"  [INFO] torch: {torch_ver} (fine for local CPU code/test dev)")
        print("=" * 72)
        return 0

    import torch

    print(f"  [OK]   torch             : {torch_ver}")
    cuda_avail = torch.cuda.is_available()
    print(f"  [{'OK' if cuda_avail else 'INFO'}]   CUDA Available    : {cuda_avail}")
    if cuda_avail:
        print(f"  [OK]   CUDA Version      : {torch.version.cuda}")
        print(f"  [OK]   BF16 Supported    : {torch.cuda.is_bf16_supported()}")
        device_count = torch.cuda.device_count()
        print(f"  [OK]   GPU Count         : {device_count}")
        for idx in range(device_count):
            props = torch.cuda.get_device_properties(idx)
            vram_gb = props.total_memory / (1024**3)
            sm = f"sm_{props.major}{props.minor}"
            arch_note = " (A100 golden target)" if sm == "sm_80" else ""
            print(f"         GPU {idx}: {props.name} | {vram_gb:.1f} GB VRAM | {sm}{arch_note}")

    ml_pkgs = [
        ("transformers", "transformers"),
        ("accelerate", "accelerate"),
        ("deepspeed", "deepspeed"),
        ("flash_attn", "flash_attn"),
        ("vllm", "vllm"),
        ("qwen_vl_utils", "qwen_vl_utils"),
        ("wandb", "wandb"),
    ]
    for label, mod_name in ml_pkgs:
        ok, info = check_package(label, mod_name)
        status = "[OK]  " if ok else "[MISS]"
        print(f"  {status} {label:<18}: {info}")

    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
