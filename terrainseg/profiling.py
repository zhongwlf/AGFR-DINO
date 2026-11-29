"""Reproducible parameter, FLOP, latency, and CUDA-memory measurements."""

from __future__ import annotations

import time
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
from torch import nn


def parameter_counts(model: nn.Module) -> dict[str, int]:
    return {
        "parameters_total": sum(parameter.numel() for parameter in model.parameters()),
        "parameters_trainable": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }


def model_flops(
    model: nn.Module,
    *,
    input_shape: tuple[int, int, int, int] = (1, 3, 512, 512),
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Count one forward pass with THOP; return a reason if THOP cannot trace it."""

    try:
        from thop import profile
    except ImportError:
        return {
            "macs": None,
            "gmacs": None,
            "flops_2_per_mac": None,
            "gflops_2_per_mac": None,
            "flops_error": "thop is not installed",
        }

    device = device or next(model.parameters()).device
    # THOP's model.apply() can visit a shared module more than once. Its
    # cleanup then leaves hooks attached to e.g. Hiera's shared MaxPool2d,
    # causing the next forward to fail after total_ops has been removed.
    # It also skips cleanup entirely when its profiling forward raises.
    modules = list(model.modules())
    missing = object()
    snapshots = [
        (
            module,
            set(module._forward_hooks),
            {name: module._buffers.get(name, missing) for name in ("total_ops", "total_params")},
            set(module._non_persistent_buffers_set),
            module.training,
        )
        for module in modules
    ]
    model.eval()
    sample = torch.zeros(input_shape, device=device)
    try:
        with torch.inference_mode():
            multiply_adds, _ = profile(model, inputs=(sample,), verbose=False)
        return {
            "macs": int(multiply_adds),
            "gmacs": float(multiply_adds / 1e9),
            "flops_2_per_mac": int(2 * multiply_adds),
            "gflops_2_per_mac": float(2 * multiply_adds / 1e9),
            "flops_convention": (
                "THOP reports MACs; FLOPs fields use 2 operations per multiply-accumulate"
            ),
            "flops_scope": (
                "THOP-supported modules only; functional operations such as "
                "scaled-dot-product attention are not counted"
            ),
        }
    except Exception as exc:  # profiler support varies by architecture
        return {
            "macs": None,
            "gmacs": None,
            "flops_2_per_mac": None,
            "gflops_2_per_mac": None,
            "flops_error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        for module, hook_ids, buffers, non_persistent, training in snapshots:
            for hook_id in list(module._forward_hooks):
                if hook_id not in hook_ids:
                    del module._forward_hooks[hook_id]
            for name, value in buffers.items():
                if value is missing:
                    module._buffers.pop(name, None)
                else:
                    module._buffers[name] = value
                if name in non_persistent:
                    module._non_persistent_buffers_set.add(name)
                else:
                    module._non_persistent_buffers_set.discard(name)
            module.training = training


def inference_latency(
    model: nn.Module,
    *,
    input_shape: tuple[int, int, int, int] = (1, 3, 512, 512),
    device: torch.device | None = None,
    warmup: int = 50,
    runs: int = 300,
    amp: bool = True,
) -> dict[str, Any]:
    """Measure model-only batch-1 latency; CUDA timings use synchronized events."""

    if warmup < 0 or runs <= 0:
        raise ValueError("warmup must be >= 0 and runs must be > 0")
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    sample = torch.randn(input_shape, device=device)
    use_amp = bool(amp and device.type == "cuda")
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if use_amp
        else nullcontext()
    )
    timings: list[float] = []
    try:
        with torch.inference_mode():
            with autocast:
                for _ in range(warmup):
                    model(sample)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                for _ in range(runs):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                        model(sample)
                    end.record()
                    torch.cuda.synchronize(device)
                    timings.append(float(start.elapsed_time(end)))
            else:
                for _ in range(runs):
                    start_time = time.perf_counter()
                    model(sample)
                    timings.append((time.perf_counter() - start_time) * 1000.0)
        values = np.asarray(timings, dtype=np.float64)
        return {
            "latency_ms_mean": float(values.mean()),
            "latency_ms_std": float(values.std()),
            "latency_ms_median": float(np.median(values)),
            "throughput_images_per_second": float(1000.0 / values.mean()),
            "latency_batch_size": input_shape[0],
            "latency_precision": "fp16" if use_amp else "fp32",
            "latency_warmup": warmup,
            "latency_runs": runs,
            "latency_device": str(device),
        }
    finally:
        model.train(was_training)


def peak_cuda_memory_mb(device: torch.device | None = None) -> float | None:
    if not torch.cuda.is_available():
        return None
    device = device or torch.device("cuda")
    return float(torch.cuda.max_memory_allocated(device) / (1024**2))
