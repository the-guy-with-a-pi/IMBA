"""Resource-aware execution tier selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .profiler import HardwareProfile

RUNTIME_BUFFER_GB = 4.0


@dataclass(frozen=True)
class ExecutionPlan:
    """Concrete execution settings selected for one model and machine."""

    tier: int
    mode: str
    precision: str
    batch_size: int
    max_prompt_length: int
    device_map: str
    quantization: Optional[str]
    notice: str = ""


def _quantized_config(model_info: Mapping[str, Any]) -> bool:
    config = model_info.get("quantization_config", {})
    return bool(
        model_info.get("quantization_method")
        or (isinstance(config, Mapping) and config.get("quant_method"))
    )


def select_execution_plan(
    profile: HardwareProfile,
    model_info: Mapping[str, Any],
    override_tier: Optional[int | str] = None,
) -> ExecutionPlan:
    """Select a memory tier and vendor-compatible precision strategy."""
    model_size = max(0.0, float(model_info.get("model_size_gb", profile.model_size_gb) or 0.0))
    unified_fits = (
        profile.is_unified_memory
        and profile.free_ram_gb >= model_size * 1.5 + RUNTIME_BUFFER_GB
    )
    if unified_fits or profile.free_vram_gb >= model_size * 1.5 + RUNTIME_BUFFER_GB:
        selected_tier = 1
    elif profile.free_vram_gb >= model_size * 0.6 + RUNTIME_BUFFER_GB:
        selected_tier = 2
    else:
        selected_tier = 3

    if override_tier is not None and str(override_tier).casefold() not in ("", "auto"):
        tier_names = {
            "1": 1, "tier 1": 1, "monolithic": 1,
            "2": 2, "tier 2": 2, "split_compute": 2,
            "3": 3, "tier 3": 3, "shard_streaming": 3,
        }
        try:
            selected_tier = tier_names[str(override_tier).casefold()]
        except KeyError as error:
            raise ValueError(f"Unknown tier override: {override_tier}") from error

    mode_by_tier = {1: "monolithic", 2: "split_compute", 3: "shard_streaming"}
    batch_by_tier = {1: 16, 2: 4, 3: 1}
    mode = mode_by_tier[selected_tier]
    quantized_checkpoint = _quantized_config(model_info)
    notice = profile.throughput_notice

    if profile.backend == "nvidia_cuda":
        precision = "bfloat16"
        quantization = None
        if selected_tier in (2, 3) and not quantized_checkpoint:
            precision = "bnb_4bit"
            quantization = "nf4"
        device_map = "auto" if selected_tier == 3 else "cuda"
    elif profile.backend == "amd_rocm":
        precision = "float16"
        quantization = "prequantized" if quantized_checkpoint else None
        device_map = "auto" if selected_tier in (2, 3) else "cuda"
        if selected_tier in (2, 3):
            notice = (notice + " " if notice else "") + (
                "ROCm uses native float16/bfloat16 with CPU offloading; bitsandbytes NF4 is disabled."
            )
    else:
        precision = "float32"
        quantization = None
        device_map = "auto" if selected_tier == 3 else "cpu"
        if not notice:
            notice = "CPU/offloaded execution selected; throughput may be limited."

    return ExecutionPlan(
        tier=selected_tier,
        mode=mode,
        precision=precision,
        batch_size=batch_by_tier[selected_tier],
        max_prompt_length=512,
        device_map=device_map,
        quantization=quantization,
        notice=notice,
    )
