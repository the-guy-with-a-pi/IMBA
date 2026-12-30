"""Memory-conscious shared options for Transformers model loading."""

from __future__ import annotations

from typing import Any, Dict


def model_loading_kwargs(
    torch_module: Any,
    precision: str,
    device_map: str,
    transformers_version: str,
) -> Dict[str, Any]:
    """Build conservative loader options for accelerator and CPU runtimes."""
    dtype = {
        "bfloat16": torch_module.bfloat16,
        "float16": torch_module.float16,
        "float32": torch_module.float32,
        "bnb_4bit": torch_module.bfloat16,
    }[precision]
    try:
        transformers_major = int(transformers_version.split(".", 1)[0])
    except (AttributeError, ValueError):
        transformers_major = 0
    kwargs: Dict[str, Any] = {
        "low_cpu_mem_usage": True,
        "offload_state_dict": True,
        "device_map": device_map,
    }
    if transformers_major >= 5:
        kwargs["dtype"] = dtype
        kwargs["use_kernels"] = False
    else:
        kwargs["torch_dtype"] = dtype
    return kwargs
