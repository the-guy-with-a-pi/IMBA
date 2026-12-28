"""Memory-conscious safetensors inspection, validation, and conversion."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


def inspect_safetensors(
    model_path: str | os.PathLike[str],
    output_dir: Optional[str | os.PathLike[str]] = None,
    convert_dtype: Optional[str] = None,
    cancel_event: Optional[Any] = None,
) -> Dict[str, Any]:
    """Validate checkpoint tensors one shard at a time and optionally export copies."""
    try:
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file
    except ImportError as error:
        raise RuntimeError(
            "Safetensors inspection requires torch and safetensors to be installed."
        ) from error

    folder = Path(model_path).expanduser()
    shards = sorted(folder.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {folder}")

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if convert_dtype and convert_dtype not in dtype_map:
        raise ValueError(f"Unsupported conversion dtype: {convert_dtype}")
    destination = Path(output_dir).expanduser() if output_dir else None
    if destination:
        destination.mkdir(parents=True, exist_ok=True)

    result: Dict[str, Any] = {
        "shard_count": len(shards),
        "tensor_count": 0,
        "invalid_tensors": [],
        "invalid_shapes": [],
        "tensor_shapes": {},
        "layers": {},
        "converted_files": [],
        "ok": True,
    }
    for shard in shards:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Checkpoint validation cancelled.")
        converted: Dict[str, Any] = {}
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                tensor = handle.get_tensor(name)
                shape = tuple(int(dimension) for dimension in tensor.shape)
                expected_shape = tuple(int(dimension) for dimension in handle.get_slice(name).get_shape())
                result["tensor_shapes"][name] = list(shape)
                if shape != expected_shape:
                    result["invalid_shapes"].append(name)
                result["tensor_count"] += 1
                layer = name.split(".")[0]
                layer_stats = result["layers"].setdefault(
                    layer, {"tensor_count": 0, "weight_norm_squared": 0.0}
                )
                layer_stats["tensor_count"] += 1
                if tensor.is_floating_point():
                    finite = bool(torch.isfinite(tensor).all().item())
                    norm = float(torch.linalg.vector_norm(tensor.float()).item())
                    layer_stats["weight_norm_squared"] += norm * norm
                    if not finite:
                        result["invalid_tensors"].append(name)
                if convert_dtype and tensor.is_floating_point():
                    converted[name] = tensor.to(dtype=dtype_map[convert_dtype]).contiguous()
                elif convert_dtype:
                    converted[name] = tensor.contiguous()
                del tensor
        if convert_dtype and destination:
            output_path = destination / shard.name
            save_file(converted, str(output_path))
            result["converted_files"].append(str(output_path))
            del converted

    for stats in result["layers"].values():
        stats["weight_norm"] = math.sqrt(stats.pop("weight_norm_squared"))
    result["ok"] = not result["invalid_tensors"] and not result["invalid_shapes"]
    return result
