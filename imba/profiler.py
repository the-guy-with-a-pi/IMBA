"""Hardware and local model profiling utilities."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Set

import psutil

try:
    import torch
except ImportError:  # CPU-only installations may not have PyTorch yet.
    torch = None  # type: ignore[assignment]


@dataclass(frozen=True)
class HardwareProfile:
    """Snapshot of the machine resources available to an IMBA run."""

    backend: str
    device_name: str
    free_vram_gb: float
    free_ram_gb: float
    is_unified_memory: bool
    quant_strategy: str
    model_size_gb: float = 0.0
    total_ram_gb: float = 0.0
    total_vram_gb: float = 0.0
    throughput_notice: str = ""


def _gb(byte_count: int) -> float:
    return byte_count / (1024 ** 3)


def _detect_backend() -> tuple[str, str, float, float]:
    """Return backend, device name, free VRAM, and total/reported VRAM."""
    backend = "cpu"
    device_name = "CPU"
    free_vram = 0.0
    total_vram = 0.0

    if torch is not None and torch.cuda.is_available():
        try:
            device_name = str(torch.cuda.get_device_name(0))
        except (RuntimeError, AttributeError):
            device_name = "CUDA-compatible GPU"
        hip_version = getattr(getattr(torch, "version", None), "hip", None)
        backend = "amd_rocm" if hip_version is not None else "nvidia_cuda"
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            free_vram = _gb(int(free_bytes))
            total_vram = _gb(int(total_bytes))
        except (RuntimeError, AttributeError):
            try:
                total_vram = _gb(int(torch.cuda.get_device_properties(0).total_memory))
            except (RuntimeError, AttributeError):
                pass
        return backend, device_name, free_vram, total_vram

    if sys.platform == "win32":
        try:
            import torch_directml  # type: ignore[import-not-found]  # noqa: F401

            backend = "directml"
            device_name = "DirectML device"
        except ImportError:
            pass
    return backend, device_name, free_vram, total_vram


def _is_unified_memory(device_name: str, total_vram_gb: float, total_ram_gb: float) -> bool:
    """Identify AMD APUs whose reported graphics memory is system memory."""
    normalized = device_name.casefold()
    amd_apu_markers = (
        "ryzen ai",
        "strix halo",
        "radeon 780m",
        "radeon 880m",
        "radeon 890m",
        "radeon graphics",
    )
    name_matches = any(marker in normalized for marker in amd_apu_markers)
    if not name_matches or total_ram_gb <= 0 or total_vram_gb <= 0:
        return False
    return total_vram_gb >= total_ram_gb * 0.5


def _index_shards(index_path: Path) -> Set[str]:
    try:
        with index_path.open("r", encoding="utf-8") as file:
            weight_map = json.load(file).get("weight_map", {})
        return {str(filename) for filename in weight_map.values()}
    except (OSError, json.JSONDecodeError, AttributeError, TypeError):
        return set()


def estimate_model_size_gb(model_path: str | os.PathLike[str]) -> float:
    """Estimate checkpoint size from local weight files, avoiding duplicate shards."""
    folder = Path(model_path).expanduser()
    if not folder.is_dir():
        return 0.0

    index_files = list(folder.glob("*.safetensors.index.json"))
    index_files.extend(folder.glob("*.bin.index.json"))
    indexed_shards: Set[Path] = set()
    for index_file in index_files:
        for shard in _index_shards(index_file):
            candidate = (folder / shard).resolve()
            if candidate.is_file():
                indexed_shards.add(candidate)

    if indexed_shards:
        files = indexed_shards
    else:
        files = {
            path.resolve()
            for pattern in ("*.safetensors", "*.bin")
            for path in folder.glob(pattern)
            if path.is_file()
        }
    return _gb(sum(path.stat().st_size for path in files))


def inspect_model_config(model_path: str | os.PathLike[str]) -> Dict[str, Any]:
    """Read relevant model metadata without loading model weights."""
    config_path = Path(model_path).expanduser() / "config.json"
    if not config_path.is_file():
        return {}
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    fields = ("architectures", "hidden_size", "num_hidden_layers", "vocab_size")
    result = {key: config[key] for key in fields if key in config}
    for key in ("quantization_config", "quantization_method", "model_type"):
        if key in config:
            result[key] = config[key]
    return result


def profile_hardware(model_path: Optional[str | os.PathLike[str]] = None) -> HardwareProfile:
    """Detect compute hardware and estimate the requested local model."""
    backend, device_name, free_vram_gb, total_vram_gb = _detect_backend()
    memory = psutil.virtual_memory()
    total_ram_gb = _gb(int(memory.total))
    free_ram_gb = _gb(int(memory.available))
    unified = _is_unified_memory(device_name, total_vram_gb, total_ram_gb)
    model_size_gb = estimate_model_size_gb(model_path) if model_path else 0.0

    strategies = {
        "nvidia_cuda": "bfloat16 (NF4 available for Tier 2/3)",
        "amd_rocm": "native bfloat16/float16; avoid bitsandbytes NF4",
        "directml": "CPU/offloaded execution",
        "cpu": "CPU execution",
    }
    notices = {
        "directml": "DirectML is detected; throughput may be limited, using CPU/offloaded execution.",
        "cpu": "No supported accelerator detected; throughput may be limited on CPU.",
    }
    return HardwareProfile(
        backend=backend,
        device_name=device_name,
        free_vram_gb=free_vram_gb,
        free_ram_gb=free_ram_gb,
        is_unified_memory=unified,
        quant_strategy=strategies[backend],
        model_size_gb=model_size_gb,
        total_ram_gb=total_ram_gb,
        total_vram_gb=total_vram_gb,
        throughput_notice=notices.get(backend, ""),
    )
