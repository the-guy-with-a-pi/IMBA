"""Hardware and local model profiling utilities."""

from __future__ import annotations

import json
import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.error import URLError
from urllib.request import Request, urlopen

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


def discover_local_models(
    search_path: str | os.PathLike[str],
    max_depth: int = 8,
) -> List[str]:
    """Find local checkpoint folders below a search path.

    Configuration completeness is reported separately by the UI. Requiring it
    here would hide checkpoint-only folders the user may want to identify.
    """
    root = Path(search_path).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Model search path does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Model search path is not a folder: {root}")

    skipped_directories = {
        ".git", ".cache", "__pycache__", "node_modules", "venv", ".venv"
    }
    found: List[str] = []
    root_depth = len(root.parts)

    def on_walk_error(error: OSError) -> None:
        raise error

    for current, directories, filenames in os.walk(
        root, topdown=True, followlinks=False, onerror=on_walk_error
    ):
        folder = Path(current)
        depth = len(folder.parts) - root_depth
        directories[:] = [
            name for name in directories
            if name.casefold() not in skipped_directories
            and depth < max_depth
            and not (folder / name).is_symlink()
        ]
        weights = (
            list(folder.glob("*.safetensors"))
            + list(folder.glob("*.bin"))
            + list(folder.glob("*.safetensors.index.json"))
            + list(folder.glob("*.bin.index.json"))
        )
        if weights:
            found.append(str(folder.resolve()))

    return sorted(set(found), key=str.casefold)


def recover_missing_model_config(
    model_path: str | os.PathLike[str],
    hub_cache: Optional[str | os.PathLike[str]] = None,
) -> Tuple[bool, str]:
    """Recover a missing config from an exact Hugging Face snapshot revision.

    The downloader's local-dir cache records a revision and file manifest but
    not its repository ID. Match that revision against standard Hugging Face
    cache refs/snapshots, then fetch only the manifest-listed config and verify
    its size and Git blob hash before saving it.
    """
    folder = Path(model_path).expanduser()
    config_path = folder / "config.json"
    if config_path.is_file():
        return True, "config.json already exists"
    if not folder.is_dir():
        return False, f"model folder does not exist: {folder}"

    tree_folder = folder / ".cache" / "huggingface" / "trees"
    manifests: List[Tuple[str, Dict[str, Any]]] = []
    try:
        tree_files = sorted(tree_folder.glob("*.json"))
    except OSError as error:
        return False, f"could not read local Hugging Face manifest: {error}"
    for tree_file in tree_files:
        try:
            with tree_file.open("r", encoding="utf-8") as file:
                manifest = json.load(file)
            entry = manifest.get("files", {}).get("config.json")
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
        if isinstance(entry, dict) and isinstance(entry.get("size"), int):
            manifests.append((tree_file.stem, entry))
    if not manifests:
        return False, "no local Hugging Face snapshot manifest identifies a matching config"

    cache_roots: List[Path] = []
    if hub_cache is not None:
        cache_roots.append(Path(hub_cache).expanduser())
    else:
        configured_cache = os.environ.get("HF_HUB_CACHE")
        configured_home = os.environ.get("HF_HOME")
        if configured_cache:
            cache_roots.append(Path(configured_cache).expanduser())
        if configured_home:
            cache_roots.append(Path(configured_home).expanduser() / "hub")
        cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    cache_roots = list(dict.fromkeys(cache_roots))

    matches: List[Tuple[str, str, Optional[Path]]] = []
    for cache_root in cache_roots:
        if not cache_root.is_dir():
            continue
        for repository in cache_root.glob("models--*"):
            repository_id = repository.name[len("models--"):].replace("--", "/")
            for revision, manifest_entry in manifests:
                snapshot_config = repository / "snapshots" / revision / "config.json"
                if snapshot_config.is_file():
                    matches.append((repository_id, revision, snapshot_config))
                    continue
                refs = repository / "refs"
                if refs.is_dir():
                    for ref_file in refs.iterdir():
                        try:
                            ref_revision = ref_file.read_text(encoding="utf-8").strip()
                        except OSError:
                            continue
                        if ref_revision == revision:
                            matches.append((repository_id, revision, None))
                            break
    if not matches:
        return False, (
            "the matching revision is known, but its source repository is not "
            "present in the Hugging Face cache"
        )

    errors: List[str] = []
    checked: Set[Tuple[str, str]] = set()
    for repository_id, revision, snapshot_config in matches:
        key = (repository_id, revision)
        if key in checked:
            continue
        checked.add(key)
        manifest_entry = next(
            entry for manifest_revision, entry in manifests if manifest_revision == revision
        )
        try:
            if snapshot_config is not None:
                config_bytes = snapshot_config.read_bytes()
            else:
                url = (
                    f"https://huggingface.co/{repository_id}/resolve/"
                    f"{revision}/config.json?download=true"
                )
                request = Request(url, headers={"User-Agent": "IMBA/0.2"})
                with urlopen(request, timeout=30) as response:
                    config_bytes = response.read()
            expected_size = manifest_entry["size"]
            expected_blob = manifest_entry.get("blob_id")
            actual_blob = hashlib.sha1(
                b"blob " + str(len(config_bytes)).encode("ascii") + b"\0" + config_bytes
            ).hexdigest()
            if len(config_bytes) != expected_size:
                raise ValueError(
                    f"downloaded config size {len(config_bytes)} does not match "
                    f"snapshot manifest size {expected_size}"
                )
            if expected_blob and actual_blob != expected_blob:
                raise ValueError("downloaded config does not match the model snapshot")
            config = json.loads(config_bytes)
            if not isinstance(config, dict) or not isinstance(config.get("model_type"), str):
                raise ValueError("downloaded config does not declare model_type")
            temporary_path = config_path.with_name("config.json.imba-tmp")
            temporary_path.write_bytes(config_bytes)
            temporary_path.replace(config_path)
            return True, f"recovered config.json from {repository_id}@{revision}"
        except (OSError, URLError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"{repository_id}@{revision}: {error}")
    return False, "could not recover matching config.json: " + "; ".join(errors)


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
