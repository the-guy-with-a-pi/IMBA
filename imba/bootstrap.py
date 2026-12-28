"""First-run Windows runtime setup for IMBA.

This module intentionally uses only the Python standard library so it can run
before the managed environment, PyTorch, or Gradio exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PYTHON_DOWNLOAD_URL = "https://www.python.org/downloads/windows/"
CUDA_INDEX_URL = "https://download.pytorch.org/whl/cu128"
ROCM_INDEX_URL = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/"
ROCM_VERSION = "7.2.1"
ROCM_TORCH_VERSION = "2.9.1"
ROCM_TORCHVISION_VERSION = "0.24.1"
CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"
STATE_VERSION = 1


def _app_root() -> Path:
    """Return the directory containing the installed app files."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _data_root() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "IMBA"
    return Path.home() / "AppData" / "Local" / "IMBA"


def get_environment_paths() -> Tuple[Path, Path, Path]:
    """Return managed environment directory, its Python executable, and state."""
    root = _data_root()
    python_exe = root / "venv" / "Scripts" / "python.exe"
    return root / "venv", python_exe, root / "setup_state.json"


def _query_gpu_names() -> List[str]:
    """Query display adapters and NVIDIA's utility without importing torch."""
    names: List[str] = []
    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    if powershell:
        command = (
            "Get-CimInstance Win32_VideoController | "
            "Select-Object -ExpandProperty Name | ConvertTo-Json -Compress"
        )
        try:
            result = subprocess.run(
                [powershell, "-NoProfile", "-NonInteractive", "-Command", command],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                parsed = json.loads(result.stdout)
                candidates = parsed if isinstance(parsed, list) else [parsed]
                names.extend(str(item).strip() for item in candidates if item)
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
            print(f"GPU name query through PowerShell failed: {error}", flush=True)

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            result = subprocess.run(
                [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if result.returncode == 0:
                names.extend(
                    line.strip() for line in result.stdout.splitlines() if line.strip()
                )
        except (OSError, subprocess.SubprocessError) as error:
            print(f"nvidia-smi query failed: {error}", flush=True)

    return list(dict.fromkeys(names))


def backend_from_gpu_names(names: Iterable[str]) -> str:
    """Map reported Windows video-controller names to a supported backend."""
    normalized_names = [name.casefold() for name in names]
    if any("nvidia" in name or "geforce" in name or "quadro" in name for name in normalized_names):
        return "nvidia_cuda"
    if any(
        "radeon rx 9" in name or "rx 9" in name
        for name in normalized_names
    ):
        return "amd_rocm_gfx120x"
    if any(
        "radeon rx 7" in name or "rx 7" in name
        for name in normalized_names
    ):
        return "amd_rocm_gfx110x"
    return "cpu"


def detect_backend() -> Tuple[str, List[str]]:
    """Return the chosen backend and detected display adapter names."""
    names = _query_gpu_names()
    return backend_from_gpu_names(names), names


def index_url_for_backend(backend: str) -> str:
    """Return the package index used for the selected runtime."""
    if backend == "nvidia_cuda":
        return CUDA_INDEX_URL
    if backend in ("amd_rocm_gfx110x", "amd_rocm_gfx120x"):
        return ROCM_INDEX_URL
    if backend == "cpu":
        return CPU_INDEX_URL
    raise ValueError(f"Unsupported backend: {backend}")


def _backend_from_override(value: str, detected: str) -> str:
    mapping = {
        "auto": detected,
        "cuda": "nvidia_cuda",
        "rocm-gfx110x": "amd_rocm_gfx110x",
        "rocm-gfx120x": "amd_rocm_gfx120x",
        "cpu": "cpu",
    }
    return mapping[value]


def _probe_python(command: Sequence[str]) -> Optional[Tuple[List[str], Tuple[int, int]]]:
    try:
        result = subprocess.run(
            list(command) + [
                "-c",
                "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}'); "
                "print(sys.executable)",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    lines = result.stdout.strip().splitlines()
    if len(lines) < 2:
        return None
    try:
        major, minor = (int(part) for part in lines[0].split(".", 1))
    except ValueError:
        return None
    if major != 3 or minor < 12:
        return None
    return list(command), (major, minor)


def find_python_runtime() -> Tuple[List[str], Tuple[int, int]]:
    """Prefer the Python 3.12 launcher target, then use Python on PATH."""
    py_launcher = shutil.which("py")
    if py_launcher:
        preferred = _probe_python([py_launcher, "-3.12"])
        if preferred:
            return preferred

    python_command = shutil.which("python")
    if python_command:
        fallback = _probe_python([python_command])
        if fallback:
            version = fallback[1]
            print(
                f"Python 3.12 was not found through the py launcher; using "
                f"Python {version[0]}.{version[1]} from PATH. Python 3.12 is "
                f"recommended for AMD ROCm. Install it from {PYTHON_DOWNLOAD_URL}",
                flush=True,
            )
            return fallback

    raise RuntimeError(
        "IMBA needs Python 3.12 or newer to create its managed environment. "
        f"Install Python from {PYTHON_DOWNLOAD_URL}, enable the Python launcher, "
        "and try again."
    )


def _device_signature(names: Sequence[str], desired_backend: str) -> str:
    payload = json.dumps(
        {"backend": desired_backend, "devices": sorted(name.casefold() for name in names)},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_state(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as file:
            state = json.load(file)
        if not isinstance(state, dict) or state.get("schema_version") != STATE_VERSION:
            return None
        return state
    except (OSError, json.JSONDecodeError):
        return None


def _state_valid(
    state: Optional[Dict[str, Any]],
    python_exe: Path,
    signature: str,
    desired_backend: str,
) -> bool:
    verification = state.get("verification") if state else None
    valid_verification = (
        isinstance(verification, dict)
        and {"version", "hip", "cuda_available", "device_name"}.issubset(verification)
    )
    return bool(
        state
        and python_exe.is_file()
        and state.get("hardware_signature") == signature
        and state.get("desired_backend") == desired_backend
        and valid_verification
        and state.get("installed_backend") in (
            "nvidia_cuda", "amd_rocm_gfx110x", "amd_rocm_gfx120x", "cpu"
        )
    )


def _stream_command(
    command: Sequence[str],
    current_step: str,
    cwd: Optional[Path] = None,
) -> int:
    print(f"\n==> {current_step}", flush=True)
    print("$ " + subprocess.list2cmdline(list(command)), flush=True)
    process = subprocess.Popen(
        list(command),
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
    return process.wait()


def _pip(python_exe: Path, args: Sequence[str], label: str) -> None:
    code = _stream_command([str(python_exe), "-m", "pip", *args], label)
    if code != 0:
        raise RuntimeError(f"{label} failed with exit code {code}.")


def _python_command(
    python_prefix: Sequence[str],
    args: Sequence[str],
    label: str,
    cwd: Optional[Path] = None,
) -> None:
    code = _stream_command([*python_prefix, *args], label, cwd)
    if code != 0:
        raise RuntimeError(f"{label} failed with exit code {code}.")


def _create_environment(venv_dir: Path, python_prefix: Sequence[str]) -> Path:
    print(f"\n==> Creating managed Python environment at {venv_dir}", flush=True)
    _python_command(python_prefix, ["-m", "venv", str(venv_dir)], "Create managed environment")
    python_exe = venv_dir / "Scripts" / "python.exe"
    if not python_exe.is_file():
        raise RuntimeError(f"Virtual environment Python was not created: {python_exe}")
    _pip(python_exe, ["install", "--upgrade", "pip"], "Upgrade pip")
    return python_exe


def _torch_install_args(backend: str) -> List[str]:
    if backend == "nvidia_cuda":
        return ["install", "torch", "--index-url", CUDA_INDEX_URL]
    if backend in ("amd_rocm_gfx110x", "amd_rocm_gfx120x"):
        return [
            "install",
            "--pre",
            "--no-cache-dir",
            *_rocm_runtime_wheels(),
        ]
    if backend == "cpu":
        return ["install", "torch", "--index-url", CPU_INDEX_URL]
    raise ValueError(f"Unsupported backend: {backend}")


def _rocm_runtime_wheels() -> List[str]:
    """Return AMD's documented Windows SDK and CPython 3.12 PyTorch wheels."""
    base = ROCM_INDEX_URL
    return [
        f"{base}rocm_sdk_core-{ROCM_VERSION}-py3-none-win_amd64.whl",
        f"{base}rocm_sdk_devel-{ROCM_VERSION}-py3-none-win_amd64.whl",
        f"{base}rocm_sdk_libraries_custom-{ROCM_VERSION}-py3-none-win_amd64.whl",
        f"{base}rocm-{ROCM_VERSION}.tar.gz",
        f"{base}torch-{ROCM_TORCH_VERSION}%2Brocm{ROCM_VERSION}-cp312-cp312-win_amd64.whl",
        f"{base}torchaudio-{ROCM_TORCH_VERSION}%2Brocm{ROCM_VERSION}-cp312-cp312-win_amd64.whl",
        f"{base}torchvision-{ROCM_TORCHVISION_VERSION}%2Brocm{ROCM_VERSION}-cp312-cp312-win_amd64.whl",
    ]


def _verify_torch(python_exe: Path, backend: str) -> Dict[str, Any]:
    verify_script = (
        "import json, torch; "
        "available = bool(torch.cuda.is_available()); "
        "name = torch.cuda.get_device_name(0) if available else 'CPU'; "
        "print(json.dumps({'version': torch.__version__, "
        "'hip': torch.version.hip, 'cuda_available': available, "
        "'device_name': name}))"
    )
    print("\n==> Verifying installed PyTorch runtime", flush=True)
    try:
        result = subprocess.run(
            [str(python_exe), "-c", verify_script],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"Could not run PyTorch verification: {error}") from error
    print(result.stdout, end="", flush=True)
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr, flush=True)
    if result.returncode != 0:
        raise RuntimeError(
            "PyTorch verification subprocess failed with exit code "
            f"{result.returncode}."
        )
    try:
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        verification = json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError) as error:
        raise RuntimeError("PyTorch verification returned invalid output.") from error

    available = bool(verification["cuda_available"])
    hip = verification["hip"]
    if backend == "nvidia_cuda" and (not available or hip is not None):
        raise RuntimeError("Installed runtime did not verify as an active NVIDIA CUDA device.")
    if backend.startswith("amd_rocm_") and (not available or hip is None):
        raise RuntimeError("Installed runtime did not verify as an active AMD ROCm device.")
    if backend == "cpu" and available:
        raise RuntimeError("CPU runtime unexpectedly reports an active CUDA device.")
    return verification


def _remove_gpu_packages(python_exe: Path) -> None:
    _stream_command(
        [
            str(python_exe), "-m", "pip", "uninstall", "-y",
            "torch", "torchvision", "torchaudio", "rocm",
            "rocm-sdk-core", "rocm-sdk-devel", "rocm-sdk-libraries-custom",
            "bitsandbytes",
        ],
        "Remove incomplete accelerator packages before CPU fallback",
    )


def _install_torch(python_exe: Path, desired_backend: str) -> Tuple[str, Dict[str, Any], bool]:
    fallback_used = False
    try:
        if desired_backend.startswith("amd_rocm_"):
            _pip(
                python_exe,
                ["install", "--no-cache-dir", *_rocm_runtime_wheels()[:4]],
                "Install AMD ROCm SDK libraries",
            )
            _pip(
                python_exe,
                [
                    "install",
                    "--pre",
                    "--no-cache-dir",
                    *_rocm_runtime_wheels()[4:],
                ],
                f"Install {desired_backend} PyTorch wheels",
            )
        else:
            _pip(
                python_exe,
                _torch_install_args(desired_backend),
                f"Install {desired_backend} PyTorch runtime",
            )
        if desired_backend == "nvidia_cuda":
            _pip(python_exe, ["install", "bitsandbytes"], "Install NVIDIA bitsandbytes")
        verification = _verify_torch(python_exe, desired_backend)
        return desired_backend, verification, fallback_used
    except RuntimeError as error:
        if desired_backend == "cpu":
            raise
        print(
            f"\nGPU runtime setup failed: {error}\n"
            "Falling back to the CPU PyTorch runtime. The app can still run, "
            "but model evaluation will be slower.",
            flush=True,
        )
        fallback_used = True
        _remove_gpu_packages(python_exe)
        _pip(
            python_exe,
            _torch_install_args("cpu"),
            "Install CPU PyTorch fallback",
        )
        verification = _verify_torch(python_exe, "cpu")
        return "cpu", verification, fallback_used


def _requirements_hash(requirements: Path) -> str:
    return hashlib.sha256(requirements.read_bytes()).hexdigest()


def ensure_setup(
    backend_override: str = "auto",
    reconfigure_gpu: bool = False,
) -> Dict[str, Any]:
    """Create/update the user-local Python runtime if hardware or state changed."""
    venv_dir, python_exe, state_path = get_environment_paths()
    root = state_path.parent
    root.mkdir(parents=True, exist_ok=True)
    app_root = _app_root()
    requirements = app_root / "requirements.txt"
    if not requirements.is_file():
        raise FileNotFoundError(f"IMBA requirements file is missing: {requirements}")

    detected_backend, gpu_names = detect_backend()
    desired_backend = _backend_from_override(backend_override, detected_backend)
    signature = _device_signature(gpu_names, desired_backend)
    requirement_hash = _requirements_hash(requirements)
    state = _load_state(state_path)

    if not reconfigure_gpu and _state_valid(state, python_exe, signature, desired_backend):
        if state and state.get("requirements_hash") != requirement_hash:
            _pip(
                python_exe,
                ["install", "-r", str(requirements)],
                "Update IMBA application dependencies",
            )
            state["requirements_hash"] = requirement_hash
            _write_state(state_path, state)
        else:
            print(
                "IMBA setup is current; reusing the existing local PyTorch environment.",
                flush=True,
            )
        return state or {}

    print(f"Detected video adapters: {', '.join(gpu_names) if gpu_names else 'none'}", flush=True)
    print(f"Selected runtime backend: {desired_backend}", flush=True)
    python_prefix, python_version = find_python_runtime()
    print(
        f"Using Python {python_version[0]}.{python_version[1]} to create the managed environment.",
        flush=True,
    )
    existing_environment = python_exe.is_file()
    if not existing_environment:
        python_exe = _create_environment(venv_dir, python_prefix)
    else:
        print("Reconfiguring the PyTorch runtime in the existing managed environment.", flush=True)
        _remove_gpu_packages(python_exe)

    installed_backend, verification, fallback_used = _install_torch(
        python_exe, desired_backend
    )
    _pip(
        python_exe,
        ["install", "-r", str(requirements)],
        "Install IMBA application dependencies",
    )

    completed = {
        "schema_version": STATE_VERSION,
        "hardware_signature": signature,
        "detected_backend": detected_backend,
        "desired_backend": desired_backend,
        "installed_backend": installed_backend,
        "gpu_names": gpu_names,
        "python_version": f"{python_version[0]}.{python_version[1]}",
        "verification": verification,
        "fallback_used": fallback_used,
        "requirements_hash": requirement_hash,
        "configured_at": int(time.time()),
    }
    _write_state(state_path, completed)
    print(
        f"IMBA setup complete: {installed_backend} runtime, "
        f"PyTorch {verification['version']} on {verification['device_name']}.",
        flush=True,
    )
    return completed


def _write_state(state_path: Path, state: Dict[str, Any]) -> None:
    temporary_path = state_path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(state, file, indent=2)
    temporary_path.replace(state_path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Configure IMBA's user-local Python runtime.")
    parser.add_argument(
        "--reconfigure-gpu",
        action="store_true",
        help="force reinstall the selected accelerator runtime",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cuda", "rocm-gfx110x", "rocm-gfx120x", "cpu"),
        default="auto",
        help="override automatic backend detection",
    )
    args = parser.parse_args(argv)
    try:
        ensure_setup(args.backend, args.reconfigure_gpu)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"IMBA setup error: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
