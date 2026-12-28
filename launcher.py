"""Thin Windows launcher that bootstraps the user-local IMBA environment."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

PYTHON_DOWNLOAD_URL = "https://www.python.org/downloads/windows/"


def _app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _python_probe(command: Sequence[str]) -> Optional[Tuple[List[str], Tuple[int, int]]]:
    try:
        result = subprocess.run(
            list(command) + [
                "-c",
                "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')",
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
    try:
        major, minor = (int(part) for part in result.stdout.strip().split(".", 1))
    except ValueError:
        return None
    if major != 3 or minor < 12:
        return None
    return list(command), (major, minor)


def _find_bootstrap_python() -> Optional[List[str]]:
    launcher = shutil.which("py")
    if launcher:
        preferred = _python_probe([launcher, "-3.12"])
        if preferred:
            return preferred[0]
    python = shutil.which("python")
    if python:
        fallback = _python_probe([python])
        if fallback:
            print(
                f"Using Python {fallback[1][0]}.{fallback[1][1]} from PATH. "
                f"Python 3.12 is recommended. {PYTHON_DOWNLOAD_URL}",
                flush=True,
            )
            return fallback[0]
    return None


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the local IMBA web app.")
    parser.add_argument("--reconfigure-gpu", action="store_true")
    parser.add_argument(
        "--backend",
        choices=("auto", "cuda", "rocm-gfx110x", "rocm-gfx120x", "cpu"),
        default="auto",
    )
    return parser.parse_args(argv)


def run(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    app_root = _app_root()
    python_prefix = _find_bootstrap_python()
    if python_prefix is None:
        print(
            "Python 3.12 or newer is required for IMBA's first-run setup. "
            f"Install Python and retry: {PYTHON_DOWNLOAD_URL}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    bootstrap_command = [
        *python_prefix,
        "-m",
        "imba.bootstrap",
        "--backend",
        args.backend,
    ]
    if args.reconfigure_gpu:
        bootstrap_command.append("--reconfigure-gpu")
    print("Checking IMBA's user-local runtime...", flush=True)
    try:
        setup = subprocess.run(bootstrap_command, cwd=app_root, check=False)
    except KeyboardInterrupt:
        return 130
    if setup.returncode != 0:
        print(f"IMBA runtime setup exited with code {setup.returncode}.", file=sys.stderr)
        return setup.returncode

    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        print("LOCALAPPDATA is not set; cannot find IMBA's managed environment.", file=sys.stderr)
        return 1
    managed_python = Path(local_app_data) / "IMBA" / "venv" / "Scripts" / "python.exe"
    app_script = app_root / "app.py"
    if not managed_python.is_file():
        print(f"Managed Python was not created: {managed_python}", file=sys.stderr)
        return 1
    if not app_script.is_file():
        print(f"IMBA app script is missing: {app_script}", file=sys.stderr)
        return 1

    print("Starting the IMBA local web app...", flush=True)
    try:
        process = subprocess.Popen(
            [str(managed_python), str(app_script)],
            cwd=str(app_root),
        )
        return process.wait()
    except KeyboardInterrupt:
        if "process" in locals() and process.poll() is None:
            try:
                return process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                return process.wait()
        return 130
    except OSError as error:
        print(f"Could not start IMBA: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(run())
