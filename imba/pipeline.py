"""IMBA pipeline state machine and phase orchestration."""

from __future__ import annotations

import gc
import json
import threading
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from .evaluator import evaluate_model
from .inspector import run_activation_inspection
from .profiler import inspect_model_config, profile_hardware
from .router import select_execution_plan
from .shards import inspect_safetensors


PHASES = ("idle", "profiling", "inspecting", "validating", "evaluating", "done", "error")


@dataclass(frozen=True)
class PipelineEvent:
    phase: str
    message: str
    data: Optional[Dict[str, Any]] = None
    error: bool = False


class PipelineController:
    """Cancellation handle shared by the UI and currently active pipeline."""

    def __init__(self) -> None:
        self._cancel = threading.Event()

    def reset(self) -> None:
        self._cancel.clear()

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel


def _cleanup() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run_pipeline(
    model_path: str,
    report_dir: Optional[str] = None,
    override_tier: Optional[str] = None,
    batch_size: Optional[int] = None,
    max_prompt_length: int = 512,
    controller: Optional[PipelineController] = None,
) -> Iterator[PipelineEvent]:
    """Run profiling, subprocess inspection, shard validation, and evaluation."""
    active_controller = controller or PipelineController()
    destination = Path(report_dir).expanduser() if report_dir else Path(model_path).expanduser()
    try:
        destination.mkdir(parents=True, exist_ok=True)
        if active_controller.cancel_event.is_set():
            raise InterruptedError("Run cancelled.")
        yield PipelineEvent("profiling", "Profiling hardware and local model...")
        profile = profile_hardware(model_path)
        model_info = inspect_model_config(model_path)
        model_info["model_size_gb"] = profile.model_size_gb
        plan = select_execution_plan(profile, model_info, override_tier)
        if batch_size:
            plan = replace(plan, batch_size=max(1, int(batch_size)))
        plan = replace(plan, max_prompt_length=max(1, int(max_prompt_length)))
        yield PipelineEvent(
            "profiling",
            f"{profile.backend} | {plan.mode} (Tier {plan.tier}) | {plan.precision}",
            {
                "profile": asdict(profile),
                "plan": asdict(plan),
                "model_info": model_info,
            },
        )
        _cleanup()

        if active_controller.cancel_event.is_set():
            raise InterruptedError("Run cancelled.")
        yield PipelineEvent("inspecting", "Running activation inspection in a spawned process...")
        inspection = run_activation_inspection(
            model_path, destination / "inspection_report.json", plan,
            active_controller.cancel_event,
        )
        _cleanup()

        if active_controller.cancel_event.is_set():
            raise InterruptedError("Run cancelled.")
        yield PipelineEvent("validating", "Validating checkpoint shards...")
        validation = inspect_safetensors(
            model_path, cancel_event=active_controller.cancel_event
        )
        if not validation["ok"]:
            reasons = []
            if validation["invalid_tensors"]:
                reasons.append(
                    "NaN/Inf values in " + ", ".join(validation["invalid_tensors"][:10])
                )
            if validation["invalid_shapes"]:
                reasons.append(
                    "shape mismatches in " + ", ".join(validation["invalid_shapes"][:10])
                )
            raise ValueError("Checkpoint validation failed: " + "; ".join(reasons))
        (destination / "validation_report.json").write_text(
            json.dumps(validation, indent=2), encoding="utf-8"
        )
        _cleanup()

        if active_controller.cancel_event.is_set():
            raise InterruptedError("Run cancelled.")
        yield PipelineEvent("evaluating", "Running deterministic coherence smoke tests...")
        evaluation = evaluate_model(
            model_path, plan, cancel_event=active_controller.cancel_event
        )
        (destination / "evaluation_report.json").write_text(
            json.dumps(evaluation, indent=2), encoding="utf-8"
        )
        _cleanup()
        yield PipelineEvent(
            "done",
            f"Completed. Reports saved to {destination}",
            {
                "profile": asdict(profile),
                "plan": asdict(plan),
                "inspection": inspection,
                "validation": validation,
                "evaluation": evaluation,
                "report_dir": str(destination),
            },
        )
    except InterruptedError as error:
        _cleanup()
        yield PipelineEvent("error", str(error), error=True)
    except Exception as error:
        _cleanup()
        yield PipelineEvent("error", f"{type(error).__name__}: {error}", error=True)
