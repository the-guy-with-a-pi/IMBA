"""Gradio interface for local IMBA model inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, List

import gradio as gr
import psutil

from imba.pipeline import PipelineController, run_pipeline
from imba.profiler import (
    discover_local_models,
    inspect_model_config,
    profile_hardware,
    recover_missing_model_config,
)

controller = PipelineController()


def _hardware_badge() -> str:
    profile = profile_hardware()
    names = {
        "nvidia_cuda": "NVIDIA CUDA",
        "amd_rocm": "AMD ROCm",
        "directml": "DirectML",
        "cpu": "CPU",
    }
    return (
        f"**{names[profile.backend]}** — {profile.device_name}  \n"
        f"Free VRAM: {profile.free_vram_gb:.2f} GB | "
        f"Free RAM: {profile.free_ram_gb:.2f} GB"
    )


def _memory_readout() -> str:
    ram = psutil.virtual_memory()
    vram_text = "N/A"
    try:
        import torch

        if torch.cuda.is_available():
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            vram_text = f"{free_bytes / (1024 ** 3):.2f} / {total_bytes / (1024 ** 3):.2f} GB free/total"
    except (ImportError, RuntimeError, AttributeError):
        vram_text = "Unavailable"
    return f"VRAM: {vram_text} | RAM available: {ram.available / (1024 ** 3):.2f} GB"


def _run(
    model_path: str,
    report_dir: str,
    tier: str,
    batch_size: int,
    prompt_length: int,
) -> Iterator[tuple[str, str, str, List[List[Any]], int]]:
    controller.reset()
    log_lines: List[str] = []
    phase = "profiling"
    badge = _hardware_badge()
    table: List[List[Any]] = []
    selected_batch_size = batch_size
    if not model_path:
        yield (
            "[error] Select a discovered model folder before starting inspection.",
            "error",
            badge,
            table,
            selected_batch_size,
        )
        return
    config_problem = _model_config_problem(model_path)
    if config_problem:
        yield (
            "[error] Checkpoint found, but it cannot be loaded yet: "
            f"{config_problem} Add the matching config.json from the model's "
            "original source, then scan the folder again.",
            "error",
            badge,
            table,
            selected_batch_size,
        )
        return
    try:
        events = run_pipeline(
            model_path=model_path,
            report_dir=report_dir or None,
            override_tier=tier,
            batch_size=batch_size,
            max_prompt_length=prompt_length,
            controller=controller,
        )
        for event in events:
            phase = event.phase
            log_lines.append(f"[{event.phase}] {event.message}")
            if event.data and event.phase == "profiling":
                profile = event.data["profile"]
                plan = event.data["plan"]
                selected_batch_size = plan["batch_size"]
                backend_names = {
                    "nvidia_cuda": "NVIDIA CUDA",
                    "amd_rocm": "AMD ROCm",
                    "directml": "DirectML",
                    "cpu": "CPU",
                }
                badge = (
                    f"**{backend_names[profile['backend']]}** — {profile['device_name']}  \n"
                    f"Free VRAM: {profile['free_vram_gb']:.2f} GB | "
                    f"Free RAM: {profile['free_ram_gb']:.2f} GB | "
                    f"Precision: {plan['precision']} | Tier: {plan['tier']}"
                )
            if event.data and event.phase == "done":
                table = [
                    [
                        row["prompt"], row["response"], row["token_count"],
                        row["tokens_per_second"], row["repetition_rate"],
                        row["perplexity"], row["status"],
                    ]
                    for row in event.data["evaluation"]
                ]
            yield "\n".join(log_lines), phase, badge, table, selected_batch_size
    except Exception as error:
        log_lines.append(f"[error] {type(error).__name__}: {error}")
        yield "\n".join(log_lines), "error", badge, table, selected_batch_size


def _cancel() -> str:
    controller.cancel()
    return "Cancellation requested; stopping at the current safe phase boundary."


def _preview_batch_size(model_folder: str, tier_override: str) -> int:
    if not model_folder:
        return 0
    profile = profile_hardware(model_folder)
    from imba.profiler import inspect_model_config
    from imba.router import select_execution_plan

    model_info = inspect_model_config(model_folder)
    model_info["model_size_gb"] = profile.model_size_gb
    return select_execution_plan(profile, model_info, tier_override).batch_size


def _find_models(search_root: str, tier_override: str) -> tuple[Any, str, int]:
    if not search_root or not search_root.strip():
        return gr.Dropdown(choices=[], value=None), "Enter a folder path to search.", 0
    try:
        models = discover_local_models(search_root)
    except (OSError, ValueError) as error:
        return gr.Dropdown(choices=[], value=None), f"Could not search folder: {error}", 0

    missing_configs = [path for path in models if not (Path(path) / "config.json").is_file()]
    model_states = [(path, _model_config_problem(path)) for path in models]
    choices = [
        (
            f"{Path(path).name} — {path}"
            + (f" [incomplete: {problem}]" if problem else ""),
            path,
        )
        for path, problem in model_states
    ]
    if not choices:
        return (
            gr.Dropdown(choices=[], value=None),
            "No model checkpoints found. Search a folder containing .safetensors "
            "or .bin model weights.",
            0,
        )
    complete_paths = [path for path, problem in model_states if not problem]
    selected_path = complete_paths[0] if complete_paths else choices[0][1]
    incomplete_count = len(models) - len(complete_paths)
    try:
        batch = _preview_batch_size(selected_path, tier_override)
    except (OSError, ValueError, KeyError) as error:
        batch = 0
        message = f"Found {len(models)} model(s), but could not preview hardware settings: {error}"
    else:
        message = f"Found {len(models)} checkpoint folder(s). Select one below."
    recovered_count = sum(
        1 for path in missing_configs if (Path(path) / "config.json").is_file()
    )
    if recovered_count:
        message += f" Automatically recovered {recovered_count} matching config.json file(s)."
    if incomplete_count:
        message += (
            f" {incomplete_count} checkpoint(s) need a matching config.json "
            "before they can be inspected."
        )
    return gr.Dropdown(choices=choices, value=selected_path), message, batch


def _model_config_problem(model_folder: str) -> str:
    config_path = Path(model_folder) / "config.json"
    if not config_path.is_file():
        recovered, detail = recover_missing_model_config(model_folder)
        if not recovered:
            return f"missing config.json ({detail})"
    try:
        config = inspect_model_config(model_folder)
    except (OSError, ValueError):
        return "invalid config.json"
    if not isinstance(config.get("model_type"), str) or not config["model_type"]:
        return "config.json is missing model_type"
    return ""


with gr.Blocks(title="IMBA — Intermodel Benchmark & Architecture Inspector") as demo:
    gr.Markdown("# IMBA\nLocal model architecture and coherence inspection")
    with gr.Row():
        search_root = gr.Textbox(
            label="Search folder for models",
            placeholder=r"C:\models",
        )
        find_models = gr.Button("Find models")
    discovery_status = gr.Markdown(
        "Enter a parent folder and click **Find models**. Checkpoints missing "
        "a matching config.json will still be listed with a warning."
    )
    model_path = gr.Dropdown(
        choices=[],
        value=None,
        label="Model to inspect",
        interactive=True,
    )
    with gr.Row():
        report_dir = gr.Textbox(label="Report output directory (optional)")
    badge = gr.Markdown(_hardware_badge())
    with gr.Row():
        tier = gr.Dropdown(
            choices=["Auto", "Tier 1", "Tier 2", "Tier 3"],
            value="Auto",
            label="Execution tier",
        )
        batch_size = gr.Slider(0, 16, value=0, step=1, label="Batch size (0 = Auto)")
        prompt_length = gr.Slider(64, 4096, value=512, step=64, label="Max prompt length")
    with gr.Row():
        start = gr.Button("Inspect model", variant="primary")
        cancel = gr.Button("Cancel")
    with gr.Row():
        phase = gr.Textbox(label="Phase status", value="idle", interactive=False)
        memory = gr.Textbox(label="Live VRAM / RAM", value=_memory_readout(), interactive=False)
    log_panel = gr.Textbox(label="Live log", lines=14, interactive=False)
    results = gr.Dataframe(
        headers=[
            "Prompt", "Response", "Tokens", "Tokens/sec", "Repetition rate",
            "Perplexity", "Status",
        ],
        label="Evaluation results",
        interactive=False,
    )
    start.click(
        _run,
        inputs=[model_path, report_dir, tier, batch_size, prompt_length],
        outputs=[log_panel, phase, badge, results, batch_size],
    )
    cancel.click(_cancel, outputs=[phase])
    find_models.click(
        _find_models,
        inputs=[search_root, tier],
        outputs=[model_path, discovery_status, batch_size],
    )
    search_root.submit(
        _find_models,
        inputs=[search_root, tier],
        outputs=[model_path, discovery_status, batch_size],
    )
    model_path.change(_preview_batch_size, inputs=[model_path, tier], outputs=[batch_size])
    tier.change(_preview_batch_size, inputs=[model_path, tier], outputs=[batch_size])
    memory_timer = gr.Timer(2)
    memory_timer.tick(_memory_readout, outputs=[memory])


if __name__ == "__main__":
    demo.queue().launch()
