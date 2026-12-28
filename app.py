"""Gradio interface for local IMBA model inspection."""

from __future__ import annotations

from typing import Any, Dict, Iterator, List

import gradio as gr
import psutil

from imba.pipeline import PipelineController, run_pipeline
from imba.profiler import profile_hardware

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


with gr.Blocks(title="IMBA — Intermodel Benchmark & Architecture Inspector") as demo:
    gr.Markdown("# IMBA\nLocal model architecture and coherence inspection")
    with gr.Row():
        model_path = gr.Textbox(label="Local model folder", placeholder=r"C:\models\my-model")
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
    model_path.change(_preview_batch_size, inputs=[model_path, tier], outputs=[batch_size])
    tier.change(_preview_batch_size, inputs=[model_path, tier], outputs=[batch_size])
    memory_timer = gr.Timer(2)
    memory_timer.tick(_memory_readout, outputs=[memory])


if __name__ == "__main__":
    demo.queue().launch()
