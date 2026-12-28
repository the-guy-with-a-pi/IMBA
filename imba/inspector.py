"""Spawn-isolated model activation inspection."""

from __future__ import annotations

import json
import multiprocessing
import queue
import os
from pathlib import Path
from typing import Any, Dict, Optional


DIAGNOSTIC_PROMPTS = (
    "What is 17 plus 25? Answer briefly.",
    "Summarize in one sentence: Water freezes at zero degrees Celsius under standard pressure.",
    "Write a Python function signature that adds two integers.",
)


def _inspection_worker(
    model_path: str,
    output_path: str,
    plan: Dict[str, Any],
    result_queue: Any,
) -> None:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
            "bnb_4bit": torch.bfloat16,
        }[plan["precision"]]
        kwargs: Dict[str, Any] = {
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True,
            "device_map": plan["device_map"],
        }
        if plan.get("quantization") == "nf4":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, **kwargs
        )
        stats: Dict[str, Dict[str, float]] = {}
        hooks = []

        def capture(name: str):
            def hook(_module: Any, _inputs: Any, output: Any) -> None:
                tensor = output[0] if isinstance(output, (tuple, list)) else output
                if torch.is_tensor(tensor):
                    summary = tensor.detach().float()
                    stats[name] = {
                        "norm": float(torch.linalg.vector_norm(summary).cpu().item()),
                        "variance": float(summary.var(unbiased=False).cpu().item()),
                    }
                    del summary
            return hook

        for name, module in model.named_modules():
            if name and not any(True for _ in module.children()):
                hooks.append(module.register_forward_hook(capture(name)))
        for prompt in DIAGNOSTIC_PROMPTS:
            encoded = tokenizer(
                prompt, return_tensors="pt", truncation=True,
                max_length=int(plan.get("max_prompt_length", 512)),
            )
            device = next(model.parameters()).device
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.no_grad():
                model(**encoded)
            del encoded
        for hook in hooks:
            hook.remove()
        report = {"activation_stats": stats, "prompt_count": len(DIAGNOSTIC_PROMPTS)}
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        result_queue.put({"ok": True})
        del model
    except Exception as error:
        result_queue.put({"ok": False, "error": f"{type(error).__name__}: {error}"})


def run_activation_inspection(
    model_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    plan: Any,
    cancel_event: Optional[Any] = None,
) -> Dict[str, Any]:
    """Inspect activations in a spawned process so process exit reclaims GPU memory."""
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    plan_data = {
        "precision": plan.precision,
        "device_map": plan.device_map,
        "quantization": plan.quantization,
        "max_prompt_length": plan.max_prompt_length,
    }
    process = context.Process(
        target=_inspection_worker,
        args=(str(model_path), str(output_path), plan_data, result_queue),
    )
    process.start()
    try:
        while process.is_alive():
            if cancel_event is not None and cancel_event.is_set():
                process.terminate()
                process.join()
                raise InterruptedError("Activation inspection cancelled.")
            process.join(timeout=0.2)
        process.join()
        try:
            result = result_queue.get(timeout=2)
        except queue.Empty as error:
            raise RuntimeError(
                f"Inspection subprocess exited with code {process.exitcode} without a report."
            ) from error
        if not result.get("ok"):
            raise RuntimeError(f"Activation inspection failed: {result.get('error')}")
        with Path(output_path).open("r", encoding="utf-8") as report_file:
            return json.load(report_file)
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        result_queue.close()
