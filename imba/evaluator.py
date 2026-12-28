"""Deterministic smoke evaluation for local causal language models."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional


EVALUATION_PROMPTS = (
    "What is 19 + 23? Give the answer and one short calculation.",
    "If all tulips are flowers and this is a tulip, what is it?",
    "Follow this instruction: reply with exactly the word READY.",
    "A train leaves at 10:00 and arrives at 12:30. How long is the trip?",
    "Name two benefits of writing clear documentation.",
)


def _repetition_rate(text: str, n: int = 3) -> float:
    tokens = text.casefold().split()
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[index:index + n]) for index in range(len(tokens) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def evaluate_model(
    model_path: str,
    plan: Any,
    cancel_event: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Generate fixed smoke-test answers and report latency and repetition."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "Evaluation requires torch and transformers to be installed."
        ) from error

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "bnb_4bit": torch.bfloat16,
    }[plan.precision]
    kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
        "device_map": plan.device_map,
    }
    if plan.quantization == "nf4":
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
    device = next(model.parameters()).device
    results: List[Dict[str, Any]] = []
    for index, prompt in enumerate(EVALUATION_PROMPTS, start=1):
        if cancel_event is not None and cancel_event.is_set():
            del model
            raise InterruptedError("Evaluation cancelled.")
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=plan.max_prompt_length,
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        started = time.perf_counter()
        with torch.no_grad():
            output = model.generate(
                **inputs,
                do_sample=False,
                temperature=0.0,
                max_new_tokens=96,
                pad_token_id=tokenizer.eos_token_id,
            )
            prompt_tokens = inputs["input_ids"].shape[-1]
            generated = output[:, prompt_tokens:]
            text = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
            token_count = int(generated.shape[-1])
            latency = max(time.perf_counter() - started, 1e-9)
            perplexity = None
            if token_count:
                full_ids = output.to(device)
                loss = model(input_ids=full_ids, labels=full_ids).loss
                perplexity = float(torch.exp(loss.float()).cpu().item())
                del loss, full_ids
        repetition = _repetition_rate(text)
        coherence_status = (
            "pass"
            if text and token_count > 0 and repetition < 0.6
            and (perplexity is None or math.isfinite(perplexity))
            else "warning"
        )
        results.append({
            "test": index,
            "prompt": prompt,
            "response": text,
            "token_count": token_count,
            "latency_seconds": round(latency, 3),
            "tokens_per_second": round(token_count / latency, 2),
            "repetition_rate": round(repetition, 3),
            "perplexity": round(perplexity, 3) if perplexity is not None else None,
            "coherence_status": coherence_status,
            "status": coherence_status,
        })
        del inputs, output
    del model
    return results
