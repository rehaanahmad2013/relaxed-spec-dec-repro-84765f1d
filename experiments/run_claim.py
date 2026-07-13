"""Downscaled acceptance-headroom experiment for arXiv:2607.08690.

This intentionally measures one speculative round from many fixed prompt contexts.
It is an illustrative reproduction of Table 3's mechanism, not a task benchmark.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path


CONFIG_PATH = Path("experiments/claim_config.json")
CONFIG_PROBE = json.loads(CONFIG_PATH.read_text())
if CONFIG_PROBE.get("mode") == "toy_gpu_lab":
    import runpy

    runpy.run_path("experiments/toy_gpu_lab.py", run_name="__main__")
    raise SystemExit(0)


def ensure_runtime() -> None:
    missing = [
        name
        for name in ("torch", "transformers")
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--quiet",
                "transformers==4.53.2",
                "accelerate>=1.8",
                "sentencepiece",
            ]
        )


ensure_runtime()

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


PROMPTS = [
    "Explain why the sky appears blue during the day.",
    "Write a short proof that the square root of 2 is irrational.",
    "Give three practical ways to reduce household energy use.",
    "A train travels 120 km in 90 minutes. What is its average speed?",
    "Describe the difference between mitosis and meiosis.",
    "Implement binary search in Python and explain its complexity.",
    "What causes the seasons on Earth?",
    "Summarize the central idea of natural selection.",
    "If x + 7 = 19, solve for x and show each step.",
    "Explain how a hash table handles collisions.",
    "Write a polite email declining a meeting invitation.",
    "Compare renewable and non-renewable energy sources.",
    "Why does regularization help prevent overfitting?",
    "Calculate the area of a circle with radius 4.",
    "Describe how photosynthesis stores solar energy.",
    "Give pseudocode for breadth-first graph search.",
    "Explain the role of a control group in an experiment.",
    "Translate 'good morning' into French and Spanish.",
    "What is the difference between precision and recall?",
    "Write a two-sentence story about a lost compass.",
    "Explain why division by zero is undefined.",
    "List the main layers of Earth's atmosphere.",
    "How does compound interest differ from simple interest?",
    "Give an intuitive explanation of Bayes' theorem.",
]


def selected_probs(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """Return softmax probabilities for selected tokens without materializing probs."""
    log_norm = torch.logsumexp(logits.float(), dim=-1)
    chosen = logits.float().gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    return torch.exp(chosen - log_norm)


def accepted_prefix_means(
    p_selected: torch.Tensor,
    q_selected: torch.Tensor,
    draft_lengths: list[int],
    delta: float,
    repeats: int,
    seed: int,
) -> dict[str, float]:
    boost = torch.sqrt(2 * delta * p_selected * (1 - p_selected))
    relaxed = torch.clamp(p_selected + boost, 0, 1)
    accept_probability = torch.clamp(relaxed / q_selected.clamp_min(1e-12), 0, 1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    uniforms = torch.rand(
        (repeats, *accept_probability.shape), generator=generator
    )
    accepted = uniforms < accept_probability.cpu().unsqueeze(0)
    prefix = torch.cumprod(accepted.to(torch.int32), dim=-1)
    return {
        str(n): round(float(prefix[..., :n].sum(-1).float().mean()), 4)
        for n in draft_lengths
    }


def main() -> None:
    started = time.perf_counter()
    config = json.loads(CONFIG_PATH.read_text())
    if not torch.cuda.is_available():
        raise RuntimeError("This formal experiment requires a CUDA GPU.")

    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(config["drafter_model"])
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in PROMPTS
    ]
    encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    drafter = AutoModelForCausalLM.from_pretrained(
        config["drafter_model"], torch_dtype=dtype
    ).to(device).eval()
    verifier = AutoModelForCausalLM.from_pretrained(
        config["verifier_model"], torch_dtype=dtype
    ).to(device).eval()

    max_draft = max(config["draft_lengths"])
    with torch.inference_mode():
        generated = drafter.generate(
            **encoded,
            do_sample=True,
            max_new_tokens=max_draft,
            min_new_tokens=max_draft,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        draft_ids = generated.sequences[:, -max_draft:]
        q_logits = torch.stack(generated.scores, dim=1)
        q_selected = selected_probs(q_logits, draft_ids)

        full_attention = torch.ones_like(generated.sequences, device=device)
        target_logits = verifier(
            input_ids=generated.sequences,
            attention_mask=full_attention,
            use_cache=False,
        ).logits
        prompt_width = encoded.input_ids.shape[1]
        p_logits = target_logits[:, prompt_width - 1 : prompt_width - 1 + max_draft]
        p_selected = selected_probs(p_logits, draft_ids)

    results: dict[str, dict[str, float]] = {}
    for index, delta in enumerate(config["cactus_deltas"]):
        label = "strict" if delta == 0 else f"cactus_delta_{delta:g}"
        results[label] = accepted_prefix_means(
            p_selected,
            q_selected,
            config["draft_lengths"],
            delta,
            config["monte_carlo_repeats"],
            config["seed"] + index,
        )

    # Negative control: pair each draft with the next prompt's verifier scores.
    control = accepted_prefix_means(
        p_selected.roll(1, dims=0),
        q_selected,
        config["draft_lengths"],
        0.0,
        config["monte_carlo_repeats"],
        config["seed"],
    )
    strict = results["strict"]
    headroom = {
        str(n): round(n - strict[str(n)], 4) for n in config["draft_lengths"]
    }
    elapsed = time.perf_counter() - started
    payload = {
        "claim": "Short draft lengths limit acceptance headroom; tune strict N_draft first.",
        "scope": "one-round prompt-context acceptance simulation (not task accuracy)",
        "models": {
            "drafter": config["drafter_model"],
            "verifier": config["verifier_model"],
        },
        "sample_size": {
            "prompts": len(PROMPTS),
            "draft_tokens_per_prompt": max_draft,
            "monte_carlo_repeats": config["monte_carlo_repeats"],
        },
        "results_mean_accepted_tokens": results,
        "strict_acceptance_headroom": headroom,
        "negative_control_shuffled_context": control,
        "device": torch.cuda.get_device_name(0),
        "elapsed_seconds": round(elapsed, 3),
        "software": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "prompt_sha256": hashlib.sha256(
            json.dumps(PROMPTS, ensure_ascii=False).encode()
        ).hexdigest(),
        "seed": config["seed"],
    }
    print("\nRESULT TABLE (mean accepted draft tokens)")
    print("method\t" + "\t".join(f"N={n}" for n in config["draft_lengths"]))
    for method, row in results.items():
        print(method + "\t" + "\t".join(str(row[str(n)]) for n in config["draft_lengths"]))
    print("strict_headroom\t" + "\t".join(str(headroom[str(n)]) for n in config["draft_lengths"]))
    print("negative_control\t" + "\t".join(str(control[str(n)]) for n in config["draft_lengths"]))
    print("ORX_RESULT_JSON=" + json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
