"""Bounded synthetic teaching lab mirrored in the published marimo notebook."""

from __future__ import annotations

import json
import time

import torch


def simulate_alignment_lab(
    alignment_values=(0.0, 0.25, 0.5, 0.75, 0.9),
    draft_lengths=(3, 5, 10, 20),
    seed=260708690,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trials = 50_000 if device.type == "cuda" else 10_000
    generator = torch.Generator(device=device).manual_seed(seed)
    vocab = 1_024
    p = torch.softmax(torch.randn(vocab, generator=generator, device=device), 0)
    unrelated = torch.softmax(
        torch.randn(vocab, generator=generator, device=device), 0
    )
    rows = []
    for alignment in alignment_values:
        q = alignment * p + (1 - alignment) * unrelated
        for n_draft in draft_lengths:
            ids = torch.multinomial(
                q, trials * n_draft, replacement=True, generator=generator
            ).reshape(trials, n_draft)
            accept_probability = torch.clamp(p[ids] / q[ids], max=1)
            accepted = torch.rand(
                (trials, n_draft), generator=generator, device=device
            ) < accept_probability
            accepted_prefix = torch.cumprod(accepted.to(torch.int32), dim=1)
            rows.append(
                {
                    "alignment": alignment,
                    "draft_length": n_draft,
                    "mean_accepted": round(
                        float(accepted_prefix.sum(1).float().mean()), 4
                    ),
                }
            )
    return device, trials, rows


def main():
    started = time.perf_counter()
    device, trials, rows = simulate_alignment_lab()
    elapsed = time.perf_counter() - started
    payload = {
        "label": "SYNTHETIC TOY LAB — NOT REPRODUCTION EVIDENCE",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "trials_per_cell": trials,
        "vocabulary": 1024,
        "elapsed_seconds": round(elapsed, 3),
        "rows": rows,
        "seed": 260708690,
    }
    print("ORX_TOY_LAB_JSON=" + json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
