# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "marimo>=0.15.0",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2",
# ]
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # How long should a speculative draft be?

    **Question.** Relaxed speculative decoding accepts more draft tokens—but
    is relaxation the first knob we should turn? This tutorial examines one
    illustrative claim from [*A Practical Investigation of Training-free
    Relaxed Speculative Decoding*](https://arxiv.org/abs/2607.08690):
    **short drafts leave little acceptance headroom, so tune strict draft
    length before paying the evaluation cost of relaxation.**

    A small, externally run reproduction is frozen into this notebook. You
    can explore the deployment model immediately; no model download or
    expensive computation is needed to see the result.
    """)
    return


@app.cell
def _():
    import numpy as np
    import pandas as pd
    from matplotlib import pyplot as plt

    return pd, plt


@app.cell
def _(pd):
    PAPER = {
        "strict": [2.14, 3.05, 4.32, 5.25],
        "CACTUS α=0.25": [2.37, 3.52, 5.42, 7.15],
    }
    REPRO = {
        "strict": [1.7289, 2.2242, 2.8840, 3.1312],
        "CACTUS α=0.10": [2.3748, 3.3298, 5.1283, 6.5063],
        "CACTUS α=0.25": [2.5584, 3.7239, 6.1886, 8.6714],
        "CACTUS α=1.00": [2.8070, 4.3153, 7.9012, 13.0260],
    }
    DRAFT_LENGTHS = [3, 5, 10, 20]
    paper_table = pd.DataFrame(PAPER, index=DRAFT_LENGTHS).rename_axis("draft length")
    repro_table = pd.DataFrame(REPRO, index=DRAFT_LENGTHS).rename_axis("draft length")
    return DRAFT_LENGTHS, PAPER, REPRO, paper_table, repro_table


@app.cell
def _(mo, paper_table):
    mo.vstack(
        [
            mo.md(
                r"""
                ## 1. The paper result

                Table 3 measures the mean number of accepted draft tokens on
                AIME 2024 with a Qwen3-0.6B drafter and Qwen3-32B verifier. Each
                condition uses 1,440 model queries. The key comparison is not
                merely that CACTUS accepts more—it is that the **available gain
                grows from 0.23 token at $N=3$ to 1.90 tokens at $N=20$**.
                """
            ),
            mo.ui.table(paper_table.reset_index(), selection=None),
            mo.md(
                r"""
                Strict speculative decoding preserves the verifier distribution.
                CACTUS changes the target distribution by boosting the proposed
                token under a divergence budget $\alpha$, increasing acceptance
                but giving up that lossless guarantee.
                """
            ),
        ]
    )
    return


@app.cell
def _(mo, repro_table):
    mo.vstack(
        [
            mo.md(
                r"""
                ## 2. Reproduction result — partially reproduced

                We ran a deliberately downscaled analogue on one **NVIDIA RTX
                PRO 6000 Blackwell**. A Qwen2.5-0.5B drafter proposed 20 tokens
                for each of 24 fixed prompt contexts; a Qwen2.5-1.5B verifier
                scored them. For every condition, 512 Monte Carlo rejection
                chains estimated the accepted prefix.

                At $\alpha=0.25$, the relaxation gain grows from **0.83 token at
                $N=3$** to **5.54 tokens at $N=20$**. The direction and mechanism
                match the paper, but the absolute values are not like-for-like.
                """
            ),
            mo.callout(
                mo.md(
                    "**Verdict: partially reproduced.** The acceptance-headroom "
                    "pattern holds; full AIME generation, task accuracy, response "
                    "length, and Qwen3-32B were not reproduced."
                ),
                kind="success",
            ),
            mo.ui.table(repro_table.reset_index(), selection=None),
        ]
    )
    return


@app.cell
def _(DRAFT_LENGTHS, PAPER, REPRO, mo, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    _axes[0].plot(DRAFT_LENGTHS, PAPER["strict"], "o-", label="paper: strict")
    _axes[0].plot(
        DRAFT_LENGTHS, PAPER["CACTUS α=0.25"], "o-", label="paper: CACTUS .25"
    )
    _axes[0].plot(DRAFT_LENGTHS, REPRO["strict"], "s--", label="repro: strict")
    _axes[0].plot(
        DRAFT_LENGTHS,
        REPRO["CACTUS α=0.25"],
        "s--",
        label="repro: CACTUS .25",
    )
    _axes[0].set(xlabel="maximum draft length N", ylabel="mean accepted tokens")
    _axes[0].legend(fontsize=8)
    _axes[0].grid(alpha=0.25)

    _paper_gain = [b - a for a, b in zip(PAPER["strict"], PAPER["CACTUS α=0.25"])]
    _repro_gain = [b - a for a, b in zip(REPRO["strict"], REPRO["CACTUS α=0.25"])]
    _axes[1].plot(DRAFT_LENGTHS, _paper_gain, "o-", label="paper gain")
    _axes[1].plot(DRAFT_LENGTHS, _repro_gain, "s--", label="reproduction gain")
    _axes[1].set(
        xlabel="maximum draft length N",
        ylabel="extra accepted tokens from CACTUS α=.25",
    )
    _axes[1].legend(fontsize=8)
    _axes[1].grid(alpha=0.25)
    mo.vstack(
        [
            mo.md(
                r"""
                ## 3. Visual explanation

                **Left:** accepted prefix length rises with the maximum draft.
                **Right:** relaxation's gain is small when the draft itself is
                short, then widens as longer drafts expose more rejected positions.
                Solid circles are paper evidence; dashed squares are this
                reproduction. Different vertical scales reflect the model and
                evaluation substitutions.
                """
            ),
            _fig,
        ]
    )
    return


@app.cell
def _(REPRO, mo):
    cost_slider = mo.ui.slider(
        start=0.02,
        stop=0.50,
        step=0.01,
        value=0.20,
        label="relative drafter cost c_rel",
        show_value=True,
    )
    method_selector = mo.ui.dropdown(
        options=list(REPRO), value="strict", label="acceptance curve"
    )
    mo.md(
        f"""
        ### Deployment explorer

        {cost_slider} &nbsp; {method_selector}

        The paper's simplified proxy is
        $S \approx (\bar{{l}}_{{accept}}+1)/(1+N c_{{rel}})$.
        Lower drafter cost can make longer drafts worthwhile; high cost penalizes
        every proposed token.
        """
    )
    return cost_slider, method_selector


@app.cell
def _(DRAFT_LENGTHS, REPRO, cost_slider, method_selector, mo, pd, plt):
    _accepted = REPRO[method_selector.value]
    _speed = [
        (span + 1) / (1 + n * cost_slider.value)
        for n, span in zip(DRAFT_LENGTHS, _accepted)
    ]
    _best_index = max(range(len(_speed)), key=_speed.__getitem__)
    _deployment = pd.DataFrame(
        {
            "draft length": DRAFT_LENGTHS,
            "mean accepted": _accepted,
            "proxy speed-up": [round(value, 3) for value in _speed],
        }
    )
    _fig, _ax = plt.subplots(figsize=(7.5, 3.4), constrained_layout=True)
    _ax.plot(DRAFT_LENGTHS, _speed, "o-", color="#6d28d9")
    _ax.scatter(
        [DRAFT_LENGTHS[_best_index]], [_speed[_best_index]], s=110, color="#16a34a"
    )
    _ax.axhline(1, color="black", linewidth=1, alpha=0.45)
    _ax.set(xlabel="draft length N", ylabel="modeled speed-up vs AR")
    _ax.grid(alpha=0.25)
    mo.vstack(
        [
            mo.callout(
                mo.md(
                    f"For **{method_selector.value}** at $c_{{rel}}="
                    f"{cost_slider.value:.2f}$, the best tested draft length is "
                    f"**N={DRAFT_LENGTHS[_best_index]}** (proxy "
                    f"**{_speed[_best_index]:.2f}×**)."
                ),
                kind="info",
            ),
            mo.hstack([_fig, mo.ui.table(_deployment, selection=None)]),
        ]
    )
    return


@app.cell
def _(DRAFT_LENGTHS, REPRO, mo, pd):
    _control = [1.6492, 2.1078, 2.7204, 3.0382]
    _robustness = pd.DataFrame(
        {
            "draft length": DRAFT_LENGTHS,
            "strict": REPRO["strict"],
            "shuffled-context control": _control,
            "CACTUS α=.10": REPRO["CACTUS α=0.10"],
            "CACTUS α=.25": REPRO["CACTUS α=0.25"],
            "CACTUS α=1": REPRO["CACTUS α=1.00"],
        }
    )
    mo.vstack(
        [
            mo.md(
                r"""
                ## 4. Robustness and interpretation

                The fixed-seed sweep is monotone in the CACTUS divergence budget:
                more relaxation accepts longer prefixes. A negative control rolls
                verifier scores across unrelated prompt contexts and slightly
                lowers strict acceptance. Its modest size warns that this tiny
                setup is dominated by generic short-range token agreement.

                This interpretation would be falsified if, across representative
                prompts and seeds, longer drafts did **not** increase the gap
                between strict and relaxed accepted spans—or if the apparent gain
                vanished once response length and task quality were included.
                """
            ),
            mo.ui.table(_robustness, selection=None),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Limitations and provenance

    | Experiment | Code and contents | Verdict | Compute |
    |---|---|---|---|
    | Strict reference | [Strict sweep code](https://github.com/rehaanahmad2013/relaxed-spec-dec-repro-84765f1d/tree/orx/strict-sweep-k8s-launcher-fix) — runner, fixed config, K8s manifest, rejection estimator | completed reference | 1× RTX PRO 6000; 11.717 measured seconds |
    | Confirmatory CACTUS sweep | [Confirmatory reproduction code](https://github.com/rehaanahmad2013/relaxed-spec-dec-repro-84765f1d/tree/orx/cactus-acceptance-headroom-sweep) — same runner/config plus α sweep, manifest, evaluation method | **partially reproduced** | 1× RTX PRO 6000; 10.322 measured seconds |
    | Synthetic teaching lab | [GPU-lab validation code](https://github.com/rehaanahmad2013/relaxed-spec-dec-repro-84765f1d/tree/orx/molab-toy-gpu-lab-validation) — bounded simulator and CPU fallback | validated; not evidence | 1× RTX PRO 6000; 0.353-second kernel |

    The formal runs used 0.00612 measured GPU-hours in total (strict +
    CACTUS). The user's Kubernetes billing rate was not exposed, so a dollar
    cost cannot be stated honestly. Raw internal references are
    `83b932b9-…` (strict), `713f6b7b-…` (CACTUS), and `bbb5aede-…` (toy lab).

    **Substitutions.** Qwen2.5 0.5B→1.5B replaces Qwen3 0.6B→32B; 24
    hand-written prompts replace AIME24; one scored draft round replaces full
    generation; Monte Carlo acceptance replaces 1,440 task-scored generations
    per condition. We therefore do not claim reproduced accuracy, latency,
    response-length behavior, or lossless output distributions. A full-scale
    reproduction still needs the paper models, complete AIME sampling grid,
    task scoring, response-length adjustment, and comparable H100/B200
    profiling.
    """)
    return


@app.cell
def _(mo):
    alignment_slider = mo.ui.slider(
        start=0.0,
        stop=0.95,
        step=0.05,
        value=0.75,
        label="synthetic drafter alignment",
        show_value=True,
    )
    gpu_run = mo.ui.run_button(label="Run bounded toy experiment")
    mo.vstack(
        [
            mo.md(
                r"""
                ## 6. Optional interactive GPU lab

                **Synthetic toy—never reproduction evidence.** We blend an
                unrelated 1,024-token distribution toward a target distribution,
                then simulate strict rejection. Higher alignment should accept
                longer prefixes, making longer drafts useful. The computation is
                gated by the button, detects CUDA, uses 50,000 trials on GPU or
                10,000 on CPU, performs no downloads, and typically takes under a
                second on the attached molab RTX PRO 6000.
                """
            ),
            alignment_slider,
            gpu_run,
        ]
    )
    return alignment_slider, gpu_run


@app.cell
def _(alignment_slider, gpu_run, mo, pd, plt):
    mo.stop(
        gpu_run.value == 0,
        mo.callout(
            mo.md("Press **Run bounded toy experiment** when you are ready."),
            kind="neutral",
        ),
    )
    import time as _time
    import torch as _torch

    _started = _time.perf_counter()
    _device = _torch.device("cuda" if _torch.cuda.is_available() else "cpu")
    _trials = 50_000 if _device.type == "cuda" else 10_000
    _generator = _torch.Generator(device=_device).manual_seed(260708690)
    _vocab = 1_024
    _p = _torch.softmax(
        _torch.randn(_vocab, generator=_generator, device=_device), 0
    )
    _unrelated = _torch.softmax(
        _torch.randn(_vocab, generator=_generator, device=_device), 0
    )
    _q = alignment_slider.value * _p + (1 - alignment_slider.value) * _unrelated
    _toy_rows = []
    for _n in (3, 5, 10, 20):
        _ids = _torch.multinomial(
            _q, _trials * _n, replacement=True, generator=_generator
        ).reshape(_trials, _n)
        _accept_probability = _torch.clamp(_p[_ids] / _q[_ids], max=1)
        _accepted = _torch.rand(
            (_trials, _n), generator=_generator, device=_device
        ) < _accept_probability
        _prefix = _torch.cumprod(_accepted.to(_torch.int32), dim=1)
        _toy_rows.append(
            {"draft length": _n, "mean accepted": float(_prefix.sum(1).float().mean())}
        )
    _elapsed = _time.perf_counter() - _started
    _toy_frame = pd.DataFrame(_toy_rows)
    _fig, _ax = plt.subplots(figsize=(7, 3.2), constrained_layout=True)
    _ax.bar(
        _toy_frame["draft length"].astype(str),
        _toy_frame["mean accepted"],
        color="#0ea5e9",
    )
    _ax.set(xlabel="maximum draft length N", ylabel="mean accepted prefix")
    _ax.grid(axis="y", alpha=0.25)
    _device_name = (
        _torch.cuda.get_device_name(0) if _device.type == "cuda" else "CPU fallback"
    )
    mo.vstack(
        [
            mo.callout(
                mo.md(
                    f"Ran **{_trials:,} trials per draft length** on "
                    f"**{_device_name}** in **{_elapsed:.3f}s**."
                ),
                kind="success",
            ),
            _fig,
            mo.ui.table(_toy_frame.round(4), selection=None),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
