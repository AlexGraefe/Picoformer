# Continuing Qwen3.5-4B on four-number Countdown

This experiment starts from the local 10,000-step thinking adapter in
`outputs/countdown/4b-thinking-20261216-175836`. It needs that run's
`adapter/`, `config.yaml` and `problems.json` plus the cached model revision.
The [continuation config](../config/countdown_4b_continue.yaml) overrides
the saved configuration. Set `source` there if the run has moved.

The continuation uses 5,259 existing training puzzles with four operands
in 1–20. It checks for overlapping multisets with the original 256 held-out
four-number puzzles. Scoring uses one greedy response per puzzle, the same
prompt and the exact arithmetic checker. The model generates the reasoning
and answer without a solver or retries. The threshold is 205/256.

## Training

The rank-16 LoRA weights carry over. AdamW starts fresh with a peak learning
rate of 8e-6 and cosine decay over 32 GRPO steps. Each step samples four
responses for each of eight puzzles at temperature 0.9. The original rewards
remain 1 for an exact solution, 0.1 for any other valid expression and 0 for
invalid replies. The previous run logged very large KL estimates, so this
short continuation uses no KL penalty.

Training allows 512 thinking tokens. If reasoning reaches the limit, the
trainer inserts the thinking delimiter. Those injected tokens remain visible
to the model but contribute no policy gradient. Evaluation allows 4,096
thinking tokens, with 48 additional tokens for answering at the cutoff.

## Reproduction

Run from the repository root on one BF16 GPU with the locked environment.
Choose fresh output directories to preserve previous runs.

```bash
export HF_HUB_OFFLINE=1
uv run --no-sync python -m picoformer.countdown_four --output-dir outputs/countdown/repeat
uv run --no-sync python -m picoformer.countdown_four --rescore outputs/countdown/repeat/after.jsonl
```

Use `--max-steps N` for shorter training ablations. To evaluate an existing adapter, add `--eval-only` and optionally
`--adapter PATH`. The default adapter is the original 10,000-step LoRA.
Use `--budget N` to override the evaluation thinking limit. Each run saves
the effective configuration, raw generations and scores. The CPU rescorer
recreates the seeded evaluation problems, checks order and count, and scores
the expression after the first closing thinking tag in the raw text.

## Results

| Adapter | Thinking limit | Solved | Accuracy |
| --- | ---: | ---: | ---: |
| Original 10,000 steps | 128 | 101/256 | 39.5% |
| Original 10,000 steps | 1,024 | 186/256 | 72.7% |
| 32 additional steps | 4,096 | 199/256 | 77.7% |
| 32 plus 160 additional steps | 4,096 | 212/256 | 82.8% |

The final extension restarts AdamW from the pilot's LoRA weights. It changes
the training seed to 2027 and the peak learning rate to 1.5e-5. The split
seed remains 2026. To reproduce it after the pilot above, run

```bash
uv run --no-sync python -m picoformer.countdown_four \
  --adapter outputs/countdown/repeat/adapter --train-seed 2027 \
  --learning-rate 1.5e-5 --max-steps 160 --output-dir outputs/countdown/repeat-extend
uv run --no-sync python -m picoformer.countdown_four --rescore outputs/countdown/repeat-extend/after.jsonl
```

The saved final adapter is in `outputs/countdown/4b-extend/adapter`.
CPU rescoring of `outputs/countdown/4b-extend/after.jsonl` confirmed 252 valid
answers and 212 exact solutions. At the same 4,096-token limit the extension
gained 29 solves and lost 16 relative to the pilot, a net gain of 5.1
percentage points. Mean thinking length fell from 1,870 to 1,510 tokens.
The original adapter was evaluated with shorter limits, so the overall change
includes the effect of longer thinking. These results describe one fixed
evaluation set used for stopping.
