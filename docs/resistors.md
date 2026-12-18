# Resistor network synthesis with Qwen3.5-4B

## Zero-shot benchmark

Run from the repository root with the pinned Qwen checkpoint cached locally
and one BF16 CUDA GPU. Choose a fresh output directory for each run.

```bash
HF_HUB_OFFLINE=1 uv run --no-sync python -m picoformer.resistors_grpo --output-dir outputs/resistors/zero-shot
uv run --no-sync python -m picoformer.resistors_grpo --rescore outputs/resistors/zero-shot/before.jsonl
```

The first command saves the configuration, decoded final answers and metrics.
The second regenerates the seeded problems on CPU and checks the answers
again. The [configuration](../config/resistors.yaml) pins the model revision
and seed. Use `--thinking-budget N` to change the reasoning limit.

Each problem offers three distinct values drawn from 100, 150, 220, 330, 470
and 680 ohms, their multiples by 10 and 100, and 100000 ohms. The generator
samples components with replacement and repeatedly combines two random
subnetworks in series or parallel with equal probability. It keeps only
the equivalent resistance as a reduced fraction or integer.

The benchmark reserves 128 distinct sets of available values. It includes
32 targets per minimum component count from two through five, half integer
and half noninteger in each group. To certify a minimum of *n*, the generator
builds a network with *n* leaves and rules out every smaller network by
enumerating attainable resistances for all smaller binary splits. A connection
with more than two branches can always be folded into binary connections.
The model sees only the available values, target and task instructions.

The model gets one greedy attempt, without demonstrations, retries or tools.
At the 4096-token thinking limit, the evaluator closes the thinking block
and allows 192 more tokens to answer. The checker accepts a single available
integer or a nested expression using `series` and `parallel` with at least two
arguments each. For instance, `series(1000, parallel(100, 100))` uses three
resistors and gives 1050 ohms. The default safety limit is 16 components.
Exactness uses rational equality. An optimal answer is exact and uses the
minimum number of components. Invalid answers count as failures in every
success rate. Median relative error is calculated over valid networks only.

## Measured baseline

On the December 18, 2026 run with seed 2026, the unadapted Qwen3.5-4B
checkpoint solved **78 of 128 (60.9%)**. Every exact answer used the minimum
number of components. CPU rescoring reproduced the counts.

| Minimum components | Problems | Valid | Within 1% | Exact and minimal |
| --- | ---: | ---: | ---: | ---: |
| 2 | 32 | 32 | 32 | 32 |
| 3 | 32 | 25 | 22 | 22 |
| 4 | 32 | 21 | 14 | 13 |
| 5 | 32 | 22 | 11 | 11 |
| Total | 128 | 100 | 79 | 78 |

The model solved 49/64 integer and 29/64 fractional targets. The clearest
gap was on problems where every minimal solution needs both series and
parallel connections. It solved 13/55 (23.6%) of those and 65/73 (89.0%)
where a pure series or pure parallel network could be optimal. This split
comes from checking all minimum-length multisets for a matching sum or
reciprocal sum, independently of the sampled network. Problem size and
target type also differ between these groups.

The model reached the thinking limit on 116/128 attempts, including all
96 problems needing at least three components. These results measure a
fixed inference budget. Longer reasoning could change them. The balanced
benchmark weights each size equally and does not estimate accuracy on a
particular real-world mix of circuits. The main opportunity for GRPO is
finding exact mixed networks and returning valid expressions. This run
provides little evidence of a separate problem with component efficiency.

## GRPO training

Use `--train` for a paired experiment. The default command above only evaluates
the base model. The first command below is a short integration check. The
second runs the configured 128 steps.

```bash
export HF_HUB_OFFLINE=1
uv run --no-sync python -m picoformer.resistors_grpo --train --max-steps 1 --eval-per-size 2 --thinking-budget 512 --output-dir outputs/resistors/smoke
uv run --no-sync python -m picoformer.resistors_grpo --train --output-dir outputs/resistors/grpo
uv run --no-sync python -m picoformer.resistors_grpo --rescore outputs/resistors/grpo/after.jsonl
```

The generator reserves the evaluation sets first, then draws 2048 unique
training prompts from the remaining value sets. Each target comes from a
random network of two to five components. The trainer receives only the
available values and target. The output may use any number of components
from one through the configured limit, even if the generator used fewer.

For relative error `e = abs(R - target) / target` and component count `n`,
a valid network earns `1 / (1 + e)`. An exact solution earns an additional
`1 + 0.5 / n`. This keeps all exact solutions above all approximations and
rewards smaller exact networks. Malformed expressions, unavailable values
and networks exceeding the limit receive −1. The scorer uses only the
expression after the thinking block and never executes model output.

The single-GPU recipe trains a rank-16 LoRA adapter with four sampled
completions per prompt and four prompts per optimizer step. Training
allows 512 thinking tokens and masks forced closing tokens from the loss.
Evaluation uses the same held-out prompts and decoding settings before
and after training. The run saves the training inputs, logs, adapter and
both sets of final answers and metrics. Compare runs with the same seed,
evaluation set size and thinking budget.
