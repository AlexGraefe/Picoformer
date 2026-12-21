# Resistor network synthesis with Qwen3.5-4B

Can a local language model design a small circuit that meets an exact resistance target? The [experiment report](resistors-report.md) compares a three-stage GRPO run with the unadapted model and a previous nine-stage run. All three use a 512-token thinking budget. The model generates one expression per problem, without tools, demonstrations, retries or candidate selection.

At 512 tokens, the three stages solved **69, 76 and 83 of 128** problems. The unadapted model solved 39 and the previous winner solved 92. At 1,024 and 4,096 tokens, the final three-stage adapter solved 87 and 92 problems, while the nine-stage adapter solved 97 and 98. The [full breakdown](resistors-report.md#does-the-trained-policy-benefit-from-more-thinking-time) separates those larger inference budgets from the primary comparison.

To check the published results directly from [the saved answers](resistors-results/), run these CPU-only commands.

```bash
uv run --no-sync python -m picoformer.resistors_grpo --rescore docs/resistors-results/complex.jsonl
uv run --no-sync python -m picoformer.resistors_grpo --rescore docs/resistors-results/horizon-4096/final.jsonl
```

## Run locally

Run from the repository root with the pinned Qwen checkpoint cached locally and a single BF16 CUDA GPU. The training command uses GPU 0 and samples device statistics with `nvidia-smi`. Each command that generates new results requires a fresh directory. The CPU scorer only needs the answer file and its adjacent `config.yaml`.

The local training environment differed from the project-wide `uv.lock`. For a fresh Linux environment, use the [measured package versions](resistors-results/requirements.txt) and a new path. Keep `UV_PROJECT_ENVIRONMENT` set in the shell that runs the commands. Add `--offline` to the setup commands if all packages are cached.

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-resistors"
uv venv --python 3.14.5 "$UV_PROJECT_ENVIRONMENT"
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" -r docs/resistors-results/requirements.txt
```

```bash
export HF_HUB_OFFLINE=1

# Zero-shot benchmark at the same 512-token budget
uv run --no-sync python -m picoformer.resistors_grpo --config config/resistors_512.yaml \
  --output-dir outputs/resistors/new-baseline

# Full curriculum, including preflight, three evaluations and CPU rescoring
uv run --no-sync python -m picoformer.resistors_replay --output-dir outputs/resistors/reproduction

# Standalone greedy evaluation of a saved adapter
uv run --no-sync python -m picoformer.resistors_grpo --config config/resistors_512.yaml \
  --adapter outputs/resistors/reproduction/complex/adapter --output-dir outputs/resistors/new-evaluation

# Recheck saved answers without loading model weights
uv run --no-sync python -m picoformer.resistors_grpo --rescore outputs/resistors/new-baseline/before.jsonl
uv run --no-sync python -m picoformer.resistors_grpo --rescore outputs/resistors/reproduction/complex/after.jsonl

# CPU tests for the task, training helpers and decoding
uv run --no-sync python -m unittest tests.test_resistors tests.test_countdown tests.test_countdown_evaluate tests.test_countdown_four
```

The standalone evaluations illustrate separate workflows. The curriculum command needs neither one. It performs one evaluation per stage and never trains from the historical adapters.

## What counts as a solution

Each problem offers three distinct values drawn from 100, 150, 220, 330, 470 and 680 Ω, their multiples by 10 and 100, and 100000 Ω. The generator samples with replacement and repeatedly combines two random subnetworks in series or parallel. The prompt contains the three available values, target and task instructions. The model may reuse any value up to a total of 16 components.

For example, `series(1000,parallel(100,100))` gives 1050 Ω using three components. The [checker](../picoformer/resistors.py) parses a single available integer or nested `series` and `parallel` calls with at least two arguments. It operates on rational numbers and never executes model output. An **optimal** prediction is exact and uses the verified minimum number of components. An invalid expression fails every accuracy measure.

The generator witnesses a solution of size *n*. To certify minimality, it builds the sets of attainable resistances for all smaller binary splits. Connections with more branches can be folded into binary connections. A target is **mixed** if no multiset of *n* allowed components achieves it through a pure sum or reciprocal sum. A target with any pure optimum is **unmixed**, even when a mixed optimum also exists. These checks happen in the data generator and scorer. The model receives no minimum, topology label, multiset or worked solution.

Validation uses the original seed 2026 and 128 distinct sets of available values. Each minimum size from two to five has 16 integer and 16 fractional targets. The evaluator preserves the original greedy decoding procedure, including the forced thinking closure at 512 tokens and 192-token answer allowance. It saves final answers and token counts without reasoning traces.

## Training recipe

The [curriculum configuration](../config/resistors_curriculum.yaml) defines all stages. The [runner](../picoformer/resistors_replay.py) derives the number of prompts from each stage's step budget and batch size. It reserves all 128 validation triples, generates all stages before training and rejects repeated (values, target) pairs across the run. It rounds cumulative proportions to whole prompts and shuffles the strata with a separate seed per stage.

| Stage | Steps | Prompts | Shares for 2 / 3 / 4 / 5 (%) | Mixed among 3–5 | Fractional | Peak LR | Seed |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Fundamentals | 600 | 6,000 | 40 / 45 / 10 / 5 | 50% | 50% | 5e-5 | 8101 |
| Composition | 1,000 | 10,000 | 10 / 30 / 35 / 25 | 70% | 60% | 4e-5 | 8102 |
| Complex | 1,500 | 15,000 | 5 / 10 / 30 / 55 | 85% | 70% | 3e-5 | 8103 |

The initial policy is the pretrained Qwen model. Each subsequent stage loads the preceding LoRA weights, starts a new AdamW optimizer, warms up over 5% of the stage and follows cosine decay. The rank-16 adapter has alpha 32 and targets `q_proj`, `v_proj`, `in_proj_qkv` and `out_proj`. Each update uses 10 prompts with four sampled completions each, temperature 1.1, group reward normalization and KL weight 0.005. The [training code](../picoformer/countdown_grpo.py) masks externally inserted delimiters in the loss.

All three stages use the same reward. Invalid outputs earn −0.25, exact nonminimal answers earn 1.5, and all exact minimum-size answers earn 2.0. Other valid expressions earn
`0.4 × (0.65 P + 0.25 C + 0.10 N)`. Here *P* is −log₁₀(relative error) divided by six and clipped to [0, 1], *C* is multiset F1 overlap with the sampled components, and *N* indicates a minimum-size prediction. No reasoning-length bonus is used. See [the report](resistors-report.md) for the objective and analysis.

## Continuing the nine-stage adapter at 1,024 tokens

Two independent GRPO runs started from `outputs/resistors/precision512/adapter`. Both allowed 1,024 thinking tokens during training and greedy evaluation, plus the same 192-token answer allowance. Each update sampled four completions on each of eight prompts. The 576 new prompts excluded the 128 validation triples and every problem prepared for the nine stages.

The [48-step run](../config/resistors_1024.yaml) kept the final stage's partial reward and used a peak learning rate of 1.5e-5. The [24-step run](../config/resistors_1024_exact.yaml) gave no partial credit for near misses, reduced the peak rate to 8e-6 and increased the share of single-operation problems. Each run started a fresh optimizer.

| Adapter at 1,024 tokens | Validation optimal by step | Selected step | New targets optimal |
| --- | --- | ---: | ---: |
| Original nine-stage | 97/128 | — | 90/128 |
| Partial reward | 95, 93, 93 of 128 at steps 16, 32, 48 | 16 | 88/128 |
| No partial credit | 97, 96 of 128 at steps 12, 24 | 12 | 93/128 |

Each run's highest validation score determined which checkpoint to check on 128 new targets. With seed 20261221, we resampled each target on its original held-out resistor triple while matching minimum size, integer or fractional target type and mixed-connection requirement. Step 12 tied the original on validation, gaining two four-resistor solves and losing two five-resistor solves. On the new targets it gained five solves and lost two. This small difference on reused triples leaves the generalization gain uncertain.

The local adapter at `outputs/resistors/nine-stage/selected1024/adapter` contains the step-12 weights. Its adjacent `config.yaml` selects that adapter for evaluation. The [five validation answer files](resistors-results/continuation-1024/) can be rescored on CPU.

```bash
uv run --no-sync python -m picoformer.resistors_grpo --rescore docs/resistors-results/continuation-1024/exact-12.jsonl
HF_HUB_OFFLINE=1 uv run --no-sync python -m picoformer.resistors_grpo \
  --config outputs/resistors/nine-stage/selected1024/config.yaml --output-dir outputs/resistors/check-selected1024
```

To repeat the runs with the local parent and saved inputs, choose fresh output directories. The CLI flag `--thinking-budget` changes evaluation only. The YAML files set both budgets.

```bash
export HF_HUB_OFFLINE=1
root=outputs/resistors/nine-stage
uv run --no-sync python -m picoformer.resistors_grpo --train --skip-baseline \
  --config config/resistors_1024.yaml --training-rows "$root/continuation-inputs.json" \
  --output-dir "$root/repeat-continue1024"
uv run --no-sync python -m picoformer.resistors_grpo --train --skip-baseline \
  --config config/resistors_1024_exact.yaml --training-rows "$root/exact-inputs.json" \
  --output-dir "$root/repeat-exact1024"
```

## Artifacts

The run root holds `validation.json`, resolved per-stage YAML files, precomputed input JSON files, console logs and GPU CSV samples. Each stage directory contains its effective `config.yaml`, `training_rows.json`, group statistics in `rollouts.jsonl`, full optimizer logs in `training.json`, timing and package versions in `runtime.json`, recovery checkpoints every 100 steps and the final `adapter/`. The greedy answers are in `after.jsonl`. The runner checks `after.json` against a fresh CPU rescore saved in `rescored.json`.

The historical [base configuration](../config/resistors_512.yaml) and [nine-stage overrides](../config/resistors_512_stages.yaml) remain available for provenance. The original [4096-token configuration](../config/resistors.yaml) produced 78/128 optimal zero-shot solutions on December 18, 2026. Its longer budget makes that result unsuitable as the baseline for this comparison.
