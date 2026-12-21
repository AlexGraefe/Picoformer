# How far can 4B parameters go on exact circuit synthesis?

**One three-stage GRPO run · Qwen3.5-4B · RTX 5090 · December 20–21, 2026**

## Executive summary

At 512 thinking tokens, the three-stage policy found an exact, minimum-size circuit on **83 of 128 problems (64.8%)**. The pretrained model solved 39 (30.5%) and the best nine-stage policy solved 92 (71.9%). The simplified recipe gained **44 solves** over zero-shot and fell **nine solves** short of the previous result. It did not meet the equal-budget accuracy goal.

The gap is concentrated in mixed circuits. Both trained policies solved 64 of 73 problems admitting a pure series or pure parallel optimum. On the 55 requiring both operations, the new policy solved 19 and the previous one solved 28. The new policy came within 1% more often overall, yet many of those approximations failed exact rational equality.

**Stage 3 is both the final and best new checkpoint.** At 1,024 and 4,096 thinking tokens, it solved 87 and 92 problems. The previous nine-stage policy solved **97 and 98** at the same budgets. Both policies solved 8 of 25 mixed five-resistor problems at either longer budget. The nine-stage policy did best on that subset at 512 tokens, with 10 solves.

[Training recipe](resistors.md) · [Configuration](../config/resistors_curriculum.yaml) · [CPU-verifiable answers and curves](resistors-results/)

![Optimal validation accuracy for the base model, previous best and each new stage. Bar labels give solve counts.](resistors-results/validation.png)

Bar heights show percentages and labels give counts. All five policies in this figure have the same 512-token cap. The three difficult subsets overlap.

## What was measured

Each problem supplies three distinct resistor values and an integer or rational target in ohms. Values may be reused, with at most 16 components. The model returns one expression using the available integers, `series` and `parallel`. The [existing checker](../picoformer/resistors.py) evaluates every intermediate resistance as a fraction. The primary metric requires exact equality **and** the minimum possible number of resistors. All equivalent minimum-size circuits receive full credit.

A random circuit witnesses feasibility at size *n*. During dataset construction the generator rules out every smaller size by computing attainable resistances from all binary splits. A problem is mixed when no multiset of *n* allowed components achieves its target with a pure sum or reciprocal sum. This definition accounts for alternative optima. These computations supply labels to the environment. The model sees only the unchanged task prompt, values and target.

- Validation uses the original seed 2026, 128 distinct value triples and 32 problems per minimum size. Each size has 16 integer and 16 fractional targets. All 128 triples were excluded from training.
- Each evaluation uses two batches of 64, one greedy generation per problem, the original closing delimiter and a 192-token answer allowance. There are no tools, solution hints, retries for incorrect answers, voting or answer selection.
- CPU rescoring rebuilt the split in order and recomputed validity, exactness and optimality from answer text. The 1% threshold uses an inclusive rational comparison. Invalid outputs count as failures. Token counts and closure flags come from the decoder.
- The preflight generated 31,000 unique (available values, target) pairs before any optimizer step. Regeneration reproduced the saved inputs byte for byte. Rollout logs covered each prompt once with four samples. The historical winning trajectory's inputs also excluded the held-out triples.

### Historical comparison

CPU rescoring of the 19 completed historical 512-token training endpoints confirmed that `precision512` remained the strongest overall. The later `restart512` reached 91/128 and 8/25 on mixed fives. The unfinished `polish512` had no final predictions. Recovery checkpoints without saved evaluations were not ranked. The historical zero-shot comparison uses `base512`, since the older `zero-shot` directory uses 4,096 tokens.

The winning path was `kl512 → match512 → staged512 → harder512 → full512 → progress512 → exact512 → fractions512 → precision512`. Its [stage overrides](../config/resistors_512_stages.yaml) varied the reward, normalization, temperature, KL coefficient, batch size and curriculum. The three-stage recipe fixes these and changes the data distribution, step budget and peak learning rate.

## Curriculum and optimization

The design hypothesis was that easier circuits would supply an early signal for valid syntax and arithmetic, followed by practice on nested circuits and a final emphasis on mixed, fractional and five-component targets. Small circuits remain in every stage. This run measures the combined recipe and cannot isolate the contribution of any one choice.

| Stage | Optimizer steps | Prompts | Shares for 2 / 3 / 4 / 5 (%) | Mixed among sizes 3–5 | Fractional | Peak LR | Warmup steps | Seed |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 · Fundamentals | 600 | 6,000 | 40 / 45 / 10 / 5 | 1,800/3,600 | 50% | 5e-5 | 30 | 8101 |
| 2 · Composition | 1,000 | 10,000 | 10 / 30 / 35 / 25 | 6,300/9,000 | 60% | 4e-5 | 50 | 8102 |
| 3 · Complex | 1,500 | 15,000 | 5 / 10 / 30 / 55 | 12,112/14,250 | 70% | 3e-5 | 75 | 8103 |

The sampler uses shuffled, stratified quotas to realize the requested probabilities with fresh problems. The Stage 3 mixed quota of 12,112.5 rounded to 12,112 (84.996%). Size two is always unmixed. Across stages the plan used 2,325 of the 2,363 available fractional two-resistor problems. There were no training hyperparameter changes, restarts or additional training runs.

| Setting | Value |
| --- | --- |
| Base and revision | `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Policy | BF16, frozen base, 8,519,680 trainable LoRA parameters, rank 16, alpha 32 |
| Modules | `q_proj`, `v_proj`, `in_proj_qkv`, `out_proj` |
| Optimizer | Fused PyTorch AdamW, fresh per stage, 5% warmup then cosine decay |
| GRPO | Four samples per prompt, ten prompts per update, microbatch 4, ten accumulation steps |
| Sampling | Temperature 1.1, group normalization, KL coefficient 0.005, one update per rollout batch |
| Generation | 512 thinking tokens in every training stage, 192 answer tokens, forced delimiters masked |
| Environment | Python 3.14.5, PyTorch 2.15.0, TRL 1.18.2, Transformers 5.8.1, PEFT 0.20.0, Datasets 5.2.0, Accelerate 1.16.0 |

Stage 1 started at the pretrained policy with freshly initialized LoRA. Later stages loaded only the preceding adapter for optimization. Each process rebuilt its optimizer and scheduler. The KL reference is the base policy in Stage 1 and a frozen copy of the incoming adapter in subsequent stages. No supervised examples, reasoning traces, distillation or length bonuses were used.

### Reward

Let $e=|R_{\mathrm{pred}}-R_{\mathrm{target}}|/R_{\mathrm{target}}$, $n$ be the predicted count and $m$ the verified minimum. For valid incorrect circuits, let $a_v$ and $b_v$ count occurrences of value $v$ in the prediction and the sampled generating multiset.

$$
P=\operatorname{clip}(-\log_{10}(e)/6,0,1),\qquad
C=\frac{2\sum_v\min(a_v,b_v)}{n+m},\qquad
N=\mathbf{1}[n=m].
$$

$$
r=\begin{cases}
-0.25 & \text{invalid expression} \\
2.0 & e=0,\ n=m \\
1.5 & e=0,\ n>m \\
0.4(0.65P+0.25C+0.10N) & e>0.
\end{cases}
$$

The [reward implementation](../picoformer/resistors.py) checks exactness before using component overlap. Any exact answer outranks the maximum 0.4 for an incorrect answer. Component overlap can favor one route among approximate solutions, even when other routes could lead to an optimum.

### GRPO objective

For the four completions of a prompt, TRL forms $A_i=(r_i-\bar r)/(s_r+10^{-4})$ with the group's sample standard deviation $s_r$. Equal rewards give zero policy advantage. Let $\rho_{it}=\pi_\theta(y_{it}\mid h_{it})/\pi_{\rm old}(y_{it}\mid h_{it})$ be the token probability ratio and $d_{it}=\log\pi_{\rm ref}-\log\pi_\theta$ for that token. With the installed TRL settings, the sampled KL term is $K_{it}=\rho_{it}(\exp(d_{it})-d_{it}-1)$. The maximized objective, averaged across prompts, is

$$
\frac{1}{4}\sum_{i=1}^{4}
\frac{\sum_t M_{it}\left[
\min\{\rho_{it} A_i,\operatorname{clip}(\rho_{it},0.8,1.2)A_i\}
-0.005 K_{it}\right]}{\sum_t M_{it}}.
$$

The mask $M$ excludes padding and externally inserted tokens. The [training helper](../picoformer/countdown_grpo.py) retains forced closure tokens in context so the answer can follow them. Each group provides a relative comparison without a learned value model.

## Main results at 512 tokens

All denominators below include invalid predictions. “Exact” allows excessive component counts. “Within 1%” includes exact predictions.

| Policy | Optimal | Exact | Within 1% | Valid | Mean thinking tokens | Forced closure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-shot | 39 (30.5%) | 41 (32.0%) | 47 (36.7%) | 118 (92.2%) | 512.0 | 128 (100%) |
| Nine stages | **92 (71.9%)** | 93 (72.7%) | 105 (82.0%) | 126 (98.4%) | 500.4 | 114 (89.1%) |
| Stage 1 | 69 (53.9%) | 69 (53.9%) | 83 (64.8%) | 128 (100%) | 511.6 | 127 (99.2%) |
| Stage 2 | 76 (59.4%) | 76 (59.4%) | 96 (75.0%) | 127 (99.2%) | 502.7 | 117 (91.4%) |
| Stage 3 | **83 (64.8%)** | 86 (67.2%) | 111 (86.7%) | 127 (99.2%) | 505.6 | 115 (89.8%) |

Relative to zero-shot, Stage 3 gained 47 solutions and lost three, a net **+34.4 percentage points**. Against the previous winner it gained seven and lost 16, a net **−7.0 points**. Both stage transitions added 14 and lost seven solves. Aggregate improvement does not imply that individual problems stayed solved.

### Optimal solutions by problem type

| Subset | n | Zero-shot | Nine stages | Stage 1 | Stage 2 | Stage 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 resistors | 32 | 14 (43.8%) | 30 (93.8%) | 30 (93.8%) | 30 (93.8%) | 30 (93.8%) |
| 3 resistors | 32 | 14 (43.8%) | 25 (78.1%) | 22 (68.8%) | 24 (75.0%) | 24 (75.0%) |
| 4 resistors | 32 | 7 (21.9%) | 20 (62.5%) | 10 (31.2%) | 13 (40.6%) | 17 (53.1%) |
| 5 resistors | 32 | 4 (12.5%) | 17 (53.1%) | 7 (21.9%) | 9 (28.1%) | 12 (37.5%) |
| Unmixed | 73 | 36 (49.3%) | 64 (87.7%) | 60 (82.2%) | 64 (87.7%) | 64 (87.7%) |
| Mixed | 55 | 3 (5.5%) | 28 (50.9%) | 9 (16.4%) | 12 (21.8%) | 19 (34.5%) |
| Integer | 64 | 36 (56.2%) | 54 (84.4%) | 48 (75.0%) | 48 (75.0%) | 48 (75.0%) |
| Fractional | 64 | 3 (4.7%) | 38 (59.4%) | 21 (32.8%) | 28 (43.8%) | 35 (54.7%) |

The net gain of 14 between Stages 1 and 3 was entirely on fractional targets. The integer total stayed at 48. The mixed share rises from 0/32 at size two to 25/32 at size five, so aggregate splits confound size and connection type.

| Minimum and connection | n | Zero-shot | Nine stages | Stage 1 | Stage 2 | Stage 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 unmixed | 32 | 14 (43.8%) | 30 (93.8%) | 30 (93.8%) | 30 (93.8%) | 30 (93.8%) |
| 2 mixed | 0 | — | — | — | — | — |
| 3 unmixed | 21 | 12 (57.1%) | 17 (81.0%) | 16 (76.2%) | 18 (85.7%) | 17 (81.0%) |
| 3 mixed | 11 | 2 (18.2%) | 8 (72.7%) | 6 (54.5%) | 6 (54.5%) | 7 (63.6%) |
| 4 unmixed | 13 | 6 (46.2%) | 10 (76.9%) | 9 (69.2%) | 11 (84.6%) | 11 (84.6%) |
| 4 mixed | 19 | 1 (5.3%) | 10 (52.6%) | 1 (5.3%) | 2 (10.5%) | 6 (31.6%) |
| 5 unmixed | 7 | 4 (57.1%) | 7 (100%) | 5 (71.4%) | 5 (71.4%) | 6 (85.7%) |
| **5 mixed** | **25** | **0 (0%)** | **10 (40%)** | **2 (8%)** | **4 (16%)** | **6 (24%)** |

Of Stage 3's 45 failures, 25 were within 1% but inexact, 16 exceeded 1% error, three were exact but nonminimal and one was invalid. On mixed fives, 19/25 were within 1%, eight were exact and six optimal. The main obstacle was finding the exact circuit, even when the predicted resistance was very close.

## Does the trained policy benefit from more thinking time?

After all training and 512-token evaluations finished, the saved Stage 3 and nine-stage `precision512` adapters were each reloaded for two additional greedy evaluations. Only the thinking cap changed within each policy. Each row uses the same 128 problems, including the archived 4,096-token base run. No longer-horizon data affected training or stage selection.

| Policy | Cap | Mean used | Forced | Valid | Within 1% | Exact | Optimal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nine stages | 512 | 500.4 | 114 (89.1%) | 126 | 105 | 93 | 92 (71.9%) |
| Nine stages | 1,024 | 907.4 | 87 (68.0%) | 124 | 111 | 97 | 97 (75.8%) |
| Nine stages | 4,096 | 2,143.8 | 39 (30.5%) | 118 | 107 | 98 | **98 (76.6%)** |
| Stage 3 | 512 | 505.6 | 115 (89.8%) | 127 | 111 | 86 | 83 (64.8%) |
| Stage 3 | 1,024 | 851.7 | 61 (47.7%) | 125 | 115 | 90 | 87 (68.0%) |
| Stage 3 | 4,096 | 1,847.9 | 34 (26.6%) | 126 | 116 | 96 | 92 (71.9%) |
| Zero-shot | 4,096 | 4,004.0 | 116 (90.6%) | 100 | 79 | 78 | 78 (60.9%) |

| Policy and cap | 2 /32 | 3 /32 | 4 /32 | 5 /32 | Unmixed /73 | Mixed /55 | 5 mixed /25 | Integer /64 | Fractional /64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nine stages · 512 | 30 | 25 | 20 | 17 | 64 | 28 | 10 | 54 | 38 |
| Nine stages · 1,024 | 32 | 28 | 22 | 15 | 70 | 27 | 8 | 58 | 39 |
| Nine stages · 4,096 | 32 | 29 | 22 | 15 | 69 | 29 | 8 | 60 | 38 |
| Stage 3 · 512 | 30 | 24 | 17 | 12 | 64 | 19 | 6 | 48 | 35 |
| Stage 3 · 1,024 | 32 | 23 | 18 | 14 | 66 | 21 | 8 | 51 | 36 |
| Stage 3 · 4,096 | 32 | 25 | 20 | 15 | 70 | 22 | 8 | 55 | 37 |
| Zero-shot · 4,096 | 32 | 22 | 13 | 11 | 65 | 13 | 5 | 49 | 29 |

- **Nine stages.** Moving from 512 to 1,024 gained eight optimal answers and lost three. Moving from 1,024 to 4,096 gained four and lost three. That last net solve cost 2.36 times the mean thinking tokens per problem. Validity fell from 124 to 118. Relative to 512, all six net gains at 4,096 came from integer targets. On mixed fives, the model gained one and lost three.
- **Stage 3.** At 4,096, 114 answers used more than 512 thinking tokens and 61 used more than 1,024. Going from 512 to 1,024 gained seven solves and lost three. Going from 1,024 to 4,096 added five without losing any. The same eight mixed five-resistor cases were solved at both longer budgets. Of 25 such cases, 16 still reached the 4,096-token limit.
- **Matched budgets.** The nine-stage lead over Stage 3 was nine solves at 512, ten at 1,024 and six at 4,096. At 4,096 the policies beat zero-shot by 20 and 14 solves respectively. There is no zero-shot measurement at 1,024 here. A one-problem difference on this repeatedly used validation set offers little evidence of a reliable advantage.

The first Stage 3 follow-up at 4,096 tokens terminated before writing any predictions. Its empty output and log remain under `interrupted-4096`. The replacement process used the same settings. Each adapter has one completed set of predictions per budget. All four follow-ups matched independent CPU rescoring.

## Training dynamics

![Nine panels of per-stage training metrics in nonoverlapping 25-update blocks, with optimizer step on the horizontal axis.](resistors-results/learning.png)

[Curve data](resistors-results/training.csv) are means over nonoverlapping blocks of 25 updates, ending at the reported global step. Each block contains 250 prompts and 1,000 completions. The plotted samples come from training, whose problem distribution changes at steps 600 and 1,600. Greedy validation was measured only at the three stage endpoints.

| Stage | Reward | Exact | Optimal | Valid | Equal-reward groups | Entropy | KL | Grad norm mean / max | Mean thinking | Forced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.119 | 54.0% | 53.3% | 95.8% | 38.1% | 0.303 | 0.063 | 0.069 / 0.343 | 511.1 | 98.7% |
| 2 | 0.876 | 40.1% | 38.9% | 99.2% | 26.8% | 0.217 | 0.059 | 0.098 / 0.307 | 510.0 | 97.4% |
| 3 | 0.739 | 32.1% | 30.1% | 98.9% | 22.9% | 0.150 | 0.067 | 0.149 / 0.812 | 511.2 | 98.9% |

**Reward and accuracy.** From the first to last 25 updates, mean reward rose from 0.445 to 1.269 in Stage 1, 0.700 to 0.905 in Stage 2 and 0.634 to 0.769 in Stage 3. The lower averages in later stages coincide with harder problems. Stage 1 validity rose from 46.2% to 99.1% across its first and last blocks. Most groups retained a reward difference, though equal rewards can arise from either success or failure.

**Entropy and stability.** Mean token entropy declined over the three stages while gradient norms increased. The KL estimate reset near zero at each transition because its reference changed. It briefly reached 1.789 at local step 104 of Stage 3. All logged numerical metrics were finite across 3,100 updates. No sustained reward collapse or numerical failure required intervention. These are descriptive statistics for a single trajectory.

**Thinking.** Samples used almost the entire training allowance throughout. At 512 the final policy hit the limit for all 32 five-resistor problems. Removing most forced closures in the follow-up yielded modest gains relative to the additional tokens, and some correct short answers became incorrect.

## Compute and complexity

| Recipe | Stages | Updates | Prompt groups | Sampled completions | Training GPU-hours | Optimal at 512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous winning path | 9 | 3,104 | 29,440 | 117,760 | 15.38 | 92/128 |
| New curriculum | 3 | 3,100 | 31,000 | 124,000 | 16.04 | 83/128 |

Training GPU-hours sum Trainer runtimes on one card, excluding evaluation and model loading. The earlier first four stages used 32 completions per step. The new recipe used 40 throughout, so four fewer updates still meant **5.3% more completions and 4.3% more training time**. The earlier exploratory campaign consumed at least 37.19 training GPU-hours across 19 completed runs, including branches outside the winning path. That larger figure measures exploration cost.

| Stage | Hours training | Seconds/update | Completions/s | GPU utilization | Peak sampled memory | Peak Torch reserved | Evaluation seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.024 | 18.15 | 2.20 | 94.3% | 31,384 MiB | 30.52 GiB | 28.7 |
| 2 | 5.107 | 18.38 | 2.18 | 94.1% | 30,476 MiB | 30.55 GiB | 30.5 |
| 3 | 7.908 | 18.98 | 2.11 | 94.1% | 29,932 MiB | 30.44 GiB | 31.4 |

The RTX 5090 reported 32,607 MiB available to the device. Utilization is the mean of 30-second device samples after the launch sample, including stage evaluation. Sampling can miss transient peaks. Overall training throughput was 2.15 completions/s. Adding the three primary evaluations brings measured training plus evaluation to 16.06 GPU-hours. The two successful Stage 3 follow-ups took approximately 70 and 445 seconds including loading, bringing that total to about 16.21 hours, excluding the interrupted attempt and overhead between processes. The nine-stage follow-ups took an additional 68 and 452 seconds (0.14 GPU-hours) including loading. The local three-stage run directory occupied about 4.6 GiB with all 31 recovery checkpoints. The final adapter weight file is about 33 MiB.

## Examples from the saved answers

The row numbers are one-based in [the final 512-token predictions](resistors-results/complex.jsonl). Whitespace around each expression is omitted.

| Row | Values (Ω) | Target (Ω) | Stage 3 answer | Outcome |
| ---: | --- | --- | --- | --- |
| 22 | 330, 3300, 15000 | 183150/1121 | `parallel(330, 330, series(15000, parallel(3300, 3300)))` | Exact mixed optimum, five parts. The previous checkpoint missed this case. |
| 58 | 150, 470, 68000 | 68695 | `series(68000, series(470, 150, parallel(150, 150)))` | The parallel pair adds 75 Ω. Exact and minimal. |
| 64 | 150, 3300, 6800 | 3400 | `series(3300, parallel(150, series(150, 150)))` | Exact with four parts. Both longer runs found `parallel(6800, 6800)`, the two-part optimum. |
| 97 | 680, 22000, 100000 | 47067900000/72295129 | `parallel(680, parallel(22000, parallel(100000, 100000)))` | Returns 4675000/7181 Ω. The relative error is only 0.0044%, but four parts cannot achieve this five-part target. |
| 108 | 220, 3300, 4700 | 11520 | `series(4700, 4700, parallel(3300, series(4700, 1228)))` | Invalid because 1228 Ω is unavailable. |

A counterexample to monotonic improvement is row 61. The 512-token answer `parallel(330, series(68000, 68000))` was exact and minimal for 4488000/13633 Ω. Both longer answers added an unnecessary `parallel(3300, 3300)` in series, changing the resistance.

## Limits and recommendation

The split is held out from training but has been consulted repeatedly for historical model selection. The previous best benefited from many validation comparisons. This run also identifies the best of three endpoints on that split, and the longer horizons are follow-up measurements on the same examples. There is no independent test set or estimate of variation across training seeds. One mixed five-resistor solve shifts that subgroup by four percentage points.

The benchmark balances sizes and target types and assumes ideal components with unlimited reuse up to the cap. Physical tolerances, packaging, inventory and power limits are outside the task. The precise reward may supply useful distinctions among near misses, but the measured increase in near misses cannot establish what caused them. The data mix, reward history, reference resets and other settings differ between trajectories.

**Recommendation.** Use the [three-stage recipe](../config/resistors_curriculum.yaml) for a transparent single-run demonstration and retain Stage 3. For the strongest measured 512-token performance, keep `precision512`. For this new adapter, 1,024 tokens captured the full observed gain on mixed fives at less than half the mean thinking length of 4,096. Use 4,096 when overall accuracy on this benchmark justifies the extra inference time. No additional training or hyperparameter search followed Stage 3.

## Reproduction and artifacts

Use the repository root, an existing uv environment with the versions above, a single RTX 5090 or comparable BF16 device and the pinned model revision in the local Hugging Face cache. The run used `uv run --no-sync`. Transformers reported the PyTorch fallback for the unavailable fast path. Fixed seeds reproduce the inputs, but GPU kernels and library changes can alter generated tokens. Choose fresh output paths.

The installed PyTorch, Accelerate, Datasets and NumPy versions differed from the project-wide `uv.lock`. The [setup commands](resistors.md#run-locally) use a [77-package snapshot](resistors-results/requirements.txt) of the actual training environment. Recreating it from the local uv cache and running the 42 focused tests succeeded. Matplotlib is supplied separately for plotting.

```bash
export HF_HUB_OFFLINE=1

# Zero-shot, only needed to obtain a new baseline
uv run --no-sync python -m picoformer.resistors_grpo --config config/resistors_512.yaml \
  --output-dir outputs/resistors/new-baseline

# One complete training run and three primary evaluations
uv run --no-sync python -m picoformer.resistors_replay --output-dir outputs/resistors/reproduction

# Standalone adapter evaluation at the primary cap
uv run --no-sync python -m picoformer.resistors_grpo --config config/resistors_512.yaml \
  --adapter outputs/resistors/reproduction/complex/adapter --output-dir outputs/resistors/new-evaluation

# Optional longer-horizon evaluations of both saved adapters
for budget in 1024 4096; do
  uv run --no-sync python -m picoformer.resistors_grpo --config config/resistors_512.yaml \
    --adapter outputs/resistors/reproduction/complex/adapter --thinking-budget "$budget" \
    --output-dir "outputs/resistors/reproduction/horizon-$budget"
  uv run --no-sync python -m picoformer.resistors_grpo --config config/resistors_512.yaml \
    --adapter outputs/resistors/precision512/adapter --thinking-budget "$budget" \
    --output-dir "outputs/resistors/reproduction-nine-stage/horizon-$budget"
done

# Verify all ten published answer sets on CPU, without weights or local runs
for answers in docs/resistors-results/*.jsonl docs/resistors-results/horizon-*/*.jsonl; do
  echo "$answers"
  uv run --no-sync python -m picoformer.resistors_grpo --rescore "$answers"
done

# Render figures from the portable data
uv run --no-sync --with matplotlib==3.11.1 python -m picoformer.resistors_report

# Rebuild the portable data and figures from this machine's original run artifacts
uv run --no-sync --with matplotlib==3.11.1 python -m picoformer.resistors_report \
  --run outputs/resistors/three-stage --long-baseline outputs/resistors/zero-shot \
  --previous-horizons outputs/resistors/nine-stage \
  --directory outputs/resistors/rebuilt-report
```

The measured run used the same runner in two calls, first preparing and verifying all inputs and then executing the three stages consecutively. The single command above combines them. The historical predictions were reused. The standalone 512-token command is for independent use and was not needed for the reported run.

| Artifact | Local path under `outputs/resistors/` |
| --- | --- |
| Pretrained predictions | `base512/before.jsonl`, `zero-shot/before.jsonl` (4,096) |
| Previous best | `precision512/adapter`, `precision512/after.jsonl` |
| Stage 1 | `three-stage/fundamentals/adapter` |
| Stage 2 | `three-stage/composition/adapter` |
| Stage 3, final and best new | `three-stage/complex/adapter` |
| Longer predictions | `{three-stage,nine-stage}/horizon-{1024,4096}/after.jsonl` |
| Recovery | `three-stage/<stage>/checkpoint-<local step>` every 100 steps |

The selected `adapter_model.safetensors` SHA-256 is `bf6bb32ddf94e8655c2287fb8828acfc9ca6e7ad27a54a5466cba715ae7c34b6`. Both longer evaluations successfully loaded it using PEFT. Weights and full training logs remain local. The [portable results](resistors-results/) include answers, split settings, measured thinking lengths, closure flags, plots and training aggregates. The [experiment guide](resistors.md) describes the full output layout.
