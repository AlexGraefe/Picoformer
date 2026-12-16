# Countdown with Qwen3.5-4B

This experiment asks whether a frozen Qwen3.5-4B instruct model with a learned
LoRA adapter can solve more unseen arithmetic puzzles after GRPO. The primary
measure is the change in exact single-answer accuracy across 512 three- and
four-number problems. Another 256 five-number problems test transfer to a
larger search space.

## Measured results

The 256-step run with seed 2026 took **24 minutes 39 seconds** of training
on one RTX 5060 Ti. PyTorch peaked at 9.20 GiB allocated and 9.31 GiB reserved.
These figures exclude the desktop, driver and other processes. The table
shows one greedy attempt per problem, scored again from the saved predictions.

| Held-out puzzles | Original instruct model | After GRPO | Change in percentage points |
| --- | ---: | ---: | ---: |
| **3 and 4 numbers combined** | **62/512 (12.1%)** | **180/512 (35.2%)** | **+23.0** |
| 3 numbers | 50/256 (19.5%) | 146/256 (57.0%) | +37.5 |
| 4 numbers | 12/256 (4.7%) | 34/256 (13.3%) | +8.6 |
| 5 numbers, unseen length | 6/256 (2.3%) | 14/256 (5.5%) | +3.1 |

Across the two training lengths, the adapter solved 134 previously missed
problems and lost 16 previously correct answers (paired exact McNemar
p = 2.18 × 10⁻²⁴). Legal expressions increased from 88.7% to 92.2%.
On the 417 puzzles where **both** replies were legal, correct answers rose
from 59 to 145. For example, with 13, 3, 14 and 7 and a target of 23, the
original answer `(13 - 7) * 3 + 14` gives 32. The adapter returned
`14 + 13 - (7 - 3)`, which gives 23.

Transfer to five numbers remains uncertain. There were 13 gains and 5 losses
(p = 0.096), and validity fell from 98.8% to 89.1%. This single training seed
supports a gain on this Countdown distribution. Broader reasoning ability
and consistency across training seeds remain open questions.

An earlier 48-step pilot with a smaller batch and group standard deviation
scaling improved accuracy from 15/128 to 17/128. Its answers often repeated
the same arithmetic pattern. The full experiment restarted from the original
instruct checkpoint with a different seed and the settings described below.

## Reproduce the experiment

Use the repository's locked environment (`uv sync --frozen` for a fresh setup)
and a single CUDA GPU with BF16 support. The [configuration](../config/countdown.yaml)
pins the locally installed `Qwen/Qwen3.5-4B` instruct revision in the Hugging
Face cache at `/data/models`. Adjust `cache_dir` for another machine.
Both tokenizer and weights load with `local_files_only=True`. The commands
below select the second GPU on the development machine. Set
`CUDA_VISIBLE_DEVICES=0` for a machine with one card.

```bash
# Optional short check of generation, optimization, saving and evaluation
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 uv run --no-sync python -m picoformer.countdown_grpo \
  --max-steps 2 --eval-per-size 4 --output-dir outputs/countdown/smoke

# Full run
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 uv run --no-sync python -m picoformer.countdown_grpo
```

The first full run writes to `outputs/countdown/main`. Later runs append a
timestamp if that directory exists. Use `--output-dir` to choose a new directory
or `--config` to supply a YAML file. For short runs, `--max-steps` caps warmup
at 10% of the requested steps. Keep the seed and evaluation size fixed for
comparisons. Changing the evaluation size also changes which puzzles remain
available for training.

### Optional two-GPU run

Use the same YAML and launch one process per card.

```bash
CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 uv run --no-sync torchrun \
  --standalone --nproc-per-node=2 -m picoformer.countdown_grpo \
  --output-dir outputs/countdown/dual
```

Each card holds a full frozen BF16 model and a trainable adapter. TRL generates
16 completions per rank in parallel, gathers the rewards for group-relative
advantages, then synchronizes the adapter gradients with DistributedDataParallel.
Both GPUs also share the greedy evaluation. Rank zero records the answers in
the original order and writes the report.

The configured `per_device_train_batch_size` is the one-GPU value. The runner
divides it by the number of ranks, so the two-GPU setting uses 8 examples per
card per microbatch and keeps the same 32 completions per update. Each card
must fit its own copy of the model. The slower rank and synchronization cost
limit speedup. Changing the number of ranks changes random sampling even with
the same seed.

With `--max-steps 8 --eval-per-size 7`, training took 47.7 seconds on the
5060 Ti alone and 32.8 seconds on the 4070 and 5060 Ti together (1.46×).
Peak PyTorch allocations were 8.62 and 8.66 GiB on the two cards. This short
timing check excludes model loading and evaluation. Both checks used the same
problems. Two of the 21 greedy baseline answers differed across device and
batch layouts, with identical solve counts. Compare accuracy within each run.

## Local instruct checkpoints

The following Qwen3.5 revisions are cached in `/data/models`. To switch models,
change both `model` and `revision` in a copy of the YAML. The resource
measurements here apply to the 4B model only. The 9B BF16 weights alone
exceed the memory of either development GPU.

| Model | Revision |
| --- | --- |
| `Qwen/Qwen3.5-0.8B` | `2fc06364715b967f1860aea9cf38778875588b17` |
| `Qwen/Qwen3.5-2B` | `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |

## What the model sees

The generator samples multisets of three, four or five numbers from 1 through
20. It recursively combines disjoint subsets using positive integer arithmetic
and samples a reachable target uniformly from the distinct results in 10–99.
It discards multisets without a target in that range. The generator stores
only numbers and targets. Every multiset occurs at most once across the entire
run, including permutations and alternative targets. It reserves evaluation
problems before drawing training problems.

Each prompt asks for one expression. The model receives no demonstrations,
solution traces or supervised updates. Both training and evaluation use the
same Qwen chat template with thinking disabled, the chat end token and a
48-token completion limit. This measures direct problem solving under a short
generation budget.

| Reward | Condition |
| ---: | --- |
| 1.0 | Legal expression with the exact target value |
| 0.1 | Legal expression with a different value |
| 0.0 | Invalid syntax, division by zero, or missing, extra or reused numbers |

The [verifier](../picoformer/countdown.py) parses the whole reply with a
bounded arithmetic grammar. It checks each operand against the remaining
multiset, so duplicates must appear with exactly their given multiplicities.
It accepts binary `+`, `-`, `*`, `/`, parentheses and whitespace. Fractional
and negative intermediate values are legal. Exact rational arithmetic avoids
rounding tolerances. An equation, commentary, a Python expression outside the
grammar or an extra constant makes the reply invalid.

## Training and evaluation

The [runner](../picoformer/countdown_grpo.py) loads the text decoder in BF16.
Only rank-16 LoRA weights on the attention projections are trainable. Gradient
checkpointing limits activation memory. TRL uses the frozen model with the
adapter disabled for the KL reference.

The default run uses 2,048 training problems, half of each training size.
Each of 256 optimizer steps samples four completions per prompt for eight
prompts, giving 8,192 rollouts. Two microbatches of 16 make one update.
The GRPO loss centers rewards within each group. Disabling standard deviation
scaling preserves the smaller weight of the validity incentive in groups
without an exact solution. A KL coefficient of 0.005 limits drift from the
original model. To reduce memory, lower the microbatch size to 8 and raise
gradient accumulation to 4. To reduce generation memory as well, reduce
the total batch while keeping it divisible by the number of generations.

The baseline and the final adapter each get **one greedy attempt per puzzle**,
with identical ordering, prompts, batch sizes and decoding settings. A solve
requires reward 1.0. Validity includes legal but wrong answers. The test sets
are never sent to the optimizer or used to select a checkpoint.

## Inspect a run

- `config.yaml` and `problems.json` record the settings and split membership.
- `before.jsonl` and `after.jsonl` include every problem, raw decoded answer,
  validity flag and solve flag.
- `training.json` contains TRL's optimization metrics. Sampled training solve
  rates and mean reward are separate from greedy test accuracy.
- `adapter/` contains the final PEFT adapter and tokenizer. The original model
  weights remain in the Hugging Face cache.
- `report.json` includes accuracy, validity, paired gains and losses, percentage
  point changes, the two-sided exact McNemar p-value, software versions,
  training time and peak PyTorch GPU memory. The p-value tests whether the
  direction of changed outcomes is balanced across puzzles. It does not
  measure variation across training seeds. Treat subgroup tests as exploratory.

Recompute the paired metrics on CPU from the saved answers, or run the unit tests.

```bash
uv run --no-sync python -m picoformer.countdown_grpo --rescore outputs/countdown/main
uv run --no-sync python -m unittest discover -s tests -p test_countdown.py -v
```

The scoring command regenerates the split from the saved configuration,
verifies both files against it and ignores stored correctness flags. Fixed
seeds make puzzle generation repeatable. CUDA kernels and sampling can still
produce different training trajectories across runs.

## Comparing all four instruct models

| Qwen3.5 | Before GRPO | Step 256 | Change in percentage points |
| --- | ---: | ---: | ---: |
| 0.8B | 0/512 (0.0%) | 61/512 (11.9%) | +11.9 |
| 2B | 16/512 (3.1%) | 82/512 (16.0%) | +12.9 |
| 4B | 64/512 (12.5%) | 170/512 (33.2%) | +20.7 |
| 9B | 70/512 (13.7%) | 149/512 (29.1%) | +15.4 |

The four-model comparison uses the same splits, 256 updates and 32 completions
per update as the original run. Each size has its own directory under
`outputs/countdown/`, including the frozen checkpoint ID in `config.yaml` and
the learned weights in `adapter/`. Use the original weights with the adapter.
The 4B comparison repeats the run in a separate directory because the original
`main/` run retained only its last two checkpoints.

Use two terminals for concurrent training. The 4070 runs the smaller models in
order. The 5060 Ti trains 9B with NF4 double quantization, BF16 computation,
four completions per microbatch and eight gradient accumulation steps. The
other models use BF16 weights, 16 completions per microbatch and two
accumulation steps. Device and precision differences affect speed and may
also change generated answers.

```bash
# GPU 0
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
for size in 0.8B 2B 4B; do
    uv run --no-sync python -m picoformer.countdown_grpo --size "$size"
done

# GPU 1
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1
uv run --no-sync python -m picoformer.countdown_grpo --size 9B
```

For each run, on its training GPU, use the saved checkpoints to measure test
accuracy and the final adapter to generate a separate set of thinking examples.
For example, for 9B run the following command.

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 uv run --no-sync python -m picoformer.countdown_evaluate \
    outputs/countdown/9B --steps 64 128 192 --examples
```

The report command reads the four size directories. It expects a fresh set of
runs under their original names. Repeat training creates timestamped directories
to protect previous results. The PDF requires XeLaTeX, Lato and DejaVu Sans Mono.

```bash
uv run --no-sync python -m picoformer.countdown_report
```

- `accuracy.csv` and `accuracy-and-resources.pdf` use all 512 three- and
  four-number test questions at each point. Raw answers are rescored with the
  same exact arithmetic verifier. Mean step time is the training runtime
  divided by 256. Peak memory is the maximum PyTorch reservation during the run.
- `countdown-answers.pdf` pairs each direct test answer with a separate
  thinking-enabled generation from `thinking-sampled.json`. All models use
  the same ten test positions sampled with Python seed 2026. Generation uses
  seed 2026, temperature 0.6, top-p 0.95 and top-k 20. If the model has not
  ended its thinking block after 4,096 tokens, the decoder inserts the closing
  delimiter and allows 128 further tokens. The PDF flags these cases. No
  thinking-enabled response contributes to the chart.
