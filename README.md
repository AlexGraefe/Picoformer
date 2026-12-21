# Picoformer

## Countdown with Qwen3.5-4B and TRL

The [Countdown experiment](docs/countdown.md) trains a LoRA adapter on one GPU
using only arithmetic rewards. It measures greedy accuracy before and after GRPO
on the same unseen puzzles and tests transfer to five-number puzzles.

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 uv run --no-sync python -m picoformer.countdown_grpo
```

Use device `0` on a single-card machine. The [configuration](config/countdown.yaml)
points at the cached instruct checkpoint in `/data/models`.

## Resistor network synthesis with Qwen3.5-4B

The [resistor experiment](docs/resistors.md) trains a LoRA adapter from the
pretrained model using only rewards from a rational arithmetic checker.
The [three-stage curriculum](config/resistors_curriculum.yaml) moves from
simple combinations to nested series and parallel circuits. Each validation
problem allows one greedy answer with up to 512 thinking tokens. Success
requires an exact resistance with the fewest possible components.

On 128 held-out problems the three-stage run improved from **39 to 83**
optimal solutions. The prior nine-stage policy solved **92** at the same
budget. At 1,024 and 4,096 thinking tokens the three-stage adapter solved
87 and 92, while the nine-stage adapter solved 97 and 98.
[Rescore the saved answers](docs/resistors-results/) on CPU
without downloading model weights.

Run all 3,100 GRPO updates and three evaluations on one GPU with cached
weights and a new output directory. See the [experiment report](docs/resistors-report.md)
for the zero-shot and nine-stage comparisons.

```bash
HF_HUB_OFFLINE=1 uv run --no-sync python -m picoformer.resistors_replay --output-dir outputs/resistors/reproduction
uv run --no-sync python -m picoformer.resistors_grpo --rescore docs/resistors-results/complex.jsonl
```

## LoRA fine-tuning

Edit `config/finetune_lora.yaml`, then launch the same NeMo AutoModel training
recipe used for pretraining:

```bash
uv run python -m picoformer.finetune --config config/finetune_lora.yaml --nproc-per-node 2
```

The installed command is `picoformer-finetune`. Add `--dry-run` to write
`/data/picoformerV2_sft/automodel.yaml` without downloads, consolidation, or training. The generated
YAML defaults to `checkpoint.checkpoint_dir/automodel.yaml`; use `--output-config`
to override it. This is a
generated file; edit the source YAML for subsequent runs. Unknown training
settings are rejected to catch typos and duplicate batch/LR settings.

Weights & Biases logging is enabled by default in the `LLM_Test` project under
`federated_learning_multi_hop`, with run name `picoformer_lora_finetune`. NeMo logs
the run configuration, training/validation loss, learning rate, gradient norm,
memory usage, and token throughput. Authenticate with `uv run wandb login` before
training. Customize `wandb.project`, `wandb.entity`, and `wandb.name` in the YAML;
set `wandb: null` to disable logging or `WANDB_MODE=offline` to record locally.

- `training.batch_size`: effective samples per optimizer step across all GPUs.
- `training.micro_batch_size`: samples per GPU per forward/backward pass.
  Accumulation is derived as `batch_size / (micro_batch_size * GPU count)`;
  this must be an integer. Both dataloaders use the same microbatch size.
- `training.learning_rate`, `training.epochs`: AdamW peak LR and total epochs.
  NeMo derives optimizer steps from the actual dataset and accumulation, then
  applies cosine decay to `learning_rate * min_lr_ratio`. With `warmup_steps:
  null`, warmup is `min(1000, total_steps // 10)`; an explicit warmup must be
  shorter than the run. Partial final batches can be smaller than `batch_size`.
- `lora.rank`, `alpha`, `dropout`, `use_dora`: adapter configuration.
  `target_modules: all` adapts all linear layers, including `lm_head`.
  Embeddings, normalization, convolution weights, and other base parameters
  remain frozen. Use `target_modules: [q_proj, v_proj]` or wildcard paths such
  as `['*.layers.0.*_proj']` to select layers. With `all`, use
  `exclude_modules: [lm_head]` to omit layers. These use NeMo's native
  [LoRA support](https://docs.nvidia.com/nemo/automodel/latest/recipes-e2e-examples/sft-peft).

The runnable default model is `HuggingFaceTB/SmolLM2-135M-Instruct`. To adapt
your pretrained Picoformer, pass its checkpoint directly:

```bash
uv run python -m picoformer.finetune \
  --model /path/to/epoch_0_step_499 --nproc-per-node 2
```

Both `--model` and `model.pretrained_model_name_or_path` accept a raw NeMo
checkpoint, its `model/` subdirectory, a consolidated HF directory, or a Hub ID.
The launcher automatically exports raw NeMo shards to the checkpoint's
`model/consolidated/` before launching AutoModel. Existing consolidated exports
are reused. Original pretraining shards remain intact. `--dry-run` reports any
required export and writes YAML pointing to its planned destination, without
performing the export. Incomplete checkpoints fail before training starts.

The fine-tuning YAML already sets
`tokenizer.pretrained_model_name_or_path: HuggingFaceTB/SmolLM2-135M-Instruct`
for Picoformer models pretrained with the SmolLM2 vocabulary. For other models,
choose a tokenizer with the matching vocabulary and a chat template, or supply
a literal Jinja template in `tokenizer.chat_template`. The tokenizer and its
template are saved by NeMo with the fine-tuning checkpoints.

The default dataset is a **50:50 mix by conversation count** of
[`HuggingFaceTB/everyday-conversations-llama3.1-2k`](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k)
(`train_sft`) and
[`pookie3000/trump-interviews`](https://huggingface.co/datasets/pookie3000/trump-interviews)
(`train`). After filtering prompt-only rows, each epoch contains all examples
from the larger source and repeats the smaller source to match its size.
The mix is reproducible with `training.seed` and shuffled during training.
Validation uses only everyday conversations (`test_sft`). Set `dataset.path: mixed`
or use the mixed CLI preset; either source can also be selected alone:

```bash
uv run python -m picoformer.finetune --dataset mixed --nproc-per-node 2
uv run python -m picoformer.finetune --dataset hf --nproc-per-node 2
uv run python -m picoformer.finetune --dataset pookie3000/trump-interviews --nproc-per-node 2
uv run python -m picoformer.finetune --dataset kd13/EngineeringConcepts-Instruct-v1 --nproc-per-node 2
```

The engineering option uses
[`kd13/EngineeringConcepts-Instruct-v1`](https://huggingface.co/datasets/kd13/EngineeringConcepts-Instruct-v1),
whose single-turn `user` / `assistant` columns are converted to chat messages
(any chat dataset with these columns works the same way). It splits `train` into
`train[:95%]` / `train[95%:]`. `config/finetune_lora_engineering.yaml` runs it from the
PicoformerV2 checkpoint for 2 epochs into `/data/picoformerV2_sft_engineering`.

The Trump option uses
[`pookie3000/trump-interviews`](https://huggingface.co/datasets/pookie3000/trump-interviews)
with the first 90% of `train` for training and the last 10% held out for
validation (`train[:90%]` / `train[90%:]`). This fixed split follows dataset row
order, before filtering prompt-only rows. Validation loss is reported at epoch
ends and the final step, and saved to `validation.jsonl` in the checkpoint directory.
`--dataset` replaces the YAML dataset section with the selected preset. You can
also change only `dataset.path` in `config/finetune_lora.yaml`; the split defaults
follow the selected dataset. Explicit `train_split` / `validation_split` settings
override those defaults; in mixed mode they apply to the everyday conversations
source while Trump uses `train`. Use a separate `checkpoint.checkpoint_dir` for each run,
or `--force-overwrite` to archive the previous run before switching datasets.

For other datasets, change `dataset.path`, `name`, and the split names.
`format: chat` accepts `messages` containing `role`/`content` turns or
`conversations` containing either `from`/`value` or `role`/`content`.
Chat rows without an assistant message are removed before batching, with the
removed count logged; an entirely prompt-only dataset fails before training.
NeMo masks user/system tokens and supervises assistant turns, with truncation
at `training.max_seq_length` and padding within each microbatch.

For datasets with separate instruction and answer columns, use:

```yaml
dataset:
  path: your-org/your-dataset
  train_split: train
  validation_split: validation
  format: instruction
  column_mapping: {question: instruction, context: input, answer: output}
```

Omit `context` if the dataset has no input/context column. Local JSON/JSONL
files also work; set `validation_path` to a separate validation file because
NeMo ignores split names for local JSON. Set `validation_split: null` to
disable validation. This launcher uses finite datasets and single-node FSDP2.

Checkpoints, training/validation metrics, and the generated YAML default to
`/data/picoformerV2_sft`, with saving and
validation at epoch ends and the final step. The saved model weights are LoRA
adapters; retain the base model for inference. `--resume-from /path/to/checkpoint`
restores a **LoRA run's** training state; use the model path above to start from
a pretraining checkpoint. NeMo otherwise auto-resumes from its checkpoint
directory. Add `--force-overwrite` to start fresh from the configured base model:

```bash
uv run python -m picoformer.finetune --nproc-per-node 2 --force-overwrite
```

This moves previous checkpoints, checkpoint pointers, and training/validation
metric logs to a sibling `<checkpoint_dir>.backup-*` directory, then reuses the
configured output directory. It also ignores any YAML `checkpoint.restore_from`.
It cannot be combined with `--resume-from`. With `--dry-run`, the launcher reports
the planned backup without moving files; it still writes the generated YAML.

## QLoRA fine-tuning of Hugging Face models

`picoformer/finetune_hf.py` fine-tunes Hub models such as `Qwen/Qwen3.5-4B-Base`
with the standard Hugging Face stack: transformers, PEFT, bitsandbytes and TRL's
`SFTTrainer` (not NeMo AutoModel). The base model is loaded in 4-bit NF4 and
LoRA adapters (all linear layers) train in bf16; each GPU holds a full quantized
copy (DDP).

```bash
uv run torchrun --nproc-per-node 2 -m picoformer.finetune_hf --config config/finetune_qlora_qwen3_5_4b.yaml
uv run python vibe_chat.py /data/qwen3_5_4b_qlora_engineering
```

Rows need `user`/`assistant` columns or a `messages` list; loss covers only the
final assistant reply. `chat_template_kwargs: {enable_thinking: false}` renders
the same empty `<think></think>` block that `vibe_chat.py` uses, and `eos_token:
<|im_end|>` is saved with the tokenizer so generation stops at the end of a turn.
Validation runs every `eval_steps`; the lowest-validation-loss adapter is saved to
`output_dir`. Set `quantization: null` for plain bf16 LoRA. Use `--max-steps 3`
for a smoke test.

## Training with a token budget

Set `num_tokens_B` in `config/optimal_training_config.yaml` to the desired token
count in billions (for example, `1.0` means one billion tokens), then run:

```bash
uv run python -m picoformer.train --config config/optimal_training_config.yaml --nproc-per-node 2
```

The installed command is `picoformer-train`. Add `--dry-run` to generate
`outputs/train/automodel.yaml` without launching training, or choose another
destination with `--output-config`.

To resume from a specific NeMo training checkpoint, use the same training config:

```bash
uv run python main.py --config config/optimal_training_config.yaml --nproc-per-node 2 \
  --resume-from /path/to/epoch_0_step_499
```

`main.py` uses the same launcher as `picoformer-train` and
`python -m picoformer.train`; all accept `--resume-from`. Pass the full training
checkpoint directory, which contains the model, optimizer, and training state.
Relative paths are resolved from the current working directory. This restores
training progress, including optimizer, scheduler, and dataloader state.
The token budget remains the total run budget, including completed steps.
Without `--resume-from`, NeMo retains its existing behavior: use
`checkpoint.restore_from` from the YAML if set, otherwise look for the latest
compatible checkpoint in `checkpoint.checkpoint_dir`.

Training steps are `ceil(num_tokens_B * 1e9 / (global_batch_size * dataset.seq_len))`.
As in the scaling experiments, warmup is 20% of the step count rounded up,
capped by `lr_scheduler.lr_warmup_steps`. Linear WSD decay occupies the final
`final_decay_ratio` of steps (default 0.1), ending at `final_lr_percentage`
percent of `optimizer.lr` (default 1%). The global batch already includes all
devices and gradient accumulation; changing the local batch does not change
the token budget or optimizer-step count.

Set `step_scheduler.local_batch_size` to control both training and validation
dataloader batches. For data parallel training, the global batch must be
divisible by the local batch times the number of processes. Existing checkpoint
and validation intervals are preserved.

To branch an ablation from the latest training state and train for an
**additional** token budget specified as a float in billions:

```bash
uv run python -m picoformer.train --config config/optimal_training_config.yaml \
  --mode ablation --num-tokens-b 0.5 --nproc-per-node 2
```

This loads the latest checkpoint from the original `checkpoint.checkpoint_dir`
(or the checkpoint selected by `--resume-from`), including optimizer and
dataloader state. The budget rounds up to full optimizer steps. There is no new
warmup. The linear decay keeps its original duration from the training config:
a positive `lr_scheduler.wsd_decay_steps`, or the duration derived from the
original `num_tokens_B` and `final_decay_ratio`. Any remaining ablation steps use
the constant learning rate. If the budget is shorter than that decay, decay
starts immediately and is compressed to reach the configured minimum LR at the
end of the budget. Keep `num_tokens_B` at the original training budget; use
`--num-tokens-b` for the ablation budget (`0.5` means 500 million additional
tokens). `--num-tokens` is an alias and also uses billions.

Checkpoints and training/validation logs go to `checkpoint.checkpoint_dir` with
`_ablation` appended. The generated config defaults to
`outputs/train_ablation/automodel.yaml`; a custom `--output-config` also gets
`_ablation` appended to its parent directory. W&B uses a fresh run ID and a run
name ending in `_ablation`, with local files in the generated config directory
(or the configured `wandb.dir` with `_ablation` appended). Add `--dry-run` to
inspect the generated config without starting training.

## Chat with the instruction-tuned model

```bash
uv run python vibe_chat.py
```

This selects the latest complete SFT checkpoint in `/data/picoformerV2_sft`.
You can also select a checkpoint explicitly:

```bash
uv run python vibe_chat.py /data/picoformerV2_sft/epoch_0_step_499
```

`uv run python -m picoformer.vibe_chat` and `picoformer-vibe-chat` run the same
script. It loads the saved SFT tokenizer and chat template, attaches the LoRA
adapter to its recorded base model, and streams replies on CPU with four threads.
This follows NeMo's supported
[HF PEFT inference path](https://docs.nvidia.com/nemo/automodel/latest/recipes-e2e-examples/sft-peft).
Adapter directories and consolidated full instruction models also work.
Use `--base-model /path/to/pretraining/checkpoint` if the base model has moved;
raw NeMo base checkpoints are automatically consolidated. If the SFT tokenizer
is missing, specify its exact directory or Hub ID using `--tokenizer`.

Conversation history is included in each turn. `/reset` (or `/clear`) starts a
new conversation; `/quit`, `/exit`, Ctrl-D, or Ctrl-C exits. Replies stop at EOS
or `--max-new-tokens` (default 256). When context fills, the script removes the
oldest complete exchanges while retaining the system message and current user
message. A single oversized message is rejected rather than truncated.

Optional controls include `--system-prompt "Be brief."`, `--temperature 0` for
greedy decoding, `--top-p`, `--top-k`, `--repetition-penalty`, `--num-threads`, and
`--max-context-tokens` to cap the prompt-plus-reply budget.

## Quick CPU generation check

Load a saved training checkpoint and stream 512 new tokens after `Hi, today the weather is`:

```bash
uv run python -m picoformer.vibe_check /path/to/epoch_0_step_499
```

Use `--prompt "Once upon a time"` or `--max-new-tokens 128` to change the
input or output length. Sampling defaults to [Qwen3.5's general thinking-mode
recommendations](https://huggingface.co/Qwen/Qwen3.5-35B-A3B#best-practices):
`--temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 1.5 --repetition-penalty 1.0`.
Override any of these flags, or use `--temperature 0` for greedy decoding.
The presence penalty applies once per distinct generated token, excluding the prompt.
Generation continues through EOS until the requested token count.
The script hides GPUs, loads float32 weights on CPU,
and uses four CPU threads by default (`--num-threads` changes this), so it can
run alongside training.

Pass a finished checkpoint directory or an exported Hugging Face model directory.
NeMo shards are automatically exported to `model/consolidated` on first use.
The tokenizer defaults to the checkpoint's tokenizer if present, otherwise
`HuggingFaceTB/SmolLM2-135M`; override it with `--tokenizer`.

## Learning-rate and batch-size sweep

The sweep grid is defined in `config/sweep.yaml`. By default it runs all six
combinations of three learning rates and two local batch sizes, sequentially:

```bash
uv run picoformer-sweep --multirun
```

Hydra writes every resolved training configuration to that job's
`outputs/sweeps/.../automodel.yaml`, then launches it with two AutoModel
processes. Each job also gets a separate checkpoint directory.

Edit `hydra.sweeper.params` in `config/sweep.yaml` to make the grid persistent,
or override it for a one-off sweep:

```bash
uv run picoformer-sweep --multirun \
  optimizer.lr=5e-5,1e-4 \
  step_scheduler.local_batch_size=1,2,4
```

AdamW is used by default. Select Muon for a run, or include both optimizers in
the grid, with Hydra's `sweep_optimizer` choice:

```bash
uv run picoformer-sweep --multirun sweep_optimizer=muon
uv run picoformer-sweep --multirun sweep_optimizer=adamw,muon
```

The Muon choice uses Lion for embeddings, normalization weights, and other
non-matrix parameters; matrix parameters use Muon.

To inspect the generated YAML files without starting training, add
`sweep.dry_run=true`.

## Compute-aware hyperparameter scaling laws

`picoformer-scaling` runs a separate Optuna grid-search study for each model-size
and FLOP-target pair in `config/scaling.yaml`. The model sizes and FLOP targets
form a Cartesian sweep, and tokens are derived with `D = C / (6N)`. Every trial uses Muon and
searches the configured learning-rate and global-batch-size candidates while
keeping weight decay fixed. `n_trials` caps the total number of grid points stored
per study across all resumptions (and the grid size is a hard upper bound). The
objective is the final loss on the independent `validation-*.bin`
split, not training loss.

```bash
uv run picoformer-scaling --config config/scaling.yaml
```

To regenerate the tables, fitted laws, and plot from the existing study
databases without running any new training trials:

```bash
uv run picoformer-analyze-scaling --config config/scaling.yaml
```

Each study is resumable through its SQLite database. The output directory gets:

- `best_settings.csv`: exact best trial plus the geometric median of all trials
  within 0.25% of its validation loss;
- `best_overall.json`: the model size, token count, and Muon hyperparameters
  that achieved the lowest validation loss across all scale points;
- `power_laws.json`: coefficients, exponents, and log-space R-squared for
  `h(C) = a C^b`, fitted independently for every model size using `C = 6 N D`;
- `power_laws.png`: learning-rate and batch-size log-log fits,
  with a separate scaling law for every model size;
- per-trial generated configs, logs, checkpoints, and validation metrics.

The `num_parameters` values in `config/scaling.yaml` are the explicit `N` used
to derive token counts. Keep them synchronized with the exact trainable count
when changing the associated architecture. At least two FLOP-target points are
required for each model size; four or more spanning multiple orders of magnitude
are recommended.

## Forecast validation loss for one FLOP study

Read the saved validation curves and extrapolate each completed trial against
training tokens, using its saved WSD schedule to exclude warmup and final decay:

```bash
uv run python -m picoformer.predict_study \
  /data/picoformer/outputs/scaling/qwen3_5_135m_135136414p_1e+17flops/study.db \
  --tokens 5e8 --output-dir results/forecasts/1e17
```

The installed command is `picoformer-predict-study`. Omit `--tokens` to forecast
to twice the planned training tokens. Use `--trials 0 5` to select trials, or
`--fit-start-fraction 0.2` to also exclude the first 20% of training.
Tokens are `(step + 1) * global_batch_size * sequence_length`, since validation
steps are zero-based. The validation metric's `num_label_tokens` counts evaluation
tokens and is not used for this axis.

The fit is `loss = floor + amplitude * (tokens / reference_tokens)^(-exponent)`,
with nonnegative floor/amplitude and exponent in `[0.01, 3]`. It minimizes squared
error in validation-loss space and requires at least four distinct usable points.
Trials with missing curves, too few points, or no decreasing trend are reported
and skipped. Save periodic validation during training to make these fits possible;
a final-only evaluation cannot be extrapolated.

Outputs are `validation_forecast.png`, `.json` (coefficients, fit RMSE and R², selected
points, exclusions, and skipped trials), and `.csv` (predicted losses by token
count). Faint crosses show excluded observations and dashed lines show the
continuation from the last fitted point. The command also prints the trial with
the lowest predicted loss at the target token count and its parameter set, and
saves this summary as `best_at_target` in the JSON. Selection is among the fitted
trials with R² ≥ 0.95 (restricted by `--trials` if supplied), using predicted loss
at the target. Fits below this threshold remain plotted but cannot win parameter
selection. If no fit qualifies, the command reports this and writes
`best_at_target: null` in the JSON.
Each fit's R² is printed and shown in the legend. It is calculated in loss space
using only the included fitting points, excluding warmup and final decay.
These are estimates assuming continued
training at the plateau learning rate; they do not predict a future cooldown.
Short curves may poorly constrain the floor and long-range prediction, even with
small fit RMSE. Fits reaching an exponent bound are flagged.

## Language-model evaluation plan

Use [EleutherAI's LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)
for reproducible English-only evaluation. Keep the harness version or commit,
task versions, tokenizer, prompt settings, and model checkpoint in every result.
Save sample generations as well as aggregate metrics, and do not combine the
different task metrics into a single score.

The evaluation is split into a base-model suite and an instruction-model suite.
The base suite must not use a chat template. The instruction suite must use the
same tokenizer and chat template that were used for supervised fine-tuning.

### Pretraining suite

| Capability | Harness tasks | Metrics to inspect |
| --- | --- | --- |
| English language modeling | `wikitext`, `lambada_openai` | Perplexity and exact match |
| Commonsense reasoning | `hellaswag`, `piqa`, `arc_easy`, `winogrande` | Accuracy, preferably `acc_norm` where available |
| Dialogue understanding | `mutual`, `coqa` | R@1/MRR and F1 |
| Direct arithmetic | `arithmetic` | Accuracy for all ten subtasks |
| Elementary word problems | `asdiv` | Accuracy |
| Stretch math | `gsm8k` | Flexible-extract exact match |

`arithmetic` and `asdiv` are the primary math signals at this model size.
Treat GSM8K as a stretch diagnostic: a result close to zero is plausible for a
135M-parameter model and should not by itself determine training decisions.
MuTual and CoQA measure the language understanding needed for conversation, but
do not demonstrate that the base model can behave as an assistant.

After installing and pinning the harness, evaluate a consolidated Hugging Face
checkpoint with a command of this form:

```bash
uv run lm-eval run \
  --model hf \
  --model_args pretrained=/path/to/hf-checkpoint,tokenizer=HuggingFaceTB/SmolLM2-135M,dtype=bfloat16 \
  --tasks wikitext lambada_openai hellaswag piqa arc_easy winogrande mutual coqa arithmetic asdiv gsm8k \
  --device cuda:0 \
  --batch_size auto \
  --output_path results/pretrain \
  --log_samples
```

### Instruction-tuned suite

| Capability | Harness tasks | Metrics to inspect |
| --- | --- | --- |
| Instruction compliance | `ifeval` | Prompt- and instruction-level strict and loose accuracy |
| Social and emotional dialogue understanding | `eq_bench` | EQ score and `percent_parseable` |
| Conversational question answering | `coqa` | F1 |
| Multi-turn dialogue reasoning | `mutual_plus` | R@1/MRR |
| Generated elementary math | `asdiv_cot_llama` | Flexible-extract exact match |
| Stretch mathematical reasoning | `gsm8k` | Flexible-extract exact match |

Run these generative and conversational tasks through the post-SFT tokenizer's
chat template:

```bash
uv run lm-eval run \
  --model hf \
  --model_args pretrained=/path/to/instruct-hf-checkpoint,dtype=bfloat16 \
  --tasks ifeval eq_bench coqa mutual_plus asdiv_cot_llama gsm8k \
  --apply_chat_template \
  --device cuda:0 \
  --batch_size auto \
  --output_path results/instruct \
  --log_samples
```

Also rerun a small base-format retention suite without a chat template. This
separates capability regressions introduced by instruction tuning from changes
caused only by prompt formatting:

```bash
uv run lm-eval run \
  --model hf \
  --model_args pretrained=/path/to/instruct-hf-checkpoint,dtype=bfloat16 \
  --tasks hellaswag piqa arc_easy winogrande arithmetic \
  --device cuda:0 \
  --batch_size auto \
  --output_path results/instruct-retention \
  --log_samples
```

### Evaluation procedure

1. Pin LM Evaluation Harness rather than silently following its main branch.
2. Export the final NeMo AutoModel checkpoint as consolidated Hugging Face
   safetensors. Verify that `AutoModelForCausalLM` can load it before running the
   harness. Ensure that the checkpoint also contains the SmolLM2 tokenizer and,
   for the instruction model, the exact SFT chat template.
3. First run every generative task with `--limit 20 --write_out --log_samples`.
   Inspect prompt formatting, stopping behavior, answer extraction, and malformed
   responses before launching the full evaluation.
4. Use deterministic decoding for reported benchmark results and retain the raw
   generations for error analysis.
5. Record results separately for each task and checkpoint. Compare pretraining
   checkpoints using the pretraining suite, and compare SFT checkpoints using
   both the instruction and retention suites.

The harness tasks are only proxies for natural conversation. Before final model
selection, add a private held-out evaluation containing approximately 50 short,
scripted multi-turn English conversations and 200 generated-answer arithmetic
questions. Keep it out of all training data. Initially skip MATH, AIME, GPQA,
MMLU-Pro, and BBH because they are likely to produce uninformative floor scores
at this scale.

### Evaluating saved runs

Install the pinned harness and its task dependencies once:

```bash
uv sync --extra eval
```

The evaluator recursively finds every `epoch_<N>_step_<N>` directory, exports
intermediate NeMo shards to Hugging Face format when necessary, runs each task,
keeps raw samples and a reproducibility manifest, and updates one plot per
task/metric. Checkpoint filenames use zero-based steps, so `step_99` is plotted
at 100 completed optimizer steps.

Run the required 20-example prompt inspection first:

```bash
uv run picoformer-evaluate-checkpoints \
  /data/picoformer/outputs/sweeps/2026-08-11_14-52-23 \
  --suite pretrain --phase smoke
```

After inspecting `results/evaluations/**/smoke/lm-eval.log` and the saved sample
JSON, run the complete suite. Completed checkpoint/suite pairs are skipped when
the command is resumed.

```bash
uv run picoformer-evaluate-checkpoints \
  /data/picoformer/outputs/sweeps/2026-08-11_14-52-23 \
  --suite pretrain --phase full
```

For an SFT run, `--suite instruct` automatically runs both the chat-templated
instruction suite and the non-chat retention suite. The exact SFT tokenizer is
required:

```bash
uv run picoformer-evaluate-checkpoints /path/to/sft-run \
  --suite instruct --phase full --tokenizer /path/to/sft-tokenizer
```

Use `--dry-run` to inspect commands, or `--steps 100,500` to select completed
optimizer steps. The evaluator streams harness progress and prints a heartbeat
after 15 seconds without output; change that interval with
`--heartbeat-seconds`. At startup it also prints the raw Hugging Face download
cache and the prepared benchmark cache. Results default to
`results/evaluations`; regenerate their CSV and plots without evaluating again
with:

```bash
uv run picoformer-plot-evaluations results/evaluations
```
