"""Calculator-assisted GRPO for resistor synthesis, with paired milestone evaluations."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from accelerate import PartialState
from accelerate.utils import gather_object
from datasets import Dataset
from omegaconf import OmegaConf
from peft import LoraConfig
from transformers import TrainerCallback, set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer

from picoformer.countdown_grpo import load_model, training_options, write_json
from picoformer.resistors import curriculum_rows, evaluation_rows, prompt
from picoformer.resistors_interleaved import evaluate_batch


def rate(rows, key):
    return mean(row[key] for row in rows)


def write_report(out, step, cfg, rows, history):
    base = json.loads((out / "eval-0000.json").read_text())
    change = cfg.get("budget_change_step")
    paired = change is not None and step > change
    if paired:
        base = json.loads((out / f"budget-baseline-{change:04d}.json").read_text())
    fig, (ax, table) = plt.subplots(2, 1, figsize=(8.3, 8), layout="constrained")
    fig.suptitle(f"Resistor network synthesis  |  GRPO step {step}", fontsize=18)
    by_step = []
    for path in sorted(out.glob("eval-*.json")):
        n = int(path.stem.split("-")[1])
        if n <= step:
            by_step.append((n, json.loads(path.read_text())))
    if paired:
        by_step = [(change, base)] + [(n, r) for n, r in by_step if n > change]
    for key in ["exact", "valid"]:
        ax.plot([n for n, _ in by_step], [100 * rate(r, key) for _, r in by_step], ".-", label=key)
    ax.set(xlabel="Optimizer step", ylabel="Held-out problems (%)", ylim=(-3, 103))
    ax.legend()
    table.axis("off")
    lines = [f"{cfg.model}   |   NF4 + LoRA   |   up to {cfg.max_resistors} resistors",
             f"Fixed greedy evaluation, {len(rows)} problems, {cfg.thinking_budget} reasoning tokens.",
             "Exact answers and calculator use by minimum circuit size", ""]
    if paired:
        old = json.loads((out / f"eval-{change:04d}.json").read_text())
        lines.append(f"Step {change}, same weights: {sum(r['exact'] for r in old)}/{len(old)} exact at "
                     f"{cfg.initial_thinking_budget} tokens, {sum(r['exact'] for r in base)}/{len(base)} at {cfg.thinking_budget}.")
    for size in (2, 3):
        sub = [r for r in rows if r["minimum"] == size]
        initial = sum(r["exact"] for r in base if r["minimum"] == size)
        lines.append(f"{size} resistors:  {initial}/{len(sub)} exact at baseline,  {sum(r['exact'] for r in sub)}/{len(sub)} now")
    lines.extend(["", f"Calculator used on {sum(bool(r['calculator']) for r in rows)}/{len(rows)} held-out problems.",
                  f"Forced reasoning closure on {sum(r['forced_close'] for r in rows)}/{len(rows)} problems."])
    interval = [r for r in history if step - cfg.report_steps < r.get("step", 0) <= step and "reward" in r]
    if interval:
        lines.append(f"Mean sampled training reward over last {len(interval)} steps: {rate(interval, 'reward'):.3f}")
    table.text(0.01, .95, "\n".join(lines), va="top", fontsize=11, linespacing=1.6)
    target = out / f"report-{step:04d}.pdf"
    tmp = target.with_suffix(".tmp")
    fig.savefig(tmp, format="pdf")
    plt.close(fig)
    tmp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/resistors_calculator_rl.yaml"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    distributed = PartialState()
    options = training_options(cfg.training, distributed.num_processes)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "config.yaml"
    if saved.exists() and OmegaConf.load(saved) != cfg:
        previous = OmegaConf.create(OmegaConf.to_container(cfg))
        previous.thinking_budget = previous.pop("initial_thinking_budget")
        change = previous.pop("budget_change_step")
        if OmegaConf.load(saved) != previous or not (out / f"report-{change:04d}.pdf").exists():
            raise ValueError("Existing run configuration differs")
    distributed.wait_for_everyone()
    if distributed.is_main_process:
        OmegaConf.save(cfg, saved)
    distributed.wait_for_everyone()
    set_seed(cfg.seed)
    held = [r for r in evaluation_rows(cfg.seed, cfg.eval_per_size) if r["minimum"] <= cfg.max_resistors]
    training = curriculum_rows(cfg.seed, cfg.train_size, held, [1, 1, 0, 0], .5)
    lookup = {prompt(r, cfg.max_resistors): r for r in training}
    model, tokenizer = load_model(cfg, distributed.local_process_index)
    model.config.use_cache = False

    def rollout(prompts, trainer):
        model = trainer.accelerator.unwrap_model(trainer.model)
        model.eval()
        try:
            replies = evaluate_batch(model, tokenizer, [lookup[p] for p in prompts], cfg, sample=True)
        finally:
            model.train()
        data = {k: [r.pop(k) for r in replies] for k in ("prompt_ids", "completion_ids", "env_mask")}
        return dict(data, logprobs=None, score=[r["reward"] for r in replies])

    def reward(completions, score, **kwargs):
        return score

    def evaluate(step, history, *, budget_baseline=False):
        model = trainer.accelerator.unwrap_model(trainer.model)
        model.eval()
        rows = []
        try:
            with distributed.split_between_processes(held) as local:
                for i in range(0, len(local), cfg.eval_batch_size):
                    rows.extend(evaluate_batch(model, tokenizer, local[i:i + cfg.eval_batch_size], cfg))
            rows = gather_object(rows)
        finally:
            model.train()
        if not distributed.is_main_process:
            return
        if budget_baseline:
            write_json(out / f"budget-baseline-{step:04d}.json", rows)
            print(f"Step {step} at {cfg.thinking_budget} tokens: {sum(r['exact'] for r in rows)}/{len(rows)} exact", flush=True)
            return
        write_json(out / f"eval-{step:04d}.json", rows)
        if step:
            write_report(out, step, cfg, rows, history)
        print(f"Step {step}: {sum(r['exact'] for r in rows)}/{len(rows)} held-out exact", flush=True)

    final_budget = cfg.thinking_budget
    change = cfg.get("budget_change_step")

    class Report(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.global_step % cfg.report_steps == 0:
                evaluate(state.global_step, state.log_history)
                if state.global_step == change:
                    cfg.thinking_budget = final_budget
                    evaluate(state.global_step, state.log_history, budget_baseline=True)

    trainer = GRPOTrainer(
        model=model, processing_class=tokenizer,
        train_dataset=Dataset.from_dict({"prompt": list(lookup)}),
        reward_funcs=reward, rollout_func=rollout, callbacks=[Report()],
        peft_config=LoraConfig(task_type="CAUSAL_LM", **OmegaConf.to_container(cfg.lora)),
        args=GRPOConfig(output_dir=str(out), seed=cfg.seed, bf16=True, loss_type="grpo",
                        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                        ddp_find_unused_parameters=False, report_to="none", disable_tqdm=True, **options),
    )
    checkpoint = get_last_checkpoint(str(out))
    start_step = int(Path(checkpoint).name.split("-")[-1]) if checkpoint else 0
    if change is not None and start_step < change:
        cfg.thinking_budget = cfg.initial_thinking_budget
    if not (out / "eval-0000.json").exists():
        evaluate(0, [])
    if checkpoint:
        state = json.loads((Path(checkpoint) / "trainer_state.json").read_text())
        step = state["global_step"]
        if step == cfg.get("budget_change_step") and not (out / f"budget-baseline-{step:04d}.json").exists():
            trainer._load_from_checkpoint(checkpoint)
            evaluate(step, state["log_history"], budget_baseline=True)
            distributed.wait_for_everyone()
        if not (out / f"report-{step:04d}.pdf").exists():
            trainer._load_from_checkpoint(checkpoint)
            evaluate(step, state["log_history"])
    result = trainer.train(resume_from_checkpoint=checkpoint)
    if result.global_step != cfg.training.max_steps:
        raise RuntimeError(f"Unexpected final step {result.global_step}")
    trainer.save_model(str(out / "adapter"))
    if distributed.is_main_process:
        write_json(out / "training.json", trainer.state.log_history)


if __name__ == "__main__":
    main()
