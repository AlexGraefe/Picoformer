"""Chat on CPU or one GPU with a LoRA SFT checkpoint or a full instruction model."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import re
import sys

from picoformer.consolidate_checkpoint import consolidate_checkpoint, is_consolidated_model
from picoformer.vibe_check import load_cpu_model


def is_adapter(path: Path) -> bool:
    return (path / "adapter_config.json").is_file() and (
        (path / "adapter_model.safetensors").is_file() or (path / "adapter_model.bin").is_file()
    )


def _saved_model(path: Path) -> Path | None:
    for candidate in (path, path / "model", path / "model/consolidated"):
        if is_adapter(candidate) or is_consolidated_model(candidate):
            return candidate
    return None


def resolve_chat_checkpoint(path: Path) -> Path:
    """Accept an adapter, exported model, checkpoint, or run directory."""
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {path}")
    saved = _saved_model(path)
    if saved is not None:
        return saved
    # Select the latest complete model save, ignoring unfinished checkpoints.
    candidates = []
    for child in path.iterdir():
        # NeMo epoch_<E>_step_<S> or Hugging Face Trainer checkpoint-<S>.
        match = re.fullmatch(r"epoch_(\d+)_step_(\d+)|checkpoint-(\d+)", child.name)
        if match and child.is_dir() and (saved := _saved_model(child)) is not None:
            step = match[2] or match[3]
            candidates.append((int(step), int(match[1] or 0), saved))
    if candidates:
        return max(candidates)[2]
    # Full-model SFT saves can use the same sharded format as pretraining.
    checkpoint = path.parent if (path / ".hf_metadata").is_dir() else path
    if (checkpoint / "model/.hf_metadata/fqn_to_file_index_mapping.json").is_file():
        print(f"Consolidating full model: {checkpoint}", file=sys.stderr, flush=True)
        return consolidate_checkpoint(checkpoint)
    raise ValueError(f"No complete SFT checkpoint found in {path}. Pass an epoch_*_step_* "
                     "directory, an adapter directory, or a consolidated model.")


def load_base_model(source: str | Path, *, local_files_only: bool = True, device: str = "cpu",
                    load_in_4bit: bool = False):
    """Load float32 weights on CPU, or bfloat16 (optionally 4-bit NF4) weights on one GPU."""
    if device == "cpu":
        return load_cpu_model(source, local_files_only=local_files_only)
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kwargs = {}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        source, local_files_only=local_files_only, dtype=torch.bfloat16,
        device_map={"": device}, attn_implementation="sdpa", **kwargs,
    )
    return model.eval()


def load_chat_model(model_dir: Path, base_model: str | None = None, *, device: str = "cpu",
                    load_in_4bit: bool = False, use_adapter: bool = True):
    """Attach NeMo/PEFT adapters to the exact saved base model, or return the bare base model."""
    if not is_adapter(model_dir):
        if base_model is not None:
            raise ValueError("--base-model is only used when loading a LoRA adapter")
        if not use_adapter:
            raise ValueError("--no-adapter requires a LoRA adapter checkpoint; to chat with another "
                             "full model, pass its directory as the checkpoint")
        return load_base_model(model_dir, device=device, load_in_4bit=load_in_4bit)

    from peft import PeftModel
    from picoformer.finetune import resolve_model_source

    metadata = json.loads((model_dir / "adapter_config.json").read_text())
    source = base_model or metadata.get("base_model_name_or_path")
    if not source or source == "N/A":
        raise ValueError("Adapter has no base-model path; supply --base-model with the pretraining checkpoint")
    # A relative base path in NeMo's config is relative to the launch cwd.
    source, checkpoint = resolve_model_source(source)
    if checkpoint is not None:
        print(f"Consolidating base model: {checkpoint}", file=sys.stderr, flush=True)
        source = str(consolidate_checkpoint(checkpoint))
    print(f"Base model: {source}", file=sys.stderr, flush=True)
    base = load_base_model(source, local_files_only=Path(source).is_dir(), device=device,
                           load_in_4bit=load_in_4bit)
    if not use_adapter:
        print("Adapter disabled: chatting with the base model only", file=sys.stderr, flush=True)
        return base
    return PeftModel.from_pretrained(base, str(model_dir), is_trainable=False, local_files_only=True).eval()


def load_chat_tokenizer(model_dir: Path, override: str | None = None):
    from transformers import AutoTokenizer

    if override is None and not (model_dir / "tokenizer_config.json").is_file():
        raise ValueError("Checkpoint has no saved tokenizer; supply --tokenizer with the SFT tokenizer")
    source = override or str(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=Path(source).is_dir())
    if not tokenizer.chat_template:
        raise ValueError("Tokenizer has no chat template; --tokenizer must select the tokenizer used for SFT")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Chat tokenizer must define a pad or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def context_limit(model, tokenizer, requested: int | None) -> int:
    config = model.config
    config = getattr(config, "text_config", config)
    limits = [value for value in (getattr(config, "max_position_embeddings", None),
                                 getattr(config, "n_positions", None), tokenizer.model_max_length)
              if isinstance(value, int) and 0 < value < 1_000_000_000]
    if requested is not None:
        limits.append(requested)
    return min(limits) if limits else 4096


def prepare_turn(tokenizer, history: list[dict], user_text: str, token_budget: int):
    """Trim oldest complete exchanges while preserving the system and newest user turn."""
    messages = [*history, {"role": "user", "content": user_text}]
    first_turn = 1 if messages[0]["role"] == "system" else 0
    removed = 0
    while True:
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", enable_thinking=False,
        )
        if inputs["input_ids"].shape[1] <= token_budget:
            return messages, inputs, removed
        if len(messages) - first_turn <= 1:
            raise ValueError("Your message and system prompt exceed the context budget. "
                             "Shorten the message or reduce --max-new-tokens.")
        del messages[first_turn:first_turn + 2]
        removed += 1


def chat(model, tokenizer, *, max_new_tokens: int, max_context_tokens: int,
         temperature: float, top_p: float, top_k: int, repetition_penalty: float,
         system_prompt: str | None = None, has_adapter: bool = False) -> None:
    import torch
    from transformers import GenerationConfig, TextStreamer

    initial = [{"role": "system", "content": system_prompt}] if system_prompt else []
    history = initial.copy()
    eos = getattr(model.generation_config, "eos_token_id", None)
    eos = list(eos) if isinstance(eos, (tuple, list)) else ([] if eos is None else [eos])
    if tokenizer.eos_token_id is not None:
        eos.append(tokenizer.eos_token_id)
    if not eos:
        raise ValueError("Neither model nor tokenizer defines an EOS token for ending replies")
    sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k} if temperature > 0 else {}
    generation = GenerationConfig(
        max_new_tokens=max_new_tokens, do_sample=temperature > 0,
        repetition_penalty=repetition_penalty, use_cache=True,
        eos_token_id=list(dict.fromkeys(eos)), pad_token_id=tokenizer.pad_token_id,
        **sampling,
    )
    use_base = False
    print("Chat ready. /reset clears history; /quit exits; /help shows commands.")
    if has_adapter:
        print("LoRA adapter active. /base switches to the base model; /adapter switches back.")
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if text in {"/quit", "/exit"}:
            return
        if text in {"/reset", "/clear"}:
            history = initial.copy()
            print("Conversation cleared.")
            continue
        if text in {"/base", "/adapter"}:
            if not has_adapter:
                print("No LoRA adapter is loaded; the model cannot be switched.")
                continue
            use_base = text == "/base"
            print("Using the base model (adapter disabled)." if use_base else "Using the LoRA adapter.")
            continue
        if text == "/help":
            print("/reset or /clear: clear history; /quit or /exit: leave chat; Ctrl-D/Ctrl-C: exit.")
            if has_adapter:
                print("/base: disable the LoRA adapter; /adapter: re-enable it. "
                      f"(now: {'base model' if use_base else 'adapter'})")
            continue
        try:
            messages, inputs, removed = prepare_turn(tokenizer, history, text, max_context_tokens - max_new_tokens)
        except ValueError as exc:
            print(str(exc))
            continue
        if removed:
            print(f"[Removed {removed} oldest exchange(s) to fit the context.]", file=sys.stderr)
        print("Assistant: ", end="", flush=True)
        try:
            with torch.inference_mode(), model.disable_adapter() if use_base else nullcontext():
                output = model.generate(
                    **inputs.to(model.device), generation_config=generation,
                    streamer=TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True),
                )
        except KeyboardInterrupt:
            print("\nChat interrupted.")
            return
        answer_ids = output[0, inputs["input_ids"].shape[1]:]
        answer = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
        history = [*messages, {"role": "assistant", "content": answer}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=Path("/data/picoformerV2_sft"),
                        help="SFT run (latest epoch_*_step_* or checkpoint-N), checkpoint, adapter, or consolidated model (default: /data/picoformerV2_sft)")
    parser.add_argument("--no-adapter", action="store_true",
                        help="Load only the base model of a LoRA checkpoint (still uses the SFT tokenizer/chat template)")
    parser.add_argument("--base-model", help="Override the base model recorded in a LoRA adapter (e.g. after moving it)")
    parser.add_argument("--tokenizer", help="Override the saved SFT tokenizer with a directory or HF ID")
    parser.add_argument("--system-prompt", help="Optional system message")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-context-tokens", type=int, help="Optional context cap, including the reply")
    parser.add_argument("--temperature", type=float, default=0.8, help="0 selects greedy decoding")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--device", default="cpu",
                        help="cpu (float32, default) or one GPU such as cuda or cuda:1 (bfloat16)")
    parser.add_argument("--load-in-4bit", action="store_true",
                        help="With a GPU --device, load the base model as 4-bit NF4 (bitsandbytes), as in QLoRA")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.num_threads < 1:
        parser.error("--max-new-tokens and --num-threads must be positive")
    if args.max_context_tokens is not None and args.max_context_tokens <= args.max_new_tokens:
        parser.error("--max-context-tokens must exceed --max-new-tokens")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if not 0 < args.top_p <= 1 or args.top_k < 0:
        parser.error("--top-p must be in (0, 1] and --top-k must be nonnegative")
    if not math.isfinite(args.repetition_penalty) or args.repetition_penalty <= 0:
        parser.error("--repetition-penalty must be finite and positive")

    on_gpu = args.device != "cpu"
    if not on_gpu:
        if args.load_in_4bit:
            parser.error("--load-in-4bit requires a GPU --device")
        # Hide GPUs so CUDA-only kernels are never selected on CPU.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch

    if on_gpu:
        try:
            device = torch.device(args.device)
        except RuntimeError as exc:
            parser.error(f"invalid --device: {exc}")
        if device.type != "cuda" or not torch.cuda.is_available():
            parser.error("--device must be cpu or a CUDA device, and CUDA must be available")
        index = device.index if device.index is not None else torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            parser.error(f"--device {args.device} not found ({torch.cuda.device_count()} GPU(s) visible)")
        args.device = f"cuda:{index}"

    torch.set_num_threads(args.num_threads)
    torch.set_num_interop_threads(1)
    try:
        model_dir = resolve_chat_checkpoint(args.checkpoint)
        precision = "4-bit NF4" if args.load_in_4bit else "bfloat16" if on_gpu else "float32"
        print(f"Loading on {args.device} ({precision}): {model_dir}", file=sys.stderr, flush=True)
        tokenizer = load_chat_tokenizer(model_dir, args.tokenizer)
        model = load_chat_model(model_dir, args.base_model, device=args.device, load_in_4bit=args.load_in_4bit,
                                use_adapter=not args.no_adapter)
        limit = context_limit(model, tokenizer, args.max_context_tokens)
        if args.max_new_tokens >= limit:
            raise ValueError(f"--max-new-tokens must be below the model's context limit ({limit})")
        chat(model, tokenizer, max_new_tokens=args.max_new_tokens, max_context_tokens=limit,
             temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
             repetition_penalty=args.repetition_penalty, system_prompt=args.system_prompt,
             has_adapter=is_adapter(model_dir) and not args.no_adapter)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
