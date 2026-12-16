import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from picoformer.vibe_chat import (
    chat, context_limit, load_chat_model, load_chat_tokenizer, main,
    prepare_turn, resolve_chat_checkpoint,
)


def make_tokenizer():
    vocabulary = {word: i for i, word in enumerate(
        ["[UNK]", "[PAD]", "[EOS]", "system", "user", "assistant", "Hi", "Hello", "Again", "Yes", "Be", "brief"]
    )}
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                       pad_token="[PAD]", eos_token="[EOS]", model_max_length=128)
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' + eos_token + ' ' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ 'assistant ' }}{% endif %}"
    )
    return tokenizer


class VibeChatTest(unittest.TestCase):
    def test_loads_real_lora_weights_and_checkpoint_tokenizer(self):
        from peft import LoraConfig, get_peft_model

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_dir = root / "base"
            base = LlamaForCausalLM(LlamaConfig(
                vocab_size=12, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128,
                bos_token_id=None, eos_token_id=2, pad_token_id=1,
            )).eval()
            base.save_pretrained(base_dir)
            base.name_or_path = str(base_dir)
            adapted = get_peft_model(base, LoraConfig(r=2, lora_alpha=4,
                                      target_modules=["q_proj", "v_proj", "lm_head"], task_type="CAUSAL_LM"))
            with torch.no_grad():
                for name, value in adapted.named_parameters():
                    if "lora_B" in name:
                        value.fill_(0.125)
            adapted.eval()
            checkpoint = root / "sft/epoch_0_step_9/model"
            adapted.save_pretrained(checkpoint)
            tokenizer = make_tokenizer()
            tokenizer.save_pretrained(checkpoint)
            # NeMo writes the same HF PEFT keys, including base_model.model.*.
            self.assertEqual(json.loads((checkpoint / "adapter_config.json").read_text())["base_model_name_or_path"], str(base_dir))
            selected = resolve_chat_checkpoint(root / "sft")
            loaded = load_chat_model(selected)
            tokens = torch.tensor([[4, 6, 2, 5]])
            with torch.inference_mode():
                torch.testing.assert_close(loaded(tokens).logits, adapted(tokens).logits)
                output = loaded.generate(tokens, max_new_tokens=2, do_sample=False)
            self.assertGreater(output.shape[1], tokens.shape[1])
            self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
            self.assertEqual(load_chat_tokenizer(selected).chat_template, tokenizer.chat_template)
            self.assertEqual(context_limit(loaded, tokenizer, 64), 64)

    def test_selects_latest_complete_checkpoint_and_accepts_model_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for step in (9, 100):
                path = root / f"epoch_0_step_{step}/model"
                path.mkdir(parents=True)
                (path / "adapter_config.json").write_text("{}")
                (path / "adapter_model.safetensors").touch()
            unfinished = root / "epoch_0_step_101/model"
            unfinished.mkdir(parents=True)
            (unfinished / "adapter_config.json").write_text("{}")
            expected = root / "epoch_0_step_100/model"
            self.assertEqual(resolve_chat_checkpoint(root), expected)
            self.assertEqual(resolve_chat_checkpoint(expected.parent), expected)
            self.assertEqual(resolve_chat_checkpoint(expected), expected)
            with self.assertRaisesRegex(ValueError, "No complete SFT"):
                resolve_chat_checkpoint(unfinished.parent)

        # Hugging Face Trainer runs: numeric (not lexicographic) latest checkpoint-N.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for step in (200, 1000):
                path = root / f"checkpoint-{step}"
                path.mkdir()
                (path / "adapter_config.json").write_text("{}")
                (path / "adapter_model.safetensors").touch()
            self.assertEqual(resolve_chat_checkpoint(root), root / "checkpoint-1000")

    def test_context_removes_whole_turns_and_preserves_system_and_current_user(self):
        tokenizer = make_tokenizer()
        history = [{"role": "system", "content": "Be brief"},
                   {"role": "user", "content": "Hi " * 10},
                   {"role": "assistant", "content": "Hello " * 10}]
        messages, inputs, removed = prepare_turn(tokenizer, history, "Again", 10)
        self.assertEqual(removed, 1)
        self.assertEqual(messages, [history[0], {"role": "user", "content": "Again"}])
        self.assertEqual(len(history), 3)
        self.assertLessEqual(inputs.input_ids.shape[1], 10)
        with self.assertRaisesRegex(ValueError, "exceed the context"):
            prepare_turn(tokenizer, history, "Again " * 50, 10)

    def test_chat_history_reset_and_eos_stopping_configuration(self):
        tokenizer = make_tokenizer()
        model = LlamaForCausalLM(LlamaConfig(vocab_size=12, hidden_size=16, intermediate_size=32,
                                            num_hidden_layers=1, num_attention_heads=2,
                                            eos_token_id=2, pad_token_id=1))
        prompts = []
        original = tokenizer.apply_chat_template

        def capture(messages, **kwargs):
            prompts.append(messages)
            return original(messages, **kwargs)

        def generate(**kwargs):
            generation = kwargs["generation_config"]
            self.assertEqual(generation.eos_token_id, [2])
            self.assertFalse(generation.do_sample)
            self.assertTrue(kwargs["streamer"].skip_prompt)
            return torch.cat([kwargs["input_ids"], torch.tensor([[9, 2]])], dim=1)

        with patch("builtins.input", side_effect=["", "/help", "Hi", "Again", "/reset", "Hi", "/quit"]), patch.object(tokenizer, "apply_chat_template", side_effect=capture), patch.object(model, "generate", side_effect=generate), contextlib.redirect_stdout(io.StringIO()):
            chat(model, tokenizer, max_new_tokens=8, max_context_tokens=128,
                 temperature=0, top_p=0.95, top_k=20, repetition_penalty=1,
                 system_prompt="Be brief")
        self.assertEqual([message["role"] for message in prompts[1]], ["system", "user", "assistant", "user"])
        self.assertEqual(prompts[1][2]["content"], "Yes")
        self.assertEqual(prompts[0], prompts[2])

    def test_missing_tokenizer_template_and_invalid_options_fail_clearly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaisesRegex(ValueError, "no saved tokenizer"):
                load_chat_tokenizer(path)
            tokenizer = make_tokenizer()
            tokenizer.chat_template = None
            tokenizer.save_pretrained(path)
            with self.assertRaisesRegex(ValueError, "no chat template"):
                load_chat_tokenizer(path)
        for flags in (["--max-new-tokens", "0"], ["--temperature", "nan"], ["--top-p", "2"],
                      ["--num-threads", "0"], ["--max-context-tokens", "10"], ["--load-in-4bit"],
                      ["--device", "tpu"], ["--device", "cuda:99"]):
            with self.subTest(flags=flags), patch("sys.argv", ["vibe_chat", *flags]), patch("picoformer.vibe_chat.load_chat_model") as load, contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main()
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
