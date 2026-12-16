import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf
import torch

from picoformer.finetune import build_automodel_config, main, resolve_model_source


CONFIG = Path(__file__).resolve().parents[1] / "config/finetune_lora.yaml"


class FinetuneTest(unittest.TestCase):
    def test_dataset_presets_and_explicit_split_overrides(self):
        source = OmegaConf.load(CONFIG)
        mixed = build_automodel_config(source)
        self.assertTrue(mixed.dataset._target_.endswith(".BalancedChatDataset"))
        self.assertEqual(mixed.dataset.path_or_dataset_id, "HuggingFaceTB/everyday-conversations-llama3.1-2k")
        self.assertEqual(mixed.dataset.secondary_path, "pookie3000/trump-interviews")
        self.assertEqual(mixed.dataset.secondary_split, "train")
        self.assertEqual(mixed.dataset.seed, source.training.seed)
        self.assertTrue(mixed.validation_dataset._target_.endswith(".ChatDataset"))
        self.assertNotIn("secondary_path", mixed.validation_dataset)
        source.dataset.path = "HuggingFaceTB/everyday-conversations-llama3.1-2k"
        hf = build_automodel_config(source)
        self.assertEqual(hf.dataset.split, "train_sft")
        self.assertEqual(hf.validation_dataset.split, "test_sft")

        source.dataset.path = "pookie3000/trump-interviews"
        trump = build_automodel_config(source)
        self.assertEqual(trump.dataset.path_or_dataset_id, source.dataset.path)
        self.assertEqual(trump.dataset.split, "train[:90%]")
        self.assertEqual(trump.validation_dataset.split, "train[90%:]")
        self.assertEqual(trump.validation_dataset.path_or_dataset_id, source.dataset.path)
        self.assertFalse(trump.validation_dataloader.shuffle)
        source.dataset.path = "kd13/EngineeringConcepts-Instruct-v1"
        engineering = build_automodel_config(source)
        self.assertTrue(engineering.dataset._target_.endswith(".ChatDataset"))
        self.assertEqual(engineering.dataset.split, "train[:95%]")
        self.assertEqual(engineering.validation_dataset.split, "train[95%:]")
        self.assertEqual(engineering.validation_dataset.path_or_dataset_id, source.dataset.path)

        source.dataset.path = "pookie3000/trump-interviews"
        source.dataset.train_split = "train[:80%]"
        source.dataset.validation_split = "train[80%:]"
        split = build_automodel_config(source)
        self.assertEqual(split.dataset.split, "train[:80%]")
        self.assertEqual(split.validation_dataset.split, "train[80%:]")
        source.dataset.validation_split = None
        disabled = build_automodel_config(source)
        self.assertNotIn("validation_dataset", disabled)
        self.assertNotIn("validation_dataloader", disabled)

    def test_dataset_cli_replaces_incompatible_yaml_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "source.yaml"
            output = Path(directory) / "nemo.yaml"
            source = OmegaConf.load(CONFIG)
            source.dataset.format = "instruction"
            source.dataset.column_mapping = {"question": "prompt", "answer": "completion"}
            source.dataset.validation_path = "old-validation.jsonl"
            source.dataset.validation_split = "test_sft"
            OmegaConf.save(source, config)
            for option, dataset_id, train_split in (
                ("mixed", "HuggingFaceTB/everyday-conversations-llama3.1-2k", "train_sft"),
                ("hf", "HuggingFaceTB/everyday-conversations-llama3.1-2k", "train_sft"),
                ("pookie3000/trump-interviews", "pookie3000/trump-interviews", "train[:90%]"),
                ("kd13/EngineeringConcepts-Instruct-v1", "kd13/EngineeringConcepts-Instruct-v1", "train[:95%]"),
            ):
                with self.subTest(option=option), patch.object(sys, "argv", [
                    "finetune", "--config", str(config), "--dataset", option,
                    "--output-config", str(output), "--dry-run",
                ]), patch("picoformer.finetune.subprocess.run") as run:
                    main()
                    run.assert_not_called()
                    cfg = OmegaConf.load(output)
                    self.assertEqual(cfg.dataset.path_or_dataset_id, dataset_id)
                    self.assertEqual(cfg.dataset.split, train_split)
                    target = ".BalancedChatDataset" if option == "mixed" else ".ChatDataset"
                    self.assertTrue(cfg.dataset._target_.endswith(target))
                    self.assertNotIn("column_mapping", cfg.dataset)
                    self.assertEqual(cfg.validation_dataset.path_or_dataset_id, dataset_id)
                    # Presets with only a train split hold out its complementary tail.
                    self.assertEqual(cfg.validation_dataset.split, "test_sft" if option in {"hf", "mixed"}
                                     else train_split.replace("[:", "[").replace("%]", "%:]"))

    def test_native_config_and_cosine_use_actual_accumulated_epoch_length(self):
        from nemo_automodel.components.config.loader import ConfigNode
        from nemo_automodel.recipes._typed_config import RecipeConfig

        source = OmegaConf.load(CONFIG)
        source.training.micro_batch_size = 1
        before = OmegaConf.to_yaml(source)
        for world, epoch_length in ((1, 3), (2, 3), (4, 2)):
            cfg = build_automodel_config(source, world)
            native = RecipeConfig(ConfigNode(OmegaConf.to_container(cfg)))
            # 35 examples: NeMo's distributed sampler drops the rank remainder;
            # the dataloader and StepScheduler retain partial final batches.
            samples_per_rank = 35 // world
            loader = torch.utils.data.DataLoader(list(range(samples_per_rank)), batch_size=1)
            steps = native.step_scheduler.build(loader, world, 1)
            self.assertEqual(steps.grad_acc_steps, 16 // world)
            self.assertEqual(steps.epoch_len, epoch_length)
            self.assertEqual(steps.max_steps, source.training.epochs * epoch_length)
            optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=cfg.optimizer.lr)
            scheduler = native.lr_scheduler.build(optimizer, steps)[0]
            scheduler.step(steps.max_steps // 2)
            middle_lr = optimizer.param_groups[0]["lr"]
            self.assertGreater(middle_lr, 0)
            self.assertLess(middle_lr, cfg.optimizer.lr)
            scheduler.step(steps.max_steps - steps.max_steps // 2)
            self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0)
            self.assertEqual(cfg.dataloader.batch_size, cfg.validation_dataloader.batch_size)
            self.assertEqual(native.peft.instantiate().dim, source.lora.rank)
            self.assertIsNotNone(native.optimizer)
            self.assertIsNotNone(native.loss_fn)
            self.assertIsNotNone(native.checkpoint)
        self.assertEqual(OmegaConf.to_yaml(source), before)

    def test_lora_selection_and_only_adapters_update(self):
        from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules

        for targets, exclusions, expected in (
            ("all", [], {"block.q_proj", "block.v_proj", "lm_head"}),
            (["q_proj"], [], {"block.q_proj"}),
            (["*.v_proj"], [], {"block.v_proj"}),
            ("all", ["q_proj", "lm_head"], {"block.v_proj"}),
        ):
            with self.subTest(targets=targets, exclusions=exclusions):
                source = OmegaConf.load(CONFIG)
                source.lora.target_modules = targets
                source.lora.exclude_modules = exclusions
                cfg = build_automodel_config(source)
                peft = OmegaConf.to_container(cfg.peft)
                peft.pop("_target_")
                model = torch.nn.Module()
                model.block = torch.nn.ModuleDict({"q_proj": torch.nn.Linear(4, 4), "v_proj": torch.nn.Linear(4, 4)})
                model.lm_head = torch.nn.Linear(4, 4)
                model.norm = torch.nn.LayerNorm(4)
                original = {name: value.detach().clone() for name, value in model.named_parameters()}
                self.assertEqual(apply_lora_to_linear_modules(model, PeftConfig(**peft)), len(expected))
                adapted = {name for name, module in model.named_modules() if hasattr(module, "lora_A")}
                self.assertEqual(adapted, expected)
                optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
                x = torch.randn(2, 4)
                y = model.lm_head(model.block.v_proj(model.block.q_proj(model.norm(x))))
                y.square().mean().backward()
                optimizer.step()
                for name, value in model.named_parameters():
                    if name in original:
                        self.assertFalse(value.requires_grad)
                        torch.testing.assert_close(value, original[name], rtol=0, atol=0)
                self.assertTrue(any(p.detach().abs().sum() > 0 for n, p in model.named_parameters() if "lora_B" in n))

    def test_chat_dataset_multiturn_mask_shift_and_padding(self):
        from nemo_automodel.components.config.loader import ConfigNode
        from nemo_automodel.components.datasets.utils import default_collater
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        vocab = {word: idx for idx, word in enumerate(["[UNK]", "[PAD]", "[EOS]", "user", "assistant", "Hi", "Hello", "Again", "Yes"])}
        backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
        tokenizer.chat_template = (
            "{% for message in messages %}{{ message['role'] + ' ' }}"
            "{% if message['role'] == 'assistant' %}{% generation %}"
            "{{ message['content'] + ' ' + eos_token }}{% endgeneration %}{{ ' ' }}"
            "{% else %}{{ message['content'] + ' ' }}{% endif %}{% endfor %}"
        )
        rows = [{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
                              {"role": "user", "content": "Again"}, {"role": "assistant", "content": "Yes"}]},
                {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chat.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows))
            source = OmegaConf.load(CONFIG)
            source.dataset.path = str(path)
            source.dataset.validation_split = None
            cfg = build_automodel_config(source)
            self.assertNotIn("validation_dataset", cfg)
            node = ConfigNode(OmegaConf.to_container(cfg.dataset))
            ds = node.instantiate(tokenizer=tokenizer)
            first = ds[0]
            supervised = [x for x in first["labels"] if x != -100]
            self.assertEqual(supervised, [vocab["Hello"], vocab["[EOS]"], vocab["Yes"], vocab["[EOS]"]])
            for index, label in enumerate(first["labels"][:-1]):
                if label != -100:
                    self.assertEqual(label, first["input_ids"][index + 1])
            batch = default_collater([copy.deepcopy(first), ds[1]])
            self.assertEqual(tuple(batch["input_ids"].shape), (2, len(first["input_ids"])))
            self.assertTrue(torch.all(batch["labels"][1, len(ds[1]["labels"]):] == -100))

            # Trump interviews use conversations with role/content turns.
            conversations = Path(directory) / "conversations.jsonl"
            conversations.write_text("\n".join(json.dumps({"conversations": row["messages"]}) for row in rows))
            source.dataset.path = str(conversations)
            converted = ConfigNode(OmegaConf.to_container(build_automodel_config(source).dataset)).instantiate(tokenizer=tokenizer)
            self.assertEqual(converted[0], first)
            self.assertEqual(converted[1], ds[1])

            # Engineering concepts uses single-turn user/assistant columns, both
            # as parsed JSONL rows and as an HF Dataset (Hub/Parquet loading).
            from datasets import Dataset
            single = [{"domain": "x", "user": "Hi", "assistant": "Hello"}]
            columns = Path(directory) / "single.jsonl"
            columns.write_text(json.dumps(single[0]))
            parquet_dir = Path(directory) / "single_parquet"
            parquet_dir.mkdir()
            Dataset.from_list(single).to_parquet(parquet_dir / "train.parquet")
            for single_path in (columns, parquet_dir):
                source.dataset.path = str(single_path)
                single_ds = ConfigNode(OmegaConf.to_container(build_automodel_config(source).dataset)).instantiate(tokenizer=tokenizer)
                self.assertEqual(len(single_ds), 1)
                self.assertEqual(single_ds[0], ds[1])
            source.dataset.path = str(conversations)

            # Mix after filtering: one normal row and three eligible Trump rows
            # must produce three of each, with the normal row repeated.
            mixed_source = OmegaConf.load(CONFIG)
            mixed_node = ConfigNode(OmegaConf.to_container(build_automodel_config(mixed_source).dataset))
            normal_rows = [rows[0]]
            trump_rows = [
                {"conversations": rows[1]["messages"]} for _ in range(3)
            ] + [{"conversations": [{"role": "user", "content": "Hi"}]}]
            with patch("nemo_automodel.components.datasets.llm.chat_dataset._load_openai_messages",
                       side_effect=[normal_rows, trump_rows, normal_rows, trump_rows]) as load:
                balanced = mixed_node.instantiate(tokenizer=tokenizer)
                repeated = mixed_node.instantiate(tokenizer=tokenizer)
            self.assertEqual(load.call_args_list[0].kwargs["split"], "train_sft")
            self.assertEqual(load.call_args_list[1].kwargs["split"], "train")
            self.assertEqual(len(balanced), 6)
            self.assertEqual(balanced.dataset, repeated.dataset)
            self.assertEqual(sum("messages" in row for row in balanced.dataset), 3)
            self.assertEqual(sum("conversations" in row for row in balanced.dataset), 3)
            for index, row in enumerate(balanced.dataset):
                self.assertEqual(balanced[index], ds[0 if "messages" in row else 1])
            mixed_batch = default_collater([balanced[index] for index in range(len(balanced))])
            self.assertEqual(mixed_batch["input_ids"].shape[0], 6)

            # Prompt-only records occur in the real Trump interviews dataset.
            from datasets import Dataset
            from picoformer.datasets.chat import ChatDataset

            mixed_rows = [
                {"conversations": [{"role": "user", "content": "Hi"}]},
                *[{"conversations": row["messages"]} for row in rows],
                {"conversations": []},
            ]
            for raw in (mixed_rows, Dataset.from_list(mixed_rows)):
                with patch("nemo_automodel.components.datasets.llm.chat_dataset._load_openai_messages", return_value=raw), self.assertLogs("picoformer.datasets.chat", level="WARNING") as logs:
                    filtered = ChatDataset("unused", tokenizer, seq_length=1024, truncation=True)
                self.assertIn("Removed 2 chat rows", logs.output[0])
                self.assertEqual(len(filtered), 2)
                self.assertEqual(filtered[0], first)
                self.assertEqual(filtered[1], ds[1])
            with patch("nemo_automodel.components.datasets.llm.chat_dataset._load_openai_messages", return_value=mixed_rows[:1]), self.assertRaisesRegex(ValueError, "no conversations containing an assistant"):
                ChatDataset("unused", tokenizer)
            with patch("nemo_automodel.components.datasets.llm.chat_dataset._load_openai_messages", return_value=[{"messages": [{"role": "invalid"}]}]), self.assertRaisesRegex(ValueError, "Unsupported role"):
                ChatDataset("unused", tokenizer)

            # Templates without generation tags use NeMo's multi-turn fallback;
            # assistant headers are supervised too, but user content stays masked.
            tokenizer.chat_template = tokenizer.chat_template.replace("{% generation %}", "").replace("{% endgeneration %}", "")
            fallback = ds[0]
            fallback_labels = [x for x in fallback["labels"] if x != -100]
            self.assertNotIn(vocab["Hi"], fallback_labels)
            self.assertNotIn(vocab["Again"], fallback_labels)
            self.assertIn(vocab["Hello"], fallback_labels)
            self.assertIn(vocab["Yes"], fallback_labels)

            source.dataset.format = "instruction"
            source.dataset.column_mapping = {"question": "prompt", "answer": "completion"}
            instruction = ConfigNode(OmegaConf.to_container(build_automodel_config(source).dataset))
            with patch("nemo_automodel.components.datasets.llm.column_mapped_text_instruction_dataset._load_dataset",
                       return_value=[{"prompt": "Hi", "completion": "Hello"}]):
                mapped = instruction.instantiate(tokenizer=tokenizer)
            labels = [x for x in mapped[0]["labels"] if x != -100]
            self.assertIn(vocab["Hello"], labels)
            self.assertNotIn(vocab["Hi"], labels)
            with self.assertRaisesRegex(ValueError, "separate files"):
                source.dataset.validation_split = "test"
                build_automodel_config(source)

    def test_invalid_or_ambiguous_settings_fail(self):
        for key, value in (("training.batch_size", 15), ("training.epochs", 1.5),
                           ("training.learning_rate", float("nan")), ("training.micro_batch_size", 0),
                           ("training.batch_size", True), ("training.min_lr_ratio", 2),
                           ("lora.dropout", 1), ("lora.target_modules", []),
                           ("dataset.format", "instruction"), ("dataset.name", "unsupported"),
                           ("training.global_batch_size", 32), ("optimizer.lr", 0.001)):
            with self.subTest(key=key):
                source = OmegaConf.load(CONFIG)
                OmegaConf.update(source, key, value)
                with self.assertRaises(ValueError):
                    build_automodel_config(source, 2)

    def test_instruction_mapping_and_dry_run(self):
        source = OmegaConf.load(CONFIG)
        source.dataset.path = "HuggingFaceTB/everyday-conversations-llama3.1-2k"
        source.dataset.format = "instruction"
        source.dataset.column_mapping = {"question": "prompt", "answer": "completion"}
        cfg = build_automodel_config(source)
        self.assertTrue(cfg.dataset.use_hf_chat_template)
        self.assertEqual(cfg.dataset.column_mapping.question, "prompt")
        self.assertEqual(cfg.validation_dataset.column_mapping.answer, "completion")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nemo.yaml"
            with patch.object(sys, "argv", ["finetune", "--config", str(CONFIG), "--output-config", str(output), "--dry-run"]), patch("picoformer.finetune.subprocess.run") as run:
                main()
            run.assert_not_called()
            self.assertTrue(OmegaConf.load(output).peft.match_all_linear)

    def test_launch_and_resume_pass_the_generated_config(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nemo.yaml"
            checkpoint = Path(directory) / "epoch_0_step_1"
            checkpoint.mkdir()
            argv = ["finetune", "--config", str(CONFIG), "--output-config", str(output),
                    "--nproc-per-node", "2", "--resume-from", str(checkpoint)]
            with patch.object(sys, "argv", argv), patch("picoformer.finetune.subprocess.run") as run:
                main()
            self.assertEqual(run.call_args.args[0][1:], [str(output), "--nproc-per-node", "2"])
            self.assertTrue(run.call_args.kwargs["check"])
            generated = OmegaConf.load(output)
            self.assertEqual(generated.checkpoint.restore_from, str(checkpoint.resolve()))
            self.assertEqual(generated.model.pretrained_model_name_or_path, "HuggingFaceTB/SmolLM2-135M-Instruct")

    def test_model_override_and_outputs_follow_checkpoint_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "pretraining/model/consolidated"
            model.mkdir(parents=True)
            (model / "config.json").write_text("{}")
            (model / "model.safetensors").touch()
            source = OmegaConf.load(CONFIG)
            source.checkpoint.checkpoint_dir = str(root / "sft")
            input_config = root / "finetune.yaml"
            OmegaConf.save(source, input_config)
            argv = ["finetune", "--config", str(input_config), "--model", str(model), "--dry-run"]
            with patch.object(sys, "argv", argv), patch("picoformer.finetune.subprocess.run") as run:
                main()
            run.assert_not_called()
            generated = OmegaConf.load(root / "sft/automodel.yaml")
            self.assertEqual(generated.model.pretrained_model_name_or_path, str(model.resolve()))
            self.assertEqual(generated.dataset.tokenizer.pretrained_model_name_or_path,
                             "HuggingFaceTB/SmolLM2-135M-Instruct")
            self.assertEqual(OmegaConf.load(input_config).model.pretrained_model_name_or_path,
                             source.model.pretrained_model_name_or_path)

    def make_raw_checkpoint(self, root):
        checkpoint = root / "epoch_0_step_499"
        metadata = checkpoint / "model/.hf_metadata"
        metadata.mkdir(parents=True)
        (metadata / "fqn_to_file_index_mapping.json").write_text('{"weight": 1}')
        (metadata / "config.json").write_text("{}")
        (checkpoint / "model/shard-00000.safetensors").touch()
        return checkpoint

    def test_raw_checkpoint_is_exported_before_launch_and_export_is_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = self.make_raw_checkpoint(root)
            exported = checkpoint / "model/consolidated"
            generated = root / "sft.yaml"

            def export(path):
                self.assertEqual(path, checkpoint)
                exported.mkdir()
                (exported / "config.json").write_text("{}")
                (exported / "model.safetensors").touch()
                return exported

            argv = ["finetune", "--config", str(CONFIG), "--model", str(checkpoint),
                    "--output-config", str(generated)]
            with patch.object(sys, "argv", argv), patch("picoformer.finetune.consolidate_checkpoint", side_effect=export) as consolidate, patch("picoformer.finetune.subprocess.run") as run:
                main()
                consolidate.assert_called_once_with(checkpoint)
                run.assert_called_once()
            self.assertEqual(OmegaConf.load(generated).model.pretrained_model_name_or_path, str(exported))
            self.assertTrue((checkpoint / "model/shard-00000.safetensors").is_file())
            for source in (checkpoint, checkpoint / "model", exported):
                with self.subTest(source=source), patch.object(sys, "argv", [*argv[:4], str(source), *argv[5:]]), patch("picoformer.finetune.consolidate_checkpoint") as consolidate, patch("picoformer.finetune.subprocess.run"):
                    main()
                    consolidate.assert_not_called()

    def test_yaml_raw_model_directory_dry_run_plans_export_without_writing_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = self.make_raw_checkpoint(root)
            source = OmegaConf.load(CONFIG)
            source.model.pretrained_model_name_or_path = str(checkpoint / "model")
            source.tokenizer.pretrained_model_name_or_path = None
            source.checkpoint.checkpoint_dir = str(root / "sft")
            config = root / "input.yaml"
            OmegaConf.save(source, config)
            with patch.object(sys, "argv", ["finetune", "--config", str(config), "--dry-run"]), patch("picoformer.finetune.consolidate_checkpoint") as consolidate, patch("picoformer.finetune.subprocess.run") as run:
                main()
            consolidate.assert_not_called()
            run.assert_not_called()
            exported = checkpoint / "model/consolidated"
            self.assertFalse(exported.exists())
            generated = OmegaConf.load(root / "sft/automodel.yaml")
            self.assertEqual(generated.model.pretrained_model_name_or_path, str(exported))
            self.assertEqual(generated.dataset.tokenizer.pretrained_model_name_or_path, str(exported))

    def test_invalid_checkpoint_and_failed_export_prevent_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            incomplete = root / "incomplete"
            incomplete.mkdir()
            (incomplete / "config.json").write_text("{}")
            for source in (incomplete, root / "missing", incomplete / "config.json"):
                with self.subTest(source=source), self.assertRaises(ValueError):
                    resolve_model_source(str(source))
            self.assertEqual(resolve_model_source("org/model"), ("org/model", None))
            checkpoint = self.make_raw_checkpoint(root)
            output = root / "sft.yaml"
            argv = ["finetune", "--config", str(CONFIG), "--model", str(checkpoint), "--output-config", str(output)]
            with patch.object(sys, "argv", argv), patch("picoformer.finetune.consolidate_checkpoint", side_effect=RuntimeError("incomplete export")), patch("picoformer.finetune.subprocess.run") as run, self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 2)
            run.assert_not_called()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
