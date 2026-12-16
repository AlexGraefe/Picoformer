"""Chat SFT datasets with prompt-only rows removed before sampling."""

import logging
import random

from nemo_automodel.components.datasets.llm.chat_dataset import (
    ChatDataset as NeMoChatDataset,
    _conversations_to_messages,
    _normalize_messages,
)


def _single_turn_messages(row: dict) -> dict:
    return {"messages": [{"role": "user", "content": row["user"]},
                         {"role": "assistant", "content": row["assistant"]}]}


class ChatDataset(NeMoChatDataset):
    """Keep only conversations containing an assistant training target.

    Besides ``messages``/``conversations`` rows, single-turn rows with ``user``
    and ``assistant`` columns are converted to chat messages.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        columns = getattr(self.dataset, "column_names", None)
        if columns is not None:
            if not {"messages", "conversations"} & set(columns) and {"user", "assistant"} <= set(columns):
                self.dataset = self.dataset.map(_single_turn_messages, remove_columns=columns)
        else:
            self.dataset = [
                _single_turn_messages(row) if "messages" not in row and "conversations" not in row
                and "user" in row and "assistant" in row else row
                for row in self.dataset
            ]
        keep = []
        for index, row in enumerate(self.dataset):
            messages = row.get("messages")
            if messages is None and row.get("conversations") is not None:
                messages = _conversations_to_messages(row["conversations"])
            if not isinstance(messages, list):
                raise ValueError(f"Chat row {index} must contain a messages or conversations list")
            # Validate first: malformed rows must not silently disappear.
            messages = _normalize_messages(messages)
            if any(message["role"] == "assistant" for message in messages):
                keep.append(index)
        removed = len(self.dataset) - len(keep)
        if not keep:
            raise ValueError("Chat dataset has no conversations containing an assistant message")
        if removed:
            logging.getLogger(__name__).warning(
                "Removed %d chat rows without an assistant message; keeping %d rows for SFT",
                removed, len(keep),
            )
            if hasattr(self.dataset, "select"):
                self.dataset = self.dataset.select(keep)
            else:
                self.dataset = [self.dataset[index] for index in keep]


class BalancedChatDataset(ChatDataset):
    """Mix two filtered chat sources equally, cycling the smaller source.

    Each epoch has twice the larger source's size. Balancing is by conversation,
    not token count; the training sampler reshuffles examples each epoch.
    """

    def __init__(self, path_or_dataset_id, tokenizer, *, secondary_path,
                 secondary_split="train", seed=42, **kwargs):
        super().__init__(path_or_dataset_id, tokenizer, **kwargs)
        secondary_kwargs = {**kwargs, "split": secondary_split, "name": None}
        secondary = ChatDataset(secondary_path, tokenizer, **secondary_kwargs)
        sources = (self.dataset, secondary.dataset)
        count = max(map(len, sources))
        rng = random.Random(seed)
        rows = []
        for source in sources:
            indices = list(range(len(source)))
            rng.shuffle(indices)
            rows.extend(source[indices[index % len(indices)]] for index in range(count))
        rng.shuffle(rows)
        self.dataset = rows
        logging.getLogger(__name__).info(
            "Balanced chat mix: %d conversations per source (%d total), from %d and %d eligible rows",
            count, len(rows), len(sources[0]), len(sources[1]),
        )
