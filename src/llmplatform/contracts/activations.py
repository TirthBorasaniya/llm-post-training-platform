"""Read the activations of a model with NNsight while it reads a prompt and an answer."""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from llmplatform.contracts.predict import chat_texts

# ============= Constants =============

# where a probe looks: the last token before the answer, where the model decides whether to quote,
# and the mean over the tokens of the answer
POSITIONS = ("before the answer", "over the answer")


# ============= Input =============


def token_pairs(
    tokenizer: Any, prompts: Sequence[str], answers: Sequence[str]
) -> list[tuple[list[int], int]]:
    """
    Return the tokens of every prompt with its answer, and where the answer starts.

    The end token of the answer is included, as a model writes it.
    """
    pairs = []
    for text, answer in zip(chat_texts(tokenizer, prompts), answers, strict=True):
        before = tokenizer(text, add_special_tokens=False)["input_ids"]
        after = tokenizer(answer, add_special_tokens=False)["input_ids"]
        pairs.append(([*before, *after, tokenizer.eos_token_id], len(before)))
    return pairs


def layer_numbers(depths: Sequence[float], count: int) -> list[int]:
    """Return the layer at every share of the depth, from 0 for the first one, each once."""
    return sorted({max(1, math.ceil(depth * count)) - 1 for depth in depths})


# ============= Reading =============


def decoder_layers(watched: Any, model: Any) -> Any:
    """Return the decoder layers of a model wrapped by NNsight, with or without an adapter."""
    from peft import PeftModel

    inner = watched.base_model.model if isinstance(model, PeftModel) else watched
    return inner.model.layers


def read_states(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    answers: Sequence[str],
    depths: Sequence[float],
    batch_tokens: int,
) -> np.ndarray:
    """
    Return what the decoder layers put out while a model reads each prompt and answer.

    Parameters
    ----------
    model : PreTrainedModel or PeftModel
        The model that reads. Its forward pass ends after the last layer that is needed.
    tokenizer : PreTrainedTokenizer
        Its tokenizer.
    prompts, answers : sequence of str
        User messages and answers. The answers can come from another model.
    depths : sequence of float
        Which layers, as shares of their number.
    batch_tokens : int
        Tokens in one forward pass, padding included.

    Returns
    -------
    states : np.ndarray
        Shape (answers, layers times ``POSITIONS``, width). For every layer the positions follow
        each other.
    """
    import nnsight
    import torch

    pairs = token_pairs(tokenizer, prompts, answers)
    numbers = layer_numbers(depths, int(model.config.num_hidden_layers))
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]))
    states = np.zeros(
        (len(pairs), len(numbers) * len(POSITIONS), int(model.config.hidden_size)), np.float32
    )
    watched = nnsight.NNsight(model.eval())
    layers = decoder_layers(watched, model)
    start = 0
    while start < len(order):
        # answers of similar length share a pass; the last one of a batch is the longest
        stop = start + 1
        while stop < len(order) and (stop + 1 - start) * len(pairs[order[stop]][0]) <= batch_tokens:
            stop += 1
        batch = order[start:stop]
        longest = len(pairs[batch[-1]][0])
        ids = torch.full((len(batch), longest), int(tokenizer.pad_token_id))
        mask = torch.zeros_like(ids)
        for row, index in enumerate(batch):
            tokens = pairs[index][0]
            ids[row, : len(tokens)] = torch.tensor(tokens)
            mask[row, : len(tokens)] = 1
        inputs = {"input_ids": ids.to(model.device), "attention_mask": mask.to(model.device)}
        with torch.no_grad(), watched.trace(**inputs, use_cache=False) as tracer:
            found = nnsight.save([layers[number].output for number in numbers])
            tracer.stop()
        for row, index in enumerate(batch):
            tokens, first = pairs[index]
            for place, hidden in enumerate(found):
                values = hidden[row, first - 1 : len(tokens)].float()
                both = torch.stack([values[0], values[1:].mean(dim=0)])
                states[index, 2 * place : 2 * place + 2] = both.cpu().numpy()
        start = stop
    return states
