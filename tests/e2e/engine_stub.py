"""Stand-in for the ``vllm`` package that generates with Transformers on a CPU.

``install`` writes it as a package that the trainer finds and drives through its own vLLM code:
weights are sent by parameter name, prompts are token ids, and every sampled token comes back with
its log probability. Each call is appended to the file named by ``ENGINE_STUB_LOG``.
"""

import json
import os
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from typing import Any

__version__ = "0.32.0"
Logprob = namedtuple("Logprob", ["logprob", "rank"])


def install(folder: Path) -> None:
    """Write the package and its metadata below ``folder``, for ``PYTHONPATH``."""
    source = Path(__file__).read_text(encoding="utf-8")
    files = {
        "vllm/__init__.py": source,
        "vllm/sampling_params.py": "StructuredOutputsParams = dict\n",
        "vllm/utils/__init__.py": "",
        "vllm/utils/network_utils.py": "get_ip = None\n",
        "vllm/distributed/__init__.py": "",
        "vllm/distributed/weight_transfer/__init__.py": "",
        "vllm/distributed/weight_transfer/nccl_common.py": "trainer_init = None\n",
        "vllm/distributed/weight_transfer/packed_tensor.py": (
            "packed_nccl_broadcast_producer = None\n"
        ),
        "vllm/distributed/weight_transfer/nccl_engine.py": (
            "NCCLTrainerSendWeightsArgs = NCCLWeightTransferEngine = None\n"
        ),
        f"vllm-{__version__}.dist-info/METADATA": (
            f"Metadata-Version: 2.1\nName: vllm\nVersion: {__version__}\n"
        ),
    }
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def record(kind: str, **values: Any) -> None:
    """Append one call to the log."""
    with open(os.environ["ENGINE_STUB_LOG"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"kind": kind, **values}) + "\n")


class SamplingParams:
    """Keeps the options it is given."""

    def __init__(self, **options: Any) -> None:
        self.options = options


class RequestOutput:
    """The tokens, text, and log probabilities of one answer."""

    def __init__(
        self, prompt: list[int], tokens: list[int], values: list[float], text: str
    ) -> None:
        self.prompt_token_ids = prompt
        self.num_cached_tokens = 0
        logprobs = [{token: Logprob(value, 1)} for token, value in zip(tokens, values, strict=True)]
        self.outputs = [SimpleNamespace(token_ids=tokens, logprobs=logprobs, text=text)]


class LLM:
    """A model of its own in float32, which changes only through ``load_weights``."""

    def __init__(self, model: str, seed: int, **options: Any) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        record("start", memory_share=options["gpu_memory_utilization"])
        self.model: Any = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32).eval()
        self.tokenizer: Any = AutoTokenizer.from_pretrained(model)
        self.random = torch.Generator().manual_seed(seed)
        self.weights = dict(self.model.named_parameters())
        self.loaded: set[str] = set()
        runner = SimpleNamespace(model=self)
        worker = SimpleNamespace(driver_worker=SimpleNamespace(model_runner=runner))
        self.llm_engine = SimpleNamespace(model_executor=worker)

    def load_weights(self, items: list[tuple[str, Any]]) -> None:
        for name, value in items:
            self.weights[name].data.copy_(value)
            self.loaded.add(name)

    def reset_prefix_cache(self) -> None:
        # the trainer calls this once after it has sent every weight
        record("sync", complete=self.loaded == set(self.weights))
        self.loaded.clear()

    def generate(
        self, prompts: list[dict], *, sampling_params: SamplingParams, use_tqdm: bool
    ) -> list[RequestOutput]:
        options = sampling_params.options
        # a sum over all weights changes with every update of the model
        weights = sum(float(value.double().sum()) for value in self.weights.values())
        record("generate", prompts=len(prompts), weights=weights, **options)
        return [self._answer(item["prompt_token_ids"], options) for item in prompts]

    def _answer(self, prompt: list[int], options: dict[str, Any]) -> RequestOutput:
        import torch

        tokens: list[int] = []
        values: list[float] = []
        cache, inputs = None, torch.tensor([prompt])
        with torch.no_grad():
            while len(tokens) < options["max_tokens"]:
                output = self.model(inputs, past_key_values=cache, use_cache=True)
                cache, scores = output.past_key_values, output.logits[0, -1].log_softmax(-1)
                if options["temperature"] == 0.0:
                    token = int(scores.argmax())
                else:
                    token = int(torch.multinomial(scores.exp(), 1, generator=self.random))
                tokens.append(token)
                values.append(float(scores[token]))
                if token == self.tokenizer.eos_token_id:
                    break
                inputs = torch.tensor([[token]])
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        return RequestOutput(prompt, tokens, values, text)
