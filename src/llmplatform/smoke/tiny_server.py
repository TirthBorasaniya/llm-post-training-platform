"""An in-process stand-in for the chat server, backed by a tiny model with adapters on a CPU."""

import json
import math
import threading
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import httpx

# ============= Constants =============

OK, BAD_REQUEST, NOT_FOUND = 200, 400, 404


# ============= Server =============


class TinyServer:
    """
    Answers the requests that the clients send to vLLM, without a network port.

    It covers greedy chat completions with token probabilities, the model list, and loading and
    unloading adapters while running. Names, status codes, and response fields follow vLLM.
    Requests are answered one at a time, so equal requests get equal answers.
    """

    def __init__(
        self, base: Path, max_new_tokens: int, adapters: Mapping[str, Path] | None = None
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = str(base)
        self.max_new_tokens = max_new_tokens
        self.adapters: dict[str, str] = {}
        self.requests = 0
        self._tokenizer: Any = AutoTokenizer.from_pretrained(base)
        self._base: Any = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).eval()
        self._model: Any = None
        self._lock = threading.Lock()
        for name, path in (adapters or {}).items():
            self._load({"lora_name": name, "lora_path": str(path)})

    def client(self) -> httpx.Client:
        """Return a client whose requests go to this object."""
        return httpx.Client(transport=self.transport())

    def transport(self) -> httpx.MockTransport:
        """Return the transport of ``client``, for code that builds its own client."""
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        """Answer one request."""
        routes = {
            "/v1/chat/completions": self._chat,
            "/v1/load_lora_adapter": self._load,
            "/v1/unload_lora_adapter": self._unload,
        }
        with self._lock:
            if request.url.path == "/v1/models":
                cards = [{"id": self.name, "root": self.name, "parent": None}]
                cards += [
                    {"id": name, "root": path, "parent": self.name}
                    for name, path in self.adapters.items()
                ]
                return httpx.Response(OK, json={"data": cards})
            if request.url.path == "/reset_prefix_cache":
                return httpx.Response(OK)
            if request.url.path not in routes:
                return httpx.Response(NOT_FOUND)
            return routes[request.url.path](json.loads(request.content))

    # ----- adapters -----

    def _load(self, body: Mapping[str, Any]) -> httpx.Response:
        from peft import PeftModel

        name, path = body["lora_name"], body["lora_path"]
        if name in self.adapters:
            return httpx.Response(BAD_REQUEST, json={"error": {"message": f"{name} is loaded"}})
        if not (Path(path) / "adapter_config.json").is_file():
            return httpx.Response(NOT_FOUND, json={"error": {"message": f"no adapter at {path}"}})
        if self._model is None:
            self._model = PeftModel.from_pretrained(self._base, path, adapter_name=name).eval()
        else:
            self._model.load_adapter(path, adapter_name=name)
        self.adapters[name] = path
        return httpx.Response(OK, text=f"Success: LoRA adapter '{name}' added successfully.")

    def _unload(self, body: Mapping[str, Any]) -> httpx.Response:
        if self.adapters.pop(body["lora_name"], None) is None:
            return httpx.Response(NOT_FOUND, json={"error": {"message": "cannot be found"}})
        self._model.delete_adapter(body["lora_name"])
        return httpx.Response(OK)

    # ----- answers -----

    def _chat(self, body: Mapping[str, Any]) -> httpx.Response:
        import torch

        name = body["model"]
        if name != self.name and name not in self.adapters:
            return httpx.Response(NOT_FOUND, json={"error": {"message": f"no model {name}"}})
        self.requests += 1
        text = self._tokenizer.apply_chat_template(
            body["messages"],
            add_generation_prompt=True,
            tokenize=False,
            **body.get("chat_template_kwargs", {}),
        )
        inputs = self._tokenizer(text, return_tensors="pt", add_special_tokens=False)
        model, bare = self._model or self._base, nullcontext()
        if name in self.adapters:
            model.set_adapter(name)
        elif self._model is not None:
            # loading an adapter changes the layers of the base model in place
            bare = model.disable_adapter()
        with torch.no_grad(), bare:
            output = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=min(self.max_new_tokens, int(body["max_tokens"])),
                pad_token_id=self._tokenizer.pad_token_id,
                output_logits=True,
                return_dict_in_generate=True,
            )
        new = output.sequences[0, inputs["input_ids"].shape[1] :]
        tokens = [
            self._token(row[0], int(index), int(body.get("top_logprobs", 0)))
            for row, index in zip(output.logits, new, strict=True)
        ]
        choice = {
            "message": {"content": self._tokenizer.decode(new, skip_special_tokens=True)},
            "finish_reason": "stop" if int(new[-1]) == self._tokenizer.eos_token_id else "length",
            "logprobs": {"content": tokens},
        }
        usage = {"prompt_tokens": inputs["input_ids"].shape[1], "completion_tokens": len(new)}
        return httpx.Response(OK, json={"choices": [choice], "usage": usage})

    def _token(self, logits: Any, index: int, alternatives: int) -> dict[str, Any]:
        values = logits.float().log_softmax(-1)
        top = values.topk(alternatives) if alternatives else None
        listed = [] if top is None else zip(top.values.tolist(), top.indices.tolist(), strict=True)
        return {
            "token": self._tokenizer.decode([index]),
            "logprob": float(values[index]),
            "top_logprobs": [
                {"token": self._tokenizer.decode([i]), "logprob": value}
                for value, i in listed
                if math.isfinite(value)
            ],
        }
