"""tools/ik2_train_client.py - a small client for the serving engine's LoRA training primitives (serve/server.py,
/v1/train/*; docs/SETTINGS.md "LoRA training").  Tinker-style: the loop is yours, the server runs the primitives
between its requests.

    from tools.ik2_train_client import Client
    c = Client("http://127.0.0.1:8199")
    s = c.create("facts", rank=32, alpha=32, sites="qkvof", max_len=1024)    # A random / B zero, all trained
    for epoch in range(3):
        for batch in batches:                                              # datums: see below
            out = s.forward_backward(batch)                                # the gradient accumulates
            s.optim_step(lr=1e-4, grad_clip=1.0)                           # AdamW, the gradient zeroed
    print(s.sample([{"role": "user", "content": "..."}], max_tokens=40))   # the current weights
    s.save_for_inference("facts-final", load=True, adapter="facts")       # then {"adapters": ["facts"]}
    s.save_state("facts-ckpt")                                             # adapter + AdamW state, resumable

A datum: {"tokens": [...], "weights": [...]} (weights[t]: the loss's weight on predicting tokens[t]; weights[0] is
unused), {"prompt_ids": [...], "completion_ids": [...]}, {"messages": [..., {"role": "assistant", ...}]} or
{"prompt": text, "completion": text} (the chat template's rendering; the loss on the last answer).  A batch's
datums are packed into rows of up to max_len tokens, kept apart inside a row.

create() options: rank, alpha (the scale is alpha / rank), sites (letters of qkvof: q, k, v, o and the dense
branch beside the MoE), init "random" (A ~ N(0, 1/in), B = 0) or "svd" (A the base weights' top right singular
vectors for q k v o), train_a False (A frozen, B trained - TMEM-style), max_len.  Standard library only.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


class TrainError(RuntimeError):
    pass


class Client:
    def __init__(self, base_url: str = "http://127.0.0.1:8199", api_key: str | None = None, timeout: float = 3600):
        self.base = base_url.rstrip("/")
        self.key = api_key if api_key is not None else os.environ.get("MAYA_API_KEY")
        self.timeout = timeout

    def call(self, path: str, body: dict | None = None) -> dict:
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers=h)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read()).get("error", {}).get("message", "")
            except ValueError:
                msg = ""
            raise TrainError(f"{path}: HTTP {e.code} {msg}") from None

    def create(self, name: str, **opts) -> "Session":
        self.call("/v1/train/create", {"name": name, **opts})
        return Session(self, name)

    def session(self, name: str) -> "Session":
        """an existing session (the server's)"""
        self.call(f"/v1/train/{name}")
        return Session(self, name)

    def sessions(self) -> list[dict]:
        return self.call("/v1/train")["data"]


class Session:
    def __init__(self, client: Client, name: str):
        self.c, self.name = client, name

    def _op(self, op: str, body: dict | None = None) -> dict:
        return self.c.call(f"/v1/train/{self.name}/{op}", body or {})

    def forward_backward(self, data: list[dict]) -> dict:
        """loss (sum of weight x -log p), weight (sum of weights), mean_loss, tokens, rows, seconds; the gradient is
        added to the session's"""
        return self._op("forward_backward", {"data": data})

    def forward(self, data: list[dict]) -> dict:
        """the loss only (no gradient): evaluation"""
        return self._op("forward", {"data": data})

    def optim_step(self, lr: float = 1e-4, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
                   weight_decay: float = 0.0, grad_clip: float = 1.0) -> dict:
        return self._op("optim_step", {"lr": lr, "beta1": beta1, "beta2": beta2, "eps": eps,
                                       "weight_decay": weight_decay, "grad_clip": grad_clip})

    def sampler(self) -> str:
        """the current weights loaded as an adapter (re-exported only after a step); its name"""
        return self._op("sampler")["adapter"]

    def sample(self, messages: list[dict], **params) -> str:
        """a chat completion with the current weights (params: max_tokens, temperature, ...); the answer's text"""
        body = {"model": params.pop("model", "inkling-2-mini"), "messages": messages, "adapters": [self.sampler()],
                "temperature": 0, "reasoning_effort": "none", **params}
        js = self.c.call("/v1/chat/completions", body)
        return js["choices"][0]["message"].get("content") or ""

    def save_for_inference(self, file: str | None = None, load: bool = False, adapter: str | None = None) -> dict:
        """the adapter file (in the server's training directory; /v1/adapters/load reads it), loaded if asked"""
        return self._op("save_for_inference", {k: v for k, v in (("file", file), ("load", load), ("adapter", adapter))
                                               if v is not None})

    def save_state(self, file: str | None = None) -> dict:
        return self._op("save_state", {"file": file} if file else {})

    def load_state(self, file: str) -> dict:
        return self._op("load_state", {"file": file})

    def status(self) -> dict:
        return self.c.call(f"/v1/train/{self.name}")

    def delete(self) -> dict:
        return self._op("delete")
