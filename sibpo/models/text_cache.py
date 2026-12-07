"""Prompt-embedding cache shared by the adapters.

Histories within a family share few distinct prompts ("A shoe falls."), so the
text encoder runs once per distinct prompt.  The encoder can live on CPU and is
moved to the GPU only for a cache miss (``offload=True``), which is what makes
Cosmos-Predict2.5-14B (+ a 7B Qwen2.5-VL encoder) fit next to training.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Callable

import torch


class PromptCache:
    def __init__(self, encode_fn: Callable[[list[str]], torch.Tensor], encoder_modules: list[torch.nn.Module],
                 device, offload: bool = False, max_items: int = 512):
        self.encode_fn = encode_fn
        self.modules = [m for m in encoder_modules if m is not None]
        self.device = device
        self.offload = offload
        self.max_items = max_items
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        if offload:
            for m in self.modules:
                m.to("cpu")

    @torch.no_grad()
    def __call__(self, prompts: list[str]) -> torch.Tensor:
        missing = [p for p in dict.fromkeys(prompts) if p not in self._cache]
        if missing:
            if self.offload:
                for m in self.modules:
                    m.to(self.device)
            emb = self.encode_fn(missing)
            if self.offload:
                for m in self.modules:
                    m.to("cpu")
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            for p, e in zip(missing, emb):
                self._cache[p] = e.detach()
                if len(self._cache) > self.max_items:
                    self._cache.popitem(last=False)
        for p in prompts:
            self._cache.move_to_end(p)
        return torch.stack([self._cache[p] for p in prompts]).to(self.device)
