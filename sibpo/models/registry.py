"""Build a world model from a config dict (configs/models/*.yaml)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .lora import attach_lora, load_lora_any, load_lora_state_dict


def _infer_peft_meta(lora_path: str | None) -> dict:
    if not lora_path:
        return {}
    p = Path(lora_path)
    cfg_file = (p / "adapter_config.json") if p.is_dir() else (p.parent / "adapter_config.json")
    if cfg_file.exists():
        try:
            return json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def build_world_model(cfg: dict, device, dtype=torch.bfloat16, lora: bool | None = None, lora_path: str | None = None):
    arch = cfg["arch"]
    if arch == "cosmos25":
        from .cosmos25 import Cosmos25 as cls
    elif arch == "wan22_ti2v":
        from .wan22 import Wan22TI2V as cls
    elif arch == "cogvideox15":
        from .cogvideox15 import CogVideoX15 as cls
    else:
        raise ValueError(f"unknown arch {arch} (iVideoGPT is trained through sibpo/integrations/rlvr_world)")
    wm = cls(cfg, device, dtype)
    if cfg.get("gradient_checkpointing", True) and hasattr(wm.transformer, "enable_gradient_checkpointing") and not cfg.get("tiny"):
        wm.transformer.enable_gradient_checkpointing()
    use_lora = cfg.get("lora_rank", 0) > 0 if lora is None else lora
    if use_lora:
        peft_meta = _infer_peft_meta(lora_path)
        rank = int(peft_meta.get("r", cfg.get("lora_rank", 64)))
        alpha = int(peft_meta.get("lora_alpha", cfg.get("lora_alpha") or rank))
        use_rslora = bool(peft_meta.get("use_rslora", cfg.get("use_rslora", False)))
        targets = peft_meta.get("target_modules") or cfg.get("lora_targets")
        wm.transformer = attach_lora(
            wm.transformer,
            rank=rank,
            alpha=alpha,
            targets=list(targets) if targets else None,
            use_rslora=use_rslora,
            base_model_name_or_path=str(cfg.get("canonical_hf_id") or cfg.get("pretrained", "")),
        )
        if lora_path:
            load_lora_state_dict(wm.transformer, load_lora_any(lora_path))
    return wm
