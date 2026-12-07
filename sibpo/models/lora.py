"""LoRA (rank 64 for every video model, Appendix B) on attention + FFN projections.

Supports both standard HuggingFace PEFT checkpoint directories (`adapter_config.json` +
`adapter_model.safetensors`) and legacy `.pt` checkpoint dictionaries.
"""
from __future__ import annotations

import gzip
import io
import json
import lzma
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

DEFAULT_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]


def attach_lora(
    transformer: torch.nn.Module,
    rank: int = 64,
    alpha: int | None = None,
    targets: list[str] | None = None,
    dropout: float = 0.0,
    use_rslora: bool = False,
    base_model_name_or_path: str | None = None,
):
    transformer.requires_grad_(False)
    cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha if alpha is not None else rank,
        lora_dropout=dropout,
        use_rslora=use_rslora,
        init_lora_weights="gaussian",
        target_modules=targets or DEFAULT_TARGETS,
        base_model_name_or_path=base_model_name_or_path,
    )
    model = get_peft_model(transformer, cfg)
    for _, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


def lora_state_dict(model, dtype: torch.dtype | None = None) -> dict:
    m = getattr(model, "module", model)
    out = {}
    for k, v in get_peft_model_state_dict(m).items():
        t = v.detach().cpu()
        if dtype is not None and torch.is_floating_point(t):
            t = t.to(dtype)
        out[k] = t.contiguous()
    return out


def save_peft_lora_dir(
    model,
    save_dir: str | Path,
    base_model_name_or_path: str | None = None,
    save_dtype: torch.dtype = torch.bfloat16,
    extra_trainer_state: dict | None = None,
) -> Path:
    """Save standard HuggingFace PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`)."""
    from safetensors.torch import save_file

    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = getattr(model, "module", model)
    sd = lora_state_dict(m, dtype=save_dtype)
    save_file(sd, str(out / "adapter_model.safetensors"))

    peft_cfg = getattr(m, "peft_config", {}).get("default")
    if peft_cfg is not None:
        cfg_dict = peft_cfg.to_dict()
        # Convert sets/tuples to sorted lists for clean JSON serialization
        for k, v in list(cfg_dict.items()):
            if isinstance(v, set):
                cfg_dict[k] = sorted(v)
        if base_model_name_or_path:
            cfg_dict["base_model_name_or_path"] = base_model_name_or_path
        (out / "adapter_config.json").write_text(json.dumps(cfg_dict, indent=2, default=str), encoding="utf-8")

    if extra_trainer_state is not None:
        (out / "trainer_state.json").write_text(json.dumps(extra_trainer_state, indent=2, default=str), encoding="utf-8")
    return out


def load_lora_state_dict(model, sd: dict):
    m = getattr(model, "module", model)
    set_peft_model_state_dict(m, {k: v.float() if torch.is_floating_point(v) else v for k, v in sd.items()})


def load_lora_any(path_or_dir: str | Path) -> dict:
    """Load PEFT LoRA weights from a PEFT directory, `.safetensors` file, or `.pt` file."""
    p = Path(path_or_dir)
    if p.is_dir():
        st = p / "adapter_model.safetensors"
        if st.exists():
            from safetensors.torch import load_file
            return load_file(str(st), device="cpu")
        pt = p / "final.pt"
        if pt.exists():
            d = torch.load(str(pt), map_location="cpu", weights_only=False)
            return d.get("lora", d) if isinstance(d, dict) else d
        bin_p = p / "adapter_model.bin"
        if bin_p.exists():
            return torch.load(str(bin_p), map_location="cpu", weights_only=False)
        raise FileNotFoundError(f"No adapter_model.safetensors or final.pt found in {p}")
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(p), device="cpu")
    if p.suffix == ".xz":
        sd = torch.load(io.BytesIO(lzma.decompress(p.read_bytes())), map_location="cpu", weights_only=False)
        return sd.get("lora", sd) if isinstance(sd, dict) else sd
    if p.suffix == ".gz":
        sd = torch.load(io.BytesIO(gzip.decompress(p.read_bytes())), map_location="cpu", weights_only=False)
        return sd.get("lora", sd) if isinstance(sd, dict) else sd
    sd = torch.load(str(p), map_location="cpu", weights_only=False)
    return sd.get("lora", sd) if isinstance(sd, dict) else sd


def load_checkpoint_file(path: str | Path, map_location: str = "cpu") -> dict:
    p = Path(path)
    if p.suffix == ".xz":
        return torch.load(io.BytesIO(lzma.decompress(p.read_bytes())), map_location=map_location, weights_only=False)
    if p.suffix == ".gz":
        return torch.load(io.BytesIO(gzip.decompress(p.read_bytes())), map_location=map_location, weights_only=False)
    return torch.load(str(p), map_location=map_location, weights_only=False)


def trainable_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]
