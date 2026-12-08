"""Image-to-video inference for SibPO world models (release interface, added after the paper experiments).

This module wraps the evaluation path that the benchmarks use (`sibpo.eval.generate.load_eval_model`,
`generate_videos` and `DeploySetting`) so that one image and one prompt produce several independent
continuations. It adds no new model code.

Three modes are reported in every result, and must not be confused:

* ``base``    the pretrained model of ``configs/models/<model>.yaml`` without any adapter;
* ``adapter`` the same model with a user-supplied LoRA adapter (a PEFT directory, ``.safetensors`` or
  ``final.pt``). The adapter's SHA-256 is recorded; whether it is a SibPO checkpoint is not checked here;
* ``tiny``    a randomly initialised miniature model (``tiny_*`` configs) for CPU smoke tests only.

Example:
    from sibpo.inference import SibPOPipeline
    pipe = SibPOPipeline.from_config("cosmos25_2b", adapter="/path/to/run")   # CUDA, gated weights
    result = pipe("input.png", "An object falls.", num_samples=4, seed=17)
    result.save("outputs/demo")
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from .config import CONF
from .data.histories import _resize_crop
from .eval.generate import DeploySetting, generate_videos, load_eval_model

__all__ = ["available_models", "load_model_config", "preprocess_image", "InferenceResult", "SibPOPipeline"]


def available_models() -> list[str]:
    return sorted(p.stem for p in (CONF / "models").glob("*.yaml"))


def load_model_config(model: str) -> dict:
    p = Path(model)
    if p.suffix not in {".yaml", ".yml"}:
        p = CONF / "models" / f"{model}.yaml"
    if not p.exists():
        raise ValueError(f"unknown model {model!r}; choose one of {available_models()} or pass a YAML path")
    cfg = OmegaConf.to_container(OmegaConf.load(p), resolve=True)
    return dict(cfg["model"])


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _adapter_files(adapter: Path) -> list[Path]:
    if adapter.is_file():
        return [adapter]
    names = ["adapter_model.safetensors", "final.pt", "adapter_model.bin", "adapter_config.json"]
    found = [adapter / n for n in names if (adapter / n).exists()]
    if not any(f.name != "adapter_config.json" for f in found):
        raise FileNotFoundError(f"no adapter_model.safetensors, final.pt or adapter_model.bin in {adapter}")
    return found


def preprocess_image(image, height: int, width: int) -> torch.Tensor:
    """PIL image, array or path -> [1, 3, H, W] in [-1, 1], centre-cropped to H:W and resized as in training."""
    if isinstance(image, (str, Path)):
        p = Path(image)
        if not p.exists():
            raise FileNotFoundError(f"input image not found: {p}")
        image = Image.open(p)
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"))
    else:
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
            raise ValueError(f"expected an RGB image of shape [H, W, 3], got {arr.shape}")
        arr = arr[..., :3]
        if arr.dtype != np.uint8:
            raise ValueError("array input must be uint8 RGB")
    if min(arr.shape[:2]) < 16:
        raise ValueError(f"input image too small: {arr.shape[:2]}")
    x = torch.from_numpy(np.array(arr, dtype=np.uint8, copy=True)).permute(2, 0, 1)[None].float() / 127.5 - 1
    return _resize_crop(x, height, width).clamp(-1, 1)


@dataclass
class InferenceResult:
    videos: np.ndarray                    # uint8 [n, T, H, W, 3]
    fps: float
    metadata: dict = field(default_factory=dict)

    def save(self, output_dir, prefix: str = "future", codec: str = "libx264") -> list[Path]:
        import imageio.v3 as iio

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = []
        for i, v in enumerate(self.videos):
            p = out / f"{prefix}_{i:02d}.mp4"
            iio.imwrite(p, v, fps=self.fps, codec=codec, quality=9, macro_block_size=1)
            paths.append(p)
        meta = dict(self.metadata, files=[p.name for p in paths])
        (out / "metadata.json").write_text(json.dumps(meta, indent=2))
        return paths


# Default sampling size of this inference interface. Training and the benchmark code keep the sizes of
# configs/models/*.yaml. For the un-adapted Cosmos-Predict2.5-2B base model, a test on a ZeroGPU MIG slice (2026-12-08)
# gave colour noise after the conditioning frame at the training size 256x448 and coherent futures at 480x832, the
# config's `eval_model` size. This was checked only for the base model, not for SibPO adapters. Pass height/width
# (demo.py --height/--width) to sample at any other size.
INFERENCE_SIZE = {"cosmos25_2b": (480, 832)}


class SibPOPipeline:
    """Loads one world model (optionally with a LoRA adapter) and samples independent continuations."""

    def __init__(self, wm, model_cfg: dict, mode: str, adapter_info: dict | None, model_key: str):
        self.wm, self.cfg, self.mode, self.adapter_info, self.model_key = wm, model_cfg, mode, adapter_info, model_key

    @classmethod
    def from_config(cls, model: str = "cosmos25_2b", adapter: str | Path | None = None, device: str | None = None,
                    height: int | None = None, width: int | None = None, num_frames: int | None = None,
                    allow_cpu: bool = False) -> "SibPOPipeline":
        cfg = load_model_config(model)
        tiny = bool(cfg.get("tiny"))
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if dev.type == "cpu" and not tiny and not allow_cpu:
            raise RuntimeError(f"{model} needs a CUDA GPU; pass allow_cpu=True (--allow_cpu) to try anyway, "
                               "or use a tiny_* model for a smoke test")
        dh, dw = INFERENCE_SIZE.get(model, (cfg["height"], cfg["width"]))
        h, w, t = height or dh, width or dw, num_frames or cfg["num_frames"]
        if h % 16 or w % 16:
            raise ValueError(f"height and width must be multiples of 16, got {h}x{w}")
        if t < 5 or (t - 1) % 4:
            raise ValueError(f"num_frames must be 4k+1 and at least 5, got {t}")
        info = None
        if adapter is not None:
            ap = Path(adapter)
            if not ap.exists():
                raise FileNotFoundError(f"adapter not found: {ap}")
            files = _adapter_files(ap)
            info = {"path_name": ap.name, "files": {f.name: {"sha256": _sha256_file(f), "bytes": f.stat().st_size}
                                                  for f in files}}
            cfg_file = ap / "adapter_config.json" if ap.is_dir() else ap.parent / "adapter_config.json"
            if cfg_file.exists():
                pc = json.loads(cfg_file.read_text())
                info["peft"] = {k: pc.get(k) for k in ("r", "lora_alpha", "target_modules", "base_model_name_or_path")}
            state = (ap / "trainer_state.json") if ap.is_dir() else None
            if state is not None and state.exists():
                info["trainer_state"] = json.loads(state.read_text())
        mode = "tiny" if tiny else ("adapter" if adapter is not None else "base")
        wm = load_eval_model(cfg, str(adapter) if adapter is not None else None, dev, height=h, width=w, num_frames=t)
        return cls(wm, cfg, mode, info, model)

    @torch.no_grad()
    def __call__(self, image, prompt: str, num_samples: int = 4, seed: int | str = 0, sampler: str = "sde",
                 guidance_mult: float = 1.0, guidance_abs: float | None = None, noise_mult: float = 1.0,
                 batch: int = 4, fps: float | None = None) -> InferenceResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if int(num_samples) < 1:
            raise ValueError("num_samples must be >= 1")
        if sampler not in ("sde", "ode"):
            raise ValueError("sampler must be 'sde' or 'ode'")
        wm = self.wm
        frames = preprocess_image(image, wm.height, wm.width).to(wm.device)
        u8 = ((frames[0].float().cpu() + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).numpy()
        img_hash = hashlib.sha256(u8.tobytes()).hexdigest()
        hid = f"demo:{img_hash[:16]}"
        setting = DeploySetting(sampler=sampler, guidance_mult=guidance_mult, guidance_abs=guidance_abs,
                                noise_mult=noise_mult)
        if wm.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(wm.device)
            torch.cuda.synchronize(wm.device)
        t0 = time.perf_counter()
        videos = generate_videos(wm, frames, prompt, hid, int(num_samples), seed, setting,
                                 num_cond_latent_frames=1, batch=max(1, int(batch)))
        if wm.device.type == "cuda":
            torch.cuda.synchronize(wm.device)
        elapsed = time.perf_counter() - t0
        meta = {
            "interface": "sibpo.inference (release interface; not the code path of the paper's historical runs)",
            "mode": self.mode,
            "model": self.model_key,
            "pretrained": self.cfg.get("pretrained", "random tiny weights"),
            "revision": self.cfg.get("revision"),
            "adapter": self.adapter_info,
            "prompt": prompt,
            "input_sha256": img_hash,
            "history_id": hid,
            "num_samples": int(num_samples),
            "seed": seed,
            "batch": max(1, int(batch)),
            "setting": asdict(setting) | {"tag": setting.tag},
            "guidance_scale_effective": guidance_abs if guidance_abs is not None else wm.guidance_scale * guidance_mult,
            "num_steps": wm.num_steps,
            "size": [wm.height, wm.width],
            "num_frames": int(videos.shape[1]),
            "fps": float(fps or wm.fps),
            "device": str(wm.device),
            "device_name": torch.cuda.get_device_name(wm.device) if wm.device.type == "cuda" else platform.processor(),
            "torch": torch.__version__,
            "seconds": round(elapsed, 3),
            "peak_cuda_memory_gb": (round(torch.cuda.max_memory_allocated(wm.device) / 2**30, 3)
                                    if wm.device.type == "cuda" else None),
            "noise": "each sample draws its own initial and per-step noise, keyed by (seed, batch start, history, index)",
        }
        return InferenceResult(videos=videos, fps=float(fps or wm.fps), metadata=meta)

