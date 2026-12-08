"""CPU tests of the release inference interface with random miniature models (no downloads)."""
import json

import numpy as np
import pytest
import torch
from PIL import Image

import demo
from sibpo.inference import SibPOPipeline, preprocess_image
from sibpo.models.lora import save_peft_lora_dir
from sibpo.models.registry import build_world_model


@pytest.fixture(scope="module")
def image(tmp_path_factory):
    rng = np.random.default_rng(0)
    p = tmp_path_factory.mktemp("img") / "input.png"
    Image.fromarray(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)).save(p)
    return p


@pytest.fixture(scope="module")
def pipe():
    torch.manual_seed(0)
    return SibPOPipeline.from_config("tiny_cosmos25", device="cpu")


def test_preprocess_centre_crop_and_range(image):
    x = preprocess_image(image, 64, 64)
    assert x.shape == (1, 3, 64, 64) and x.min() >= -1 and x.max() <= 1
    arr = np.zeros((40, 120, 3), np.uint8)
    arr[:, 40:80] = 255                                       # bright centre square survives the 1:1 crop
    assert torch.allclose(preprocess_image(arr, 32, 32), torch.ones(1, 3, 32, 32), atol=1e-3)
    with pytest.raises(FileNotFoundError):
        preprocess_image("missing.png", 64, 64)
    with pytest.raises(ValueError):
        preprocess_image(np.zeros((8, 8, 3), np.uint8), 64, 64)


def test_seed_reproducible_and_siblings_independent(pipe, image):
    a = pipe(image, "An object falls.", num_samples=3, seed=17, batch=3)
    b = pipe(image, "An object falls.", num_samples=3, seed=17, batch=3)
    c = pipe(image, "An object falls.", num_samples=3, seed=18, batch=3)
    assert a.videos.shape == (3, 9, 64, 64, 3) and a.videos.dtype == np.uint8
    assert np.array_equal(a.videos, b.videos)                 # same seed, same output
    assert not np.array_equal(a.videos, c.videos)             # new seed, new noise
    assert not np.array_equal(a.videos[0], a.videos[1])       # siblings draw their own noise
    assert a.metadata["mode"] == "tiny" and a.metadata["input_sha256"] == b.metadata["input_sha256"]


def test_save_writes_mp4_and_metadata(pipe, image, tmp_path):
    import imageio.v3 as iio

    res = pipe(image, "An object falls.", num_samples=2, seed=1, batch=2)
    paths = res.save(tmp_path)
    assert [p.name for p in paths] == ["future_00.mp4", "future_01.mp4"]
    v = iio.imread(paths[0])
    assert v.shape[0] == 9 and v.shape[1:3] == (64, 64)
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["mode"] == "tiny" and meta["num_samples"] == 2 and meta["files"] == ["future_00.mp4", "future_01.mp4"]


def test_adapter_is_loaded_and_hashed(image, tmp_path):
    cfg = dict(arch="cosmos25", tiny=True, height=64, width=64, num_frames=9, num_steps=3, lora_rank=4,
               lora_alpha=4, guidance_scale=3.0)
    torch.manual_seed(0)
    wm = build_world_model(cfg, "cpu", dtype=torch.float32, lora=True)
    for n, p in wm.transformer.named_parameters():            # non-zero B so the adapter changes the output
        if "lora_B" in n:
            p.data.normal_(0, 0.05)
    save_peft_lora_dir(wm.transformer, tmp_path / "run", save_dtype=torch.float32)
    torch.manual_seed(0)
    base = SibPOPipeline.from_config("tiny_cosmos25", device="cpu")
    torch.manual_seed(0)
    tuned = SibPOPipeline.from_config("tiny_cosmos25", adapter=tmp_path / "run", device="cpu")
    assert tuned.adapter_info["peft"]["r"] == 4
    assert len(tuned.adapter_info["files"]["adapter_model.safetensors"]["sha256"]) == 64
    a = base(image, "x", num_samples=1, seed=0)
    b = tuned(image, "x", num_samples=1, seed=0)
    assert not np.array_equal(a.videos, b.videos)


def test_argument_errors(image, tmp_path):
    with pytest.raises(ValueError):
        SibPOPipeline.from_config("no_such_model")
    with pytest.raises(ValueError):
        SibPOPipeline.from_config("tiny_cosmos25", device="cpu", num_frames=10)
    with pytest.raises(FileNotFoundError):
        SibPOPipeline.from_config("tiny_cosmos25", device="cpu", adapter=tmp_path / "missing")
    with pytest.raises(RuntimeError):
        SibPOPipeline.from_config("cosmos25_2b", device="cpu")    # full model refused on CPU, before any download


def test_cli_smoke(image, tmp_path):
    demo.main(["--image", str(image), "--prompt", "An object falls.", "--model", "tiny_cosmos25",
               "--num_samples", "2", "--seed", "17", "--batch", "2", "--device", "cpu", "--output_dir", str(tmp_path)])
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["mode"] == "tiny" and meta["seed"] == 17 and len(meta["files"]) == 2


def test_release_inference_size_is_the_eval_size():
    """The inference interface samples Cosmos-2B at the config's evaluation size; training sizes stay unchanged."""
    import yaml
    from pathlib import Path
    from sibpo.inference import INFERENCE_SIZE
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/models/cosmos25_2b.yaml").read_text())
    assert INFERENCE_SIZE["cosmos25_2b"] == (cfg["eval_model"]["height"], cfg["eval_model"]["width"]) == (480, 832)
    assert (cfg["model"]["height"], cfg["model"]["width"]) == (256, 448)
    assert "tiny_cosmos25" not in INFERENCE_SIZE
