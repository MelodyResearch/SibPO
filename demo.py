"""Generate several independent futures of one image with a SibPO world model.

Release interface added after the paper experiments; it calls the evaluation path of
`sibpo.eval.generate`. Without --adapter the output comes from the base model, not from SibPO.

  python demo.py --image input.png --prompt "An object falls." --model cosmos25_2b \
      --adapter /path/to/sibpo_run --num_samples 4 --seed 17 --output_dir outputs/demo

CPU smoke test with random miniature weights (no download):
  python demo.py --image input.png --prompt "An object falls." --model tiny_cosmos25 --output_dir /tmp/demo
"""
import argparse
import json
import sys

from sibpo.inference import SibPOPipeline, available_models


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="input frame (PNG/JPEG)")
    ap.add_argument("--prompt", required=True, help="text prompt")
    ap.add_argument("--model", default="cosmos25_2b", help=f"one of {available_models()} or a model YAML")
    ap.add_argument("--adapter", default=None, help="LoRA adapter: run directory, adapter_model.safetensors or final.pt")
    ap.add_argument("--num_samples", type=int, default=4, help="independent generations")
    ap.add_argument("--seed", default="0", help="sampling seed (with --batch, fixes every sample)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--height", type=int, default=None,
                    help="default: 480x832 for cosmos25_2b (sibpo.inference.INFERENCE_SIZE), else model config; multiple of 16")
    ap.add_argument("--width", type=int, default=None,
                    help="default: 480x832 for cosmos25_2b (sibpo.inference.INFERENCE_SIZE), else model config; multiple of 16")
    ap.add_argument("--num_frames", type=int, default=None, help="default: model config (4k+1)")
    ap.add_argument("--fps", type=float, default=None, help="playback fps of the MP4 files (default: model fps)")
    ap.add_argument("--sampler", choices=["sde", "ode"], default="sde", help="sde = training sampler (default)")
    ap.add_argument("--guidance_mult", type=float, default=1.0, help="guidance = mult x model default")
    ap.add_argument("--guidance_abs", type=float, default=None, help="absolute guidance scale (overrides mult)")
    ap.add_argument("--noise_mult", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=4, help="samples per forward pass (part of the noise key)")
    ap.add_argument("--device", default=None, help="cuda, cuda:1, cpu (default: cuda if available)")
    ap.add_argument("--allow_cpu", action="store_true", help="allow a full-size model on CPU (very slow)")
    a = ap.parse_args(argv)

    seed = int(a.seed) if a.seed.lstrip("-").isdigit() else a.seed
    pipe = SibPOPipeline.from_config(a.model, adapter=a.adapter, device=a.device, height=a.height, width=a.width,
                                     num_frames=a.num_frames, allow_cpu=a.allow_cpu)
    if pipe.mode == "base":
        print("note: no --adapter given; these are base-model generations, not SibPO", file=sys.stderr)
    elif pipe.mode == "tiny":
        print("note: tiny model with random weights (smoke test); outputs are noise", file=sys.stderr)
    res = pipe(a.image, a.prompt, num_samples=a.num_samples, seed=seed, sampler=a.sampler,
               guidance_mult=a.guidance_mult, guidance_abs=a.guidance_abs, noise_mult=a.noise_mult,
               batch=a.batch, fps=a.fps)
    paths = res.save(a.output_dir)
    print(json.dumps({"mode": res.metadata["mode"], "files": [str(p) for p in paths],
                      "seconds": res.metadata["seconds"], "peak_cuda_memory_gb": res.metadata["peak_cuda_memory_gb"]},
                     indent=1))


if __name__ == "__main__":
    main()
