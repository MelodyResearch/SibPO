"""All benchmark protocols of Section 6.1 / Appendix C, one function each.

Each ``eval_*`` function generates (or re-uses) the videos of one evaluation pass, applies
the official judge, and writes one observation row per generated sample to the record
tables of ``sibpo.records.schema`` under the pass's eval_id.  Metrics are never computed
here; ``sibpo.analysis.tables`` computes every number from the records.  Each function
returns a short summary for the log.

Benchmarks (registry benchmark -> functions -> record tables)
------------------------------------------------------------
PisaBench-distribution  pisabench_dist   pisabench_generations       50 frames x 128
Physion-OCP             physion          physion_continuations       1,200 (or 150 held-out) x 8
Kubric-distributional   kubric           kubric_generations          150 scenes x 64
PAWBench+CaliBench      pawbench         pawbench_{calibration,coverage}_generations  25 x 50 each
                        calibench        calibench_generations       9 scenes x 32
single-video            pisabench_real   pisabench_realvideo_metrics 361 real drops (official PISA eval.py)
                        physics_iq       physicsiq_generations       198 scenes x 4 runs (official Physics-IQ)
                        vbench_i2v       vbench_i2v_dynamic          VBench-I2V items (official suite)
Table S7                gamma_u          shared_noise_replays        50 frames x 16 replay groups
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.histories import History, _resize_crop, load_manifest, resolve
from ..records.io import RecordWriter
from .generate import DeploySetting, generate_videos, load_videos, save_videos

PISA_PROTOCOL_FPS = 24.0     # simulator landing times are quantised at 24 frames per second


@dataclass
class EvalCtx:
    eval_id: str
    seed: str = "s0"
    setting: DeploySetting = field(default_factory=DeploySetting)
    writer: RecordWriter = field(default_factory=RecordWriter)
    model_code: str = ""
    heldout: str | None = None
    checkpoint_update: int = 150

    def video_dir(self, bench: str) -> Path:
        return Path(os.environ.get("SIBPO_OUT", "outputs")) / "videos" / self.eval_id / bench

    def gen_seed(self, bench: str, unit: str = "") -> str:
        return f"{bench}|{self.seed}|{unit}"


def _frames_from_image(path: str, H: int, W: int, n: int = 1) -> torch.Tensor:
    from PIL import Image
    x = torch.from_numpy(np.asarray(Image.open(path).convert("RGB"))).permute(2, 0, 1).float()[None] / 127.5 - 1
    return _resize_crop(x, H, W).repeat(n, 1, 1, 1)


def _frames_from_history(h: History, H, W, n_pix, fps):
    from ..data.histories import history_tensor
    return history_tensor(h, H, W, n_pix, fps)


def _rs(mask, H, W):
    from ..data.histories import resize_crop_mask
    return resize_crop_mask(mask, H, W)


def _cached(path: Path, make):
    if path.with_suffix(".npz").exists():
        return load_videos(path)
    vids = make()
    save_videos(path, vids, 0)
    return vids


def to_protocol_frame(k: int, fps: float, protocol_fps: float = PISA_PROTOCOL_FPS) -> int:
    """First generated frame k showing contact (contact in ((k-1)/fps, k/fps]) -> protocol frame."""
    return int(math.ceil(k * protocol_fps / fps - 1e-9))


# ---------------------------------------------------------------------------
# PisaBench distribution protocol
# ---------------------------------------------------------------------------
def eval_pisabench_dist(wm, ctx: EvalCtx, device, n_gen=128, manifest="pisabench_dist/frames.jsonl", shared_init=False,
                        simscene_iou: bool | None = None):
    """Landing frame of every generation (PISA mask judge), in protocol frames at 24 fps.
    With ``simscene_iou`` (default: passes at checkpoint 25, Appendix F) the mask IoU of each
    generation with the simulator's rendering of the same first frame is recorded as well."""
    from .judges import landing_from_masks, mask_iou, pisa_object_masks

    if simscene_iou is None:
        simscene_iou = ctx.checkpoint_update == 25
    frames = [json.loads(l) for l in open(resolve(manifest))]
    rows, iou_rows = [], []
    for fr in frames:
        f0 = _frames_from_image(resolve(fr["image"]), wm.height, wm.width)
        vids = _cached(ctx.video_dir("pisabench_dist") / str(fr["frame_id"]),
                       lambda: generate_videos(wm, f0, fr["prompt"], fr["id"], n_gen, ctx.gen_seed("pisa", fr["id"]),
                                               ctx.setting, shared_init=shared_init))
        H, W = vids.shape[2:4]
        obj = _rs(np.load(resolve(fr["object_mask0"]))["mask"], H, W)
        ground = _rs(np.load(resolve(fr["ground_mask0"]))["mask"], H, W)
        sim_masks = None
        if simscene_iou:
            rm = np.load(resolve(fr["object_mask0"]).replace("object_mask0", "record_masks"))["masks"][:, 0]
            sim_masks = np.stack([_rs(m, H, W) for m in rm])
        for i, v in enumerate(vids):
            masks = pisa_object_masks(torch.from_numpy(v), obj, device)
            k = landing_from_masks(masks, ground)
            rows.append(dict(eval_id=ctx.eval_id, frame_id=fr["frame_id"], gen_idx=i,
                             landing_frame=-1 if k is None else to_protocol_frame(k, wm.fps)))
            if sim_masks is not None:
                iou_rows.append(dict(eval_id=ctx.eval_id, frame_id=fr["frame_id"], gen_idx=i, sim_mask_iou=mask_iou(masks, sim_masks)))
    ctx.writer.write("pisabench_generations", rows, shard=ctx.eval_id)
    if iou_rows:
        ctx.writer.write("pisabench_simscene_iou_u25", iou_rows, shard=ctx.eval_id)
    lf = np.array([r["landing_frame"] for r in rows])
    return dict(n=len(rows), unreadable=float(np.mean(lf == -1)))


# ---------------------------------------------------------------------------
# PisaBench real videos (single-video quality): official PISA eval.py
# ---------------------------------------------------------------------------
def eval_pisabench_real(wm, ctx: EvalCtx, device, root="pisabench/real_256", pisa_root="third_party/pisa-experiments",
                        generator=None):
    """``generator(f0, caption, clip_name) -> uint8 [T, H, W, 3]`` overrides wm (released PISA checkpoints)."""
    from ..readouts.trackers import segment_video

    clips = sorted(Path(resolve(root)).iterdir())
    vd = ctx.video_dir("pisabench_real")
    lines, ids = [], {}
    for c in clips:
        info = json.load(open(c / "clip_info.json"))
        out = vd / c.name
        if not (out / "mask.npz").exists():
            caption = info.get("caption", info.get("text", "An object falls."))
            if generator is not None:
                v0 = generator(c, caption)
            else:
                f0 = _frames_from_image(str(c / "00000.jpg"), 448, 448)        # square protocol, see docs/PIPELINE.md
                v0 = generate_videos(wm, f0, caption, c.name, 1, ctx.gen_seed("real", c.name), ctx.setting)[0]
            v = torch.from_numpy(v0)
            v = torch.nn.functional.interpolate(v.permute(0, 3, 1, 2).float(), size=(256, 256), mode="bilinear").round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
            prompts = {k: {"points": np.r_[np.reshape(p["positive"], (-1, 2)), np.reshape(p["negative"], (-1, 2))],
                           "labels": np.r_[np.ones(len(np.reshape(p["positive"], (-1, 2)))), np.zeros(len(np.reshape(p["negative"], (-1, 2))))]}
                       for k, p in enumerate(info["points"])}
            masks = segment_video(v, prompts, device)
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / "mask.npz", mask=np.stack([masks[k] for k in sorted(masks)], 1))
        pd_mask = str((out / "mask.npz").resolve())
        ids[pd_mask] = info.get("video_id", c.name)
        lines.append(json.dumps({"gt_mask": str((c / "mask.npz").resolve()), "gt_fps": 120,
                                 "gt_annotation": str((c / "clip_info.json").resolve()),
                                 "pd_mask": pd_mask, "pd_fps": getattr(wm, "fps", 16)}))
    cfg = vd / "eval_config.jsonl"
    cfg.write_text("\n".join(lines))
    res = vd / "pisa_eval.jsonl"
    subprocess.run([sys.executable, "eval.py", "--config_file", str(cfg.resolve()), "--output_path", str(res.resolve()),
                    "--task_name", ctx.eval_id, "--results_path", str((vd / "results.txt").resolve())], cwd=pisa_root, check=True)
    rows = []
    for line in open(res):                        # one JSON object per video (PISA eval.py)
        r = json.loads(line)
        rows.append(dict(eval_id=ctx.eval_id, video_id=ids[r["config"]["pd_mask"]], traj_l2=r["l2"],
                         mask_iou=r["iou"], chamfer=r["chamfer_distance"]))
    ctx.writer.write("pisabench_realvideo_metrics", rows, shard=ctx.eval_id)
    return dict(n=len(rows), failed=len(lines) - len(rows))


# ---------------------------------------------------------------------------
# Physion: 8 continuations per test video, official SlotFormer readout
# ---------------------------------------------------------------------------
def eval_physion(wm, ctx: EvalCtx, device, manifest="manifests/physion_test.jsonl", n_gen=8):
    from .physion_judge import PhysionJudge

    judge = PhysionJudge(device)
    hs = [h for h in load_manifest(manifest) if ctx.heldout is None or h.scenario == f"physion_{ctx.heldout}"]
    rows = []
    for h in hs:
        def make():
            n_pix = 4 * (h.num_cond_latent_frames - 1) + 1
            f = _frames_from_history(h, wm.height, wm.width, n_pix, h.meta.get("play_fps", wm.fps))
            return generate_videos(wm, f, h.prompt, h.hid, n_gen, ctx.gen_seed("physion", h.hid), ctx.setting,
                                   h.num_cond_latent_frames)
        vids = _cached(ctx.video_dir("physion") / h.hid, make)
        prefix = np.load(resolve(h.frames_path))["frames"][: h.num_history_frames]
        stride = max(1, int(round(h.fps / h.meta.get("play_fps", wm.fps))))
        probs = judge.contact_probabilities(prefix, vids, prefix_stride=stride)
        vid = h.meta.get("stimulus", h.hid)
        rows += [dict(eval_id=ctx.eval_id, video_id=vid, cont_idx=i, readout_prob=float(p)) for i, p in enumerate(probs)]
    ctx.writer.write("physion_continuations", rows, shard=ctx.eval_id)
    return dict(n_videos=len(hs), n=len(rows))


# ---------------------------------------------------------------------------
# Kubric distributional split (ours)
# ---------------------------------------------------------------------------
def eval_kubric(wm, ctx: EvalCtx, device, manifest="manifests/kubric_test.jsonl", n_gen=64):
    from ..readouts.binning import load_edges
    from .judges import kubric_eval_outcome

    edges = {"throw": load_edges(resolve("readouts/throw_edges.json")),
             "collide": load_edges(resolve("readouts/collide_edges.json"))}
    rows = []
    for h in load_manifest(manifest):
        def make():
            f = _frames_from_history(h, wm.height, wm.width, 1, wm.fps)
            return generate_videos(wm, f, h.prompt, h.hid, n_gen, ctx.gen_seed("kubric", h.hid), ctx.setting)
        vids = _cached(ctx.video_dir("kubric") / h.hid, make)
        meta = {k: (resolve(v) if isinstance(v, str) and v.endswith(".npz") else v) for k, v in h.meta.items()}
        for i, v in enumerate(vids):
            c = kubric_eval_outcome(h.family, torch.from_numpy(v), meta, device, edges)
            rows.append(dict(eval_id=ctx.eval_id, scene_id=h.meta.get("scene_id", h.hid), gen_idx=i, cell=-1 if c is None else int(c)))
    ctx.writer.write("kubric_generations", rows, shard=ctx.eval_id)
    return dict(n=len(rows), unreadable=float(np.mean([r["cell"] == -1 for r in rows])))


# ---------------------------------------------------------------------------
# PAWBench (official PAWEval, Gemini 3.5 Flash judge via OpenRouter)
# ---------------------------------------------------------------------------
def pawbench_scene_labels(bench: Path) -> dict:
    """scene_id -> (split, ordered labels): calibration labels in reference_distribution order,
    coverage labels in outcome_labels order (the order used by pawbench_reference)."""
    manifest = json.loads((bench / "manifest.json").read_text())
    out = {}
    for line in (bench / manifest["scene_table"]).read_text().splitlines():
        if not line.strip():
            continue
        s = json.loads(line)
        labels = list(s["reference_distribution"]) if s["split"] == "calibration" else list(s["outcome_labels"])
        out[s["scene_id"]] = (s["split"], labels)
    return out


def eval_pawbench(wm, ctx: EvalCtx, device, n_gen=50, root="third_party/PAWBench"):
    sys.path.insert(0, os.path.join(root, "examples"))
    from generate_diffusers import load_scenes   # official scene loader (manifest.json + scenes.jsonl)

    bench = Path(resolve("pawbench"))
    vd = ctx.video_dir("pawbench")
    for sc in load_scenes(bench):
        sd = vd / sc.scene_id
        if (sd / f"r{n_gen - 1:03d}.mp4").exists():
            continue
        f0 = _frames_from_image(str(sc.source_image), wm.height, wm.width)
        vids = generate_videos(wm, f0, sc.prompt, sc.scene_id, n_gen, ctx.gen_seed("paw", sc.scene_id), ctx.setting)
        import imageio.v3 as iio
        sd.mkdir(parents=True, exist_ok=True)
        for i, v in enumerate(vids):
            iio.imwrite(sd / f"r{i:03d}.mp4", v, fps=wm.fps, codec="libx264", quality=9)
    outdir = vd / "paweval"
    if not (outdir / "rows.jsonl").exists():
        subprocess.run([sys.executable, "evaluate.py", "--benchmark", str(bench), "--videos", str(vd.resolve()),
                        "--output", str(outdir.resolve()), "--model", ctx.eval_id,
                        "--vlm-base-url", "https://openrouter.ai/api/v1", "--vlm-model", "google/gemini-3.5-flash",
                        "--vlm-api-key-env", "OPENROUTER_API_KEY"], cwd=root, check=True)
    labels = pawbench_scene_labels(bench)
    rows = {"calibration": [], "coverage": []}
    for line in open(outdir / "rows.jsonl"):
        r = json.loads(line)
        if r.get("observation") == "infrastructure_failure":
            raise RuntimeError(f"PAWEval infrastructure failure for {r.get('sample_id')}; re-run the pass")
        split, lab = labels[r["scene_id"]]
        out = lab.index(r["outcome_label"]) if r.get("observation") == "outcome" else -1
        rows[split].append(dict(eval_id=ctx.eval_id, scene_id=r["scene_id"], video_idx=int(r["repeat_index"]), outcome=out))
    ctx.writer.write("pawbench_calibration_generations", rows["calibration"], shard=ctx.eval_id)
    ctx.writer.write("pawbench_coverage_generations", rows["coverage"], shard=ctx.eval_id)
    return {k: len(v) for k, v in rows.items()}


# ---------------------------------------------------------------------------
# CaliBench (official Gemini extraction, 3 votes)
# ---------------------------------------------------------------------------
def _out_of_schema(raw: str, num_outcomes: int, outcome_map: dict | None) -> bool:
    """A reply that names a result outside the scene's outcome set (not a null)."""
    t = raw.strip().lower()
    if re.search(r"\bnull\b", t):
        return False
    if outcome_map is not None:
        return not any(re.search(rf"\b{re.escape(k)}\b", t) for k in outcome_map) and bool(re.search(r"[a-z]", t))
    nums = [int(m) for m in re.findall(r"\d+", t)]
    return bool(nums) and all(not (1 <= n <= num_outcomes) for n in nums)


def calibench_outcomes(bins: dict, log: dict | None, num_outcomes: int, outcome_map: dict | None) -> list:
    """Official bins (1-indexed or None) -> '0'..'k-1', 'K' (readable but impossible) or '-1'."""
    raws = {e["seed"]: e.get("raw", []) for e in (log or {}).get("responses", [])}   # analysis/vlm_logs layout
    out = []
    for r in bins["rollouts"]:
        if r["bin"] is not None:
            out.append((r["seed"], str(int(r["bin"]) - 1)))
            continue
        votes = [_out_of_schema(x, num_outcomes, outcome_map) for x in raws.get(r["seed"], [])]
        out.append((r["seed"], "K" if votes and sum(votes) * 2 > len(votes) else "-1"))
    return out


def eval_calibench(wm, ctx: EvalCtx, device, n_gen=32, root="third_party/CaliBench"):
    sys.path.insert(0, root)
    from scenes import SCENES   # official scene table (frame stem + prompt)

    model_tag = ctx.eval_id
    for name, sc in SCENES.items():
        d = Path(root) / "rollouts" / name / model_tag
        if (d / f"seed_{n_gen - 1}.mp4").exists():
            continue
        frame = next((Path(root) / "conditioning_frames").glob(sc["frame"] + ".*"))
        f0 = _frames_from_image(str(frame), wm.height, wm.width)
        vids = generate_videos(wm, f0, sc["prompt"], name, n_gen, ctx.gen_seed("cali", name), ctx.setting)
        import imageio.v3 as iio
        d.mkdir(parents=True, exist_ok=True)
        for i, v in enumerate(vids):
            iio.imwrite(d / f"seed_{i}.mp4", v, fps=wm.fps, codec="libx264", quality=9)
    code = ("import sys, asyncio; sys.path.insert(0, '.'); import extract_bin as E;"
            f"E.KNOWN_MODELS = [{model_tag!r}]; asyncio.run(E.main_async(list(E.SCENES), [{model_tag!r}], n_votes=3))")
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)
    sys.path.insert(0, root)
    import extract_bin as E  # noqa: E402  (scene prompts: num_outcomes, outcome_map)
    rows = []
    for name in E.SCENES:
        bins = json.load(open(Path(root) / "analysis" / f"{name}_{model_tag}_bins.json"))
        lp = Path(root) / "analysis" / "vlm_logs" / f"{name}_{model_tag}.json"
        log = json.load(open(lp)) if lp.exists() else None
        spec = E.SCENES[name]
        for seed, o in calibench_outcomes(bins, log, spec["num_outcomes"], spec.get("outcome_map")):
            rows.append(dict(eval_id=ctx.eval_id, scene_id=name, video_idx=int(seed), outcome=o))
    ctx.writer.write("calibench_generations", rows, shard=ctx.eval_id)
    return dict(n=len(rows))


# ---------------------------------------------------------------------------
# Physics-IQ (original benchmark, i2v, 4 runs) and VBench-I2V
# ---------------------------------------------------------------------------
PIQ_VIEWS = ("perspective-left", "perspective-center", "perspective-right")


def _floats(x):
    if isinstance(x, str):
        return np.asarray(ast.literal_eval(x), float)
    return np.asarray(x, float)


def physicsiq_rows(csv_path: Path, eval_id: str, run_idx: int) -> tuple[list, list]:
    """Official per-run CSV (one row per scenario, metrics per view) -> per-scene records."""
    df = pd.read_csv(csv_path)
    gen, var = [], []
    for _, r in df.iterrows():
        sid = str(r["scenario"])
        gen.append(dict(eval_id=eval_id, scene_id=sid, run_idx=run_idx,
                        spatial_iou=float(np.mean([r[f"spatial_iou_v1_{v}"] for v in PIQ_VIEWS])),
                        spatiotemporal_iou=float(np.mean(np.concatenate([_floats(r[f"spatiotemporal_iou_v1_{v}"]) for v in PIQ_VIEWS]))),
                        weighted_spatial_iou=float(np.mean([r[f"weighted_spatial_iou_v1_{v}"] for v in PIQ_VIEWS])),
                        mse=float(np.mean(np.concatenate([_floats(r[f"v1_mse_{v}"]) for v in PIQ_VIEWS])))))
        if f"variance_spatial_{PIQ_VIEWS[0]}" in r:
            var.append(dict(scene_id=sid,
                            spatial_iou=float(np.mean([r[f"variance_spatial_{v}"] for v in PIQ_VIEWS])),
                            spatiotemporal_iou=float(np.mean(np.concatenate([_floats(r[f"variance_spatiotemporal_iou_{v}"]) for v in PIQ_VIEWS]))),
                            weighted_spatial_iou=float(np.mean([r[f"variance_weighted_spatial_{v}"] for v in PIQ_VIEWS])),
                            mse=float(np.mean(np.concatenate([_floats(r[f"variance_mse_{v}"]) for v in PIQ_VIEWS])))))
    return gen, var


def eval_physics_iq(wm, ctx: EvalCtx, device, runs=4, root="third_party/physics-IQ-benchmark"):
    """Original Physics-IQ, i2v: switch frame + original prompt, 5 s videos, 4 runs (198 scenes)."""
    import csv

    import imageio.v3 as iio

    bench = Path(resolve("physics_iq"))
    rows = [r for r in csv.DictReader(open(Path(root) / "descriptions" / "descriptions_original.csv"))
            if "take-1" in r["scenario"]][:198]
    switch = {p.name.split("_")[0]: p for p in (bench / "physics-IQ-benchmark" / "switch-frames").glob("*.jpg")}
    n_frames = (int(5 * wm.fps) // 4) * 4 + 1                    # 5 seconds, trimmed by the evaluator
    folders = []
    for r_ in range(1, runs + 1):
        out = ctx.video_dir("physics_iq") / f"{ctx.eval_id}-op-run_{r_:02d}"
        folders.append(out)
        out.mkdir(parents=True, exist_ok=True)
        for row in rows:
            sid = row["scenario"].split("_")[0]
            target = out / row["generated_video_name"]
            if target.exists():
                continue
            f0 = _frames_from_image(str(switch[sid]), wm.height, wm.width)
            old, wm.num_frames = wm.num_frames, n_frames
            try:
                vids = generate_videos(wm, f0, row["description"], sid, 1, ctx.gen_seed(f"piq{r_}", sid), ctx.setting)
            finally:
                wm.num_frames = old
            iio.imwrite(target, vids[0], fps=wm.fps, codec="libx264", quality=9)
    outdir = ctx.video_dir("physics_iq") / "results"
    subprocess.run([sys.executable, "physiq/run_physics_iq.py", "--input_folders", *map(str, folders),
                    "--output_folder", str(outdir), "--descriptions_file", "descriptions/descriptions_original.csv",
                    "--benchmark_base_folder", str(bench), "--original_physics_iq"], cwd=root, check=True)
    gen, var = [], []
    for i, f in enumerate(folders):
        csvp = next(outdir.rglob(f"results/{f.name}.csv"))
        g, v = physicsiq_rows(csvp, ctx.eval_id, i)
        gen += g
        var = var or v
    ctx.writer.write("physicsiq_generations", gen, shard=ctx.eval_id)
    if var:   # physical variance (take 1 vs take 2) is a property of the benchmark: one reference table
        ref = ctx.writer.root / "physicsiq_physical_variance"
        if not ref.exists():
            ctx.writer.write("physicsiq_physical_variance", var, shard="all")
    return dict(n=len(gen))


def eval_vbench_i2v(wm, ctx: EvalCtx, device):
    """VBench-I2V official suite (vbench2_beta_i2v); per-item dynamic degree is recorded."""
    from vbench2_beta_i2v import VBenchI2V

    info = resolve("vbench_i2v/vbench2_i2v_full_info.json")
    crop_dir = Path(resolve("vbench_i2v/crop/7-4"))
    vd = ctx.video_dir("vbench_i2v")
    items = []
    for img in sorted(crop_dir.glob("*.jpg")):
        prompt = img.stem
        target = vd / f"{prompt}-0.mp4"                      # one video per image-prompt pair
        items.append((prompt, target))
        if target.exists():
            continue
        vids = generate_videos(wm, _frames_from_image(str(img), wm.height, wm.width), prompt, prompt, 1,
                               ctx.gen_seed("vb", prompt), ctx.setting)
        import imageio.v3 as iio
        target.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(target, vids[0], fps=wm.fps, codec="libx264", quality=9)
    dims = ["i2v_subject", "i2v_background", "subject_consistency", "background_consistency",
            "motion_smoothness", "dynamic_degree", "aesthetic_quality", "imaging_quality"]
    ev = VBenchI2V(device, info, str(vd / "vbench_out"))
    ev.evaluate(videos_path=str(vd), name=ctx.eval_id, dimension_list=dims, resolution="7-4")
    res = json.load(open(next((vd / "vbench_out").glob("*_eval_results.json"))))
    per_video = {Path(x["video_path"]).name: x["video_results"] for x in res["dynamic_degree"][1]}
    rows = [dict(eval_id=ctx.eval_id, item_id=f"VB{i:04d}", dynamic=int(bool(per_video[t.name])))
            for i, (_, t) in enumerate(items) if t.name in per_video]
    ctx.writer.write("vbench_i2v_dynamic", rows, shard=ctx.eval_id)
    (vd / "item_index.json").write_text(json.dumps({f"VB{i:04d}": p for i, (p, _) in enumerate(items)}))
    return {d: res[d][0] for d in dims if d in res}


# ---------------------------------------------------------------------------
# Gamma_u: dispersion hidden by shared initial noise (Table S7)
# ---------------------------------------------------------------------------
def eval_gamma_u(wm, ctx: EvalCtx, device, manifest="pisabench_dist/frames.jsonl", groups=16, frame_k=16,
                 noise_label="train"):
    """For each frame and replay group: a reference generation, one with independent x_T and one
    with x_T tied to the reference (same step noise law); records landing by protocol frame 16."""
    from ..models.base import HistoryBatch, seeded_generator
    from .judges import pisa_landing_frame

    frames = [json.loads(l) for l in open(resolve(manifest))]
    rows = []
    for fr in frames:
        f0 = _frames_from_image(resolve(fr["image"]), wm.height, wm.width)
        obj = _rs(np.load(resolve(fr["object_mask0"]))["mask"], wm.height, wm.width)
        ground = _rs(np.load(resolve(fr["ground_mask0"]))["mask"], wm.height, wm.width)
        for g in range(groups):
            hb = HistoryBatch([fr["id"]], f0[None], [fr["prompt"]], 1)
            cond = wm.encode(hb).repeat_interleave(3)
            x_init = seeded_generator(wm.device, "gamma", g, fr["id"], "ref")
            gens = [seeded_generator(wm.device, "gamma", g, fr["id"], k) for k in range(3)]
            shape = (3, *cond.latent_shape)
            z_ref = torch.randn(shape[1:], generator=x_init, device=x_init.device).to(wm.device)
            z_ind = torch.randn(shape[1:], generator=gens[1], device=gens[1].device).to(wm.device)
            traj = _rollout_with_init(wm, cond, torch.stack([z_ref, z_ind, z_ref]), gens, ctx.setting.noise_mult)
            vids = wm.decode(traj)
            land = [pisa_landing_frame(v, obj, ground, device) for v in vids]
            if any(x is None for x in land):
                continue                                   # replay groups need all three readable
            b = [int(to_protocol_frame(x, wm.fps) <= frame_k) for x in land]
            rows.append(dict(model=ctx.model_code, sampler_noise=noise_label, frame_id=fr["frame_id"], replay_group=g,
                             reference_landed_by_16=b[0], free_noise_landed_by_16=b[1], tied_noise_landed_by_16=b[2]))
    ctx.writer.write("shared_noise_replays", rows, shard=f"{ctx.model_code}_{noise_label}")
    return dict(n=len(rows))


@torch.no_grad()
def _rollout_with_init(wm, cond, x0, gens, noise_mult):
    from ..models.base import _randn

    S_ = wm.num_steps
    sched = wm.schedule(S_)
    x = x0 * float(sched.get("init_sigma", 1.0))
    for i in range(S_):
        out = wm.model_output(x, wm.step_value(sched, i, x.shape[0]), cond)
        noise = torch.stack([_randn(x.shape[1:], g, wm.device) for g in gens])
        x, _, _, _ = wm._step(out, x, i, sched, noise=noise, noise_mult=noise_mult, cond=cond)
    return wm.model_input(x, cond)


BENCHES = {
    "pisabench_dist": eval_pisabench_dist,
    "pisabench_real": eval_pisabench_real,
    "physion": eval_physion,
    "kubric": eval_kubric,
    "pawbench": eval_pawbench,
    "calibench": eval_calibench,
    "physics_iq": eval_physics_iq,
    "vbench_i2v": eval_vbench_i2v,
    "gamma_u": eval_gamma_u,
}
