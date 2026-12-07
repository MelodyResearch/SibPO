"""Real2Sim policy evaluation with the iVideoGPT world model (Table S3).

Protocol (Appendix C "RT-1 and Real2Sim"): five open policies with real-robot evaluations
in SIMPLER (RT-1 begin / 15% / converged, RT-1-X, Octo-Base) x ten Google-Robot task
variants with reported real success rates = 50 policy-task pairs, 20 world-model rollouts
each from fixed initial frames; task completion is judged with a criterion fixed BEFORE
evaluation (a VLM yes/no question on the last frame, prompts below); estimated rates are
compared with SIMPLER's real-robot rates (MAE, Pearson rho, Brier).

    python -m sibpo.integrations.rlvr_world.real2sim --wm_path <merged ckpt> --out <dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import runpy
import subprocess
import sys

import numpy as np

TASKS = ["pick coke can horizontal", "pick coke can vertical", "pick coke can standing", "move near"]
for drawer in ("top", "middle", "bottom"):
    TASKS.extend([f"open {drawer} drawer", f"close {drawer} drawer"])

POLICY_NAMES = {"rt-1-converged": "RT-1 (Converged)", "rt-1-15pct": "RT-1 (15%)", "rt-1-begin": "RT-1 (Begin)",
                "rt-1-x": "RT-1-X", "octo-base": "Octo-Base"}
TASK_NAMES = {t: (t.replace("pick coke can ", "pick coke can (") + ")" if t.startswith("pick coke can") else t) for t in TASKS}

INSTRUCTION = {
    "pick coke can horizontal": "pick coke can", "pick coke can vertical": "pick coke can",
    "pick coke can standing": "pick coke can", "move near": "move near",
    **{f"{a} {d} drawer": f"{a} {d} drawer" for a in ("open", "close") for d in ("top", "middle", "bottom")},
}

# fixed success criteria (written before any evaluation)
CRITERION = {
    "pick coke can": "Is the robot gripper holding the coke can lifted above the table? Answer yes or no.",
    "move near": "Has the object been placed right next to the target object? Answer yes or no.",
    **{f"open {d} drawer": f"Is the {d} drawer of the cabinet open? Answer yes or no." for d in ("top", "middle", "bottom")},
    **{f"close {d} drawer": f"Is the {d} drawer of the cabinet fully closed? Answer yes or no." for d in ("top", "middle", "bottom")},
}

POLICIES = {  # SimplerEnv checkpoints (gsutil -m cp -r gs://gdm-robotics-open-x-embodiment/... ; see 01_download_weights.sh)
    "rt-1-converged": "checkpoints/simpler/rt_1_tf_trained_for_000400120",
    "rt-1-15pct": "checkpoints/simpler/rt_1_tf_trained_for_000058240",
    "rt-1-begin": "checkpoints/simpler/rt_1_tf_trained_for_000001120",
    "rt-1-x": "checkpoints/simpler/rt_1_x_tf_trained_for_002272480_step",
    "octo-base": "octo:hf://rail-berkeley/octo-base",
}


class OctoAsRT1:
    """Octo-Base behind RT-1's raw-action interface (what eval_runenv.get_action expects)."""

    def __init__(self, saved_model_path):
        from simpler_env.policies.octo.octo_model import OctoInference

        self.p = OctoInference(model_type="octo-base", policy_setup="google_robot")

    def reset(self, task):
        self.p.reset(task)

    def step(self, image):
        raw, _ = self.p.step(image)
        act = {
            "world_vector": raw["world_vector"], "rotation_delta": raw["rotation_delta"],
            "gripper_closedness_action": 1.0 - 2.0 * raw["open_gripper"],   # RT-1 convention: +1 close
            "terminate_episode": np.array([0, 1, 0], dtype=np.int32),
            "base_displacement_vector": np.zeros(2), "base_displacement_vertical_rotation": np.zeros(1),
        }
        return act, act


def _run_eval_runenv(rlvr_root, args):
    """Execute RLVR-World's eval_runenv.py with an RT-1/Octo policy factory."""
    sys.path.insert(0, os.path.join(rlvr_root, "vid_wm", "ivideogpt"))
    import rt1_inference

    orig = rt1_inference.RT1Inference

    def factory(saved_model_path):
        return OctoAsRT1(saved_model_path) if saved_model_path.startswith("octo:") else orig(saved_model_path=saved_model_path)

    rt1_inference.RT1Inference = factory
    sys.argv = ["eval_runenv.py"] + args
    cwd = os.getcwd()
    os.chdir(os.path.join(rlvr_root, "vid_wm", "ivideogpt"))
    try:
        runpy.run_path("eval_runenv.py", run_name="__main__")
    finally:
        os.chdir(cwd)


class VLMJudge:
    def __init__(self, name="Qwen/Qwen2.5-VL-7B-Instruct", device="cuda"):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.proc = AutoProcessor.from_pretrained(name)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(name, torch_dtype="auto").to(device).eval()
        self.device = device

    def yes(self, image, question) -> bool:
        from PIL import Image
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[Image.fromarray(image)], return_tensors="pt").to(self.device)
        out = self.model.generate(**inp, max_new_tokens=3, do_sample=False)
        ans = self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return ans.strip().lower().startswith("yes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlvr_root", default="third_party/RLVR-World")
    ap.add_argument("--wm_path", required=True, help="merged iVideoGPT transformer checkpoint")
    ap.add_argument("--tokenizer", default="thuml/rt1-compressive-tokenizer")
    ap.add_argument("--frames_root", default=os.path.join(os.environ.get("SIBPO_DATA", "data"), "real2sim_frames"))
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval_id", required=True, help="registry eval id; rows go to records/real2sim_rollouts")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    judge = None
    rows = []
    for task in TASKS:
        for pol, path in POLICIES.items():
            od = os.path.join(a.out, f"{pol}__{task.replace(' ', '_')}")
            if not glob.glob(os.path.join(od, "images", "*", "interact-*.gif")):
                args = ["--per_device_eval_batch_size", "1", "--config_name", "configs/vgpt/ctx_llama_small.json",
                        "--dataset_path", os.path.join(a.frames_root, task.replace(" ", "_")),
                        "--pretrained_model_name_or_path", a.tokenizer, "--pretrained_transformer_path", a.wm_path,
                        "--processor_type", "ctx_msp", "--max_decode_batchsize", "1", "--segment_length", "8",
                        "--gpu_memory_utilization", "0.75", "--repetition_penalty", "1.2", "--output_dir", od,
                        "--policy_model_path", (path if path.startswith("octo:") else os.path.join(os.environ.get("SIBPO_CKPT", os.path.abspath("checkpoints")), os.path.relpath(path, "checkpoints"))), "--task_instruction", INSTRUCTION[task],
                        "--max_eval_iters", str(a.rollouts), "--seed", str(a.seed)]
                # one fresh process per pair: eval_runenv builds its own vLLM engine
                code = ("import sys; from sibpo.integrations.rlvr_world.real2sim import _run_eval_runenv; "
                        f"_run_eval_runenv({a.rlvr_root!r}, {args!r})")
                subprocess.run([sys.executable, "-c", code], check=True)
            gifs = sorted(glob.glob(os.path.join(od, "images", "*", "interact-*.gif")))[: a.rollouts]
            if judge is None:
                judge = VLMJudge()
            import imageio.v3 as iio
            for k, g in enumerate(gifs):
                ok = judge.yes(iio.imread(g, index=-1), CRITERION[INSTRUCTION[task]])
                rows.append(dict(eval_id=a.eval_id, policy=POLICY_NAMES[pol], task=TASK_NAMES[task], rollout_idx=k,
                                 initial_frame_id=os.path.basename(os.path.dirname(g)), success=int(ok)))
    from ...records.io import RecordWriter
    RecordWriter().write("real2sim_rollouts", rows, shard=a.eval_id)
    print(f"{a.eval_id}: {len(rows)} Real2Sim rollouts recorded")


if __name__ == "__main__":
    main()
