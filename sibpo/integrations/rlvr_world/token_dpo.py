"""DynamicsBoost on the token world model (iVideoGPT): asymmetric DPO on token log-probs.

For each RT-1 training segment (context frame + 7 future frames + actions) we build a
preference pair with the frozen base model:
    winner: the first N2 future frames are the recorded tokens, the rest is sampled;
    loser : only the shared prefix (N1 = 0 future frames) is recorded, the rest sampled.
The DPO loss uses the summed token log-probs of every future frame AFTER the shared
prefix, normalised by their number (asymmetric DPO), against the frozen reference.

Run (single node, 4 GPUs):
    accelerate launch -m sibpo.integrations.rlvr_world.token_dpo --rlvr_root third_party/RLVR-World \
        --dataset_path $SIBPO_DATA/rt1_npz --out $SIBPO_OUT/runs/ivideogpt__dynamicsboost__s0 --seed 0
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

import torch
import torch.nn.functional as F


VISUAL_TOKEN_NUM = 4375   # ctx tokens are offset by 4375, actions by 2 * 4375 (bos = 9006)
TOKENS_PER_FRAME = 80     # compressive tokenizer, dynamics tokens per future frame
ACTION_DIM = 13           # RT-1 action tokens per frame


def _import_rlvr(root):
    sys.path.insert(0, os.path.join(root, "vid_wm", "ivideogpt"))
    from ivideogpt.processor import ContextMultiStepPredictionProcessor
    return ContextMultiStepPredictionProcessor


@torch.no_grad()
def sample_frames(model, prefix_ids, action_ids, tokens_per_frame, n_frames, top_k=100):
    """Frame-by-frame sampling, inserting the recorded action tokens after each frame."""
    ids = prefix_ids
    for f in range(n_frames):
        out = model.generate(ids, max_new_tokens=tokens_per_frame, do_sample=True, top_k=top_k,
                             pad_token_id=0, use_cache=True)
        ids = torch.cat([out, action_ids[:, f]], dim=1)
    return ids


def seq_logprob(model, ids, start, end):
    logits = model(ids[:, :end]).logits[:, start - 1:end - 1].float()
    lp = torch.gather(F.log_softmax(logits, -1), 2, ids[:, start:end, None]).squeeze(-1)
    return lp.sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlvr_root", default="third_party/RLVR-World")
    ap.add_argument("--base", default="thuml/rt1-world-model-multi-step-base")
    ap.add_argument("--tokenizer", default="thuml/rt1-compressive-tokenizer")
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--updates", type=int, default=150)
    ap.add_argument("--batch_histories", type=int, default=16)
    ap.add_argument("--pairs_per_history", type=int, default=4)   # G / 2
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--long_prefix", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()

    from accelerate import Accelerator
    from transformers import AutoModelForCausalLM

    acc = Accelerator(mixed_precision="bf16")
    torch.manual_seed(a.seed + acc.process_index)
    Proc = _import_rlvr(a.rlvr_root)
    from ivideogpt.ctx_tokenizer import CompressiveVQModelFSQ
    from ivideogpt.data import DATASET_NAMED_MIXES, SimpleRoboticDataLoaderv2

    tok = CompressiveVQModelFSQ.from_pretrained(a.tokenizer).to(acc.device).eval()
    policy = AutoModelForCausalLM.from_pretrained(a.base).to(acc.device)
    ref = copy.deepcopy(policy).eval().requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr)
    proc_cfg = argparse.Namespace(visual_token_num=VISUAL_TOKEN_NUM, action_bins=256, tokenizer_micro_batch_size=None,
                                  action_ranges_path=os.path.join(a.rlvr_root, "vid_wm/ivideogpt/configs/vgpt/frac_action_ranges.pth"))
    processor = Proc(proc_cfg, tok)
    loader = SimpleRoboticDataLoaderv2(
        parent_dir=a.dataset_path, datasets=DATASET_NAMED_MIXES["frac"], batch_size=a.batch_histories,
        num_workers=4, train=True, maxsize=None, image_size=[256, 320], no_aug=True,
        brightness=[1, 1], contrast=[1, 1], saturation=[1, 1], hue=[0, 0],
        random_resized_crop_scale=(1.0, 1.0), random_resized_crop_ratio=(1.25, 1.25),
        random_selection=False, segment_length=8, context_length=None, stepsize=1, segment_horizon=None,
        random_ctx_frame=True, load_action=True)
    policy, opt = acc.prepare(policy, opt)
    tpf = TOKENS_PER_FRAME + ACTION_DIM
    for u, (pixels, actions) in zip(range(a.updates), loader):
        enc = processor(pixels.to(acc.device), actions.to(acc.device))
        ids = enc["input_ids"]
        ctx_len = ids.shape[1] - 7 * tpf
        act = ids[:, ctx_len:].view(ids.shape[0], 7, tpf)[:, :, TOKENS_PER_FRAME:]
        losses = []
        for k in range(a.pairs_per_history):
            n2 = a.long_prefix[k % len(a.long_prefix)]
            with torch.no_grad():
                win = sample_frames(ref, ids[:, : ctx_len + n2 * tpf], act[:, n2:], TOKENS_PER_FRAME, 7 - n2)
                lose = sample_frames(ref, ids[:, :ctx_len], act, TOKENS_PER_FRAME, 7)
            start, end = ctx_len, ctx_len + 7 * tpf
            norm = float(7)
            pw = seq_logprob(policy, win, start, end) / norm
            pl = seq_logprob(policy, lose, start, end) / norm
            with torch.no_grad():
                rw = seq_logprob(ref, win, start, end) / norm
                rl = seq_logprob(ref, lose, start, end) / norm
            losses.append(-F.logsigmoid(a.beta * ((pw - rw) - (pl - rl))).mean())
        loss = torch.stack(losses).mean()
        acc.backward(loss)
        opt.step()
        opt.zero_grad()
        if acc.is_main_process and u % 10 == 0:
            print(f"update {u} dpo_loss {loss.item():.4f}", flush=True)
    if acc.is_main_process:
        os.makedirs(a.out, exist_ok=True)
        acc.unwrap_model(policy).save_pretrained(os.path.join(a.out, "merged_ckpt"))
        open(os.path.join(a.out, "DONE"), "w").write("ok\n")


if __name__ == "__main__":
    main()
