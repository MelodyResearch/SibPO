"""RT-1 multi-step prediction records of one iVideoGPT evaluation pass (Table S3, App. E).

For each of the first 256 RT-1 test segments, 100 futures are sampled with the recorded
actions; every future is scored against the recorded frames (MSE and LPIPS, x1e-2, the
single-sample errors of RLVR-World's protocol), and the first 32 futures give the history's
dispersion (mean pairwise L1 distance, x1e-2).

    python -m sibpo.integrations.rlvr_world.rt1_eval --wm_path <ckpt> --dataset_path $SIBPO_DATA/rt1_npz --eval_id IV0004

Writes records/rt1_generations/<eval_id>.csv and records/rt1_history_dispersion/<eval_id>.csv.
"""
from __future__ import annotations

import argparse
import argparse as _ap
import os

import torch

from ...records.io import RecordWriter
from .token_dpo import ACTION_DIM, TOKENS_PER_FRAME, VISUAL_TOKEN_NUM, _import_rlvr, sample_frames


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlvr_root", default="third_party/RLVR-World")
    ap.add_argument("--wm_path", required=True)
    ap.add_argument("--tokenizer", default="thuml/rt1-compressive-tokenizer")
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--n", type=int, default=100, help="futures per history")
    ap.add_argument("--n_disp", type=int, default=32, help="futures entering the dispersion")
    ap.add_argument("--histories", type=int, default=256)
    ap.add_argument("--eval_id", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import lpips
    from transformers import AutoModelForCausalLM

    torch.manual_seed(a.seed)
    Proc = _import_rlvr(a.rlvr_root)
    from ivideogpt.ctx_tokenizer import CompressiveVQModelFSQ
    from ivideogpt.data import DATASET_NAMED_MIXES, EvalDataLoader

    dev = torch.device("cuda")
    tok = CompressiveVQModelFSQ.from_pretrained(a.tokenizer).to(dev).eval()
    model = AutoModelForCausalLM.from_pretrained(a.wm_path, torch_dtype=torch.bfloat16).to(dev).eval()
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    proc = Proc(_ap.Namespace(visual_token_num=VISUAL_TOKEN_NUM, action_bins=256, tokenizer_micro_batch_size=None,
                              action_ranges_path=os.path.join(a.rlvr_root, "vid_wm/ivideogpt/configs/vgpt/frac_action_ranges.pth")), tok)
    loader = EvalDataLoader(parent_dir=a.dataset_path, datasets=DATASET_NAMED_MIXES["frac"], batch_size=1, num_workers=2,
                            train=False, image_size=[256, 320], segment_length=8, random_ctx_frame=True, load_action=True)
    tpf = TOKENS_PER_FRAME + ACTION_DIM
    gen_rows, disp_rows = [], []
    for k, (pixels, actions) in enumerate(loader):
        if k == a.histories:
            break
        hid = f"RT{k:03d}"
        enc, _, ctx = proc(pixels.to(dev), actions.to(dev), return_interpolated=True, return_ctx_tokens=True)
        ids = enc["input_ids"]
        ctx_len = ids.shape[1] - 7 * tpf
        act = ids[:, ctx_len:].view(1, 7, tpf)[:, :, TOKENS_PER_FRAME:]
        gt = pixels.to(dev)[0, -7:].float()                                   # recorded future frames, [7, 3, H, W] in [0, 1]
        futs = []
        for g in range(a.n):
            seq = sample_frames(model, ids[:, :ctx_len], act, TOKENS_PER_FRAME, 7)
            fut = seq[:, ctx_len:].view(1, 7, tpf)[:, :, :TOKENS_PER_FRAME].clamp(0, VISUAL_TOKEN_NUM - 1)
            v = tok.detokenize(ctx - VISUAL_TOKEN_NUM, fut).clamp(0, 1)[0, 1:].float()   # [7, 3, H, W]
            mse = float(((v - gt) ** 2).mean())
            lpv = float(lp(v * 2 - 1, gt * 2 - 1).mean())
            gen_rows.append(dict(eval_id=a.eval_id, history_id=hid, gen_idx=g, mse_x1e2=100 * mse, lpips_x1e2=100 * lpv))
            if g < a.n_disp:
                futs.append(v.flatten().cpu())
        f = torch.stack(futs)
        d = torch.cdist(f, f, p=1) / f.shape[1]
        disp_rows.append(dict(eval_id=a.eval_id, history_id=hid,
                              dispersion_l1_x1e2_first32=100 * float(d.sum() / (len(futs) * (len(futs) - 1)))))
    w = RecordWriter()
    w.write("rt1_generations", gen_rows, shard=a.eval_id)
    w.write("rt1_history_dispersion", disp_rows, shard=a.eval_id)
    print(f"{a.eval_id}: {len(disp_rows)} histories, {len(gen_rows)} generations recorded")


if __name__ == "__main__":
    main()
