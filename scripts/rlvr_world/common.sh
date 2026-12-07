# shared settings for the iVideoGPT (RT-1) experiments; source after scripts/env.sh
RLVR="$SIBPO_ROOT/third_party/RLVR-World/vid_wm/verl"
TOK=thuml/rt1-compressive-tokenizer
BASE=thuml/rt1-world-model-multi-step-base
RT1="$SIBPO_DATA/rt1_npz"
G=8                                   # siblings per history (paper: G = 8 for every model)
NGPU=${NGPU:-4}
COMMON="actor_rollout_ref.rollout.n=$G processor.tokenizer.path=$TOK actor_rollout_ref.model.path=$BASE \
        data.video.dataset_path=$RT1 trainer.n_gpus_per_node=$NGPU trainer.nnodes=1 trainer.save_freq=50 \
        trainer.logger=[console] trainer.val_before_train=False trainer.test_freq=-1"
STEPS=150                             # 150 updates, as for the video models
KL_COEF=0.01                          # fixed for the token model (no validation sweep); registry: IVG_HPARAMS
LR=1e-5
