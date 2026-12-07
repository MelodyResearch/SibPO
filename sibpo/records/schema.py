"""Record tables written by the pipeline.

Every number in the paper is computed from these tables, never from intermediate
summaries.  Each pipeline stage appends rows to its tables, and ``sibpo.analysis.tables``
reads the tables back to build every table cell and interval.

Kinds
-----
registry     the experiment plan: one row per training run / evaluation pass
             (written by scripts/09_build_registry.py)
reference    benchmark reference data (simulator Monte Carlo, re-simulations, human
             responses, analytic outcome distributions); written once by the data stages
observation  one row per generated sample and judge readout; written by sibpo.eval
log          per-update training diagnostics; written by the trainers
annotation   human annotation sheets (the readout columns are filled by the code, the
             annotator columns by people)
derived      appendix sweeps and figure counts computed from generations

Column names and meanings follow the paper's protocol (Appendix C); value conventions:
``-1`` = unreadable by the judge, ``K`` (CaliBench only) = readable but outside the
scene's outcome set.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Table:
    name: str
    kind: str
    columns: tuple
    key: tuple              # columns that identify a row
    shard_by: str | None    # column used to shard writes (one file per value), or None
    doc: str = ""


def _t(name, kind, cols, key, shard_by=None, doc=""):
    return Table(name, kind, tuple(cols.split(",")), tuple(key.split(",")), shard_by, doc)


TABLES: dict[str, Table] = {t.name: t for t in [
    # ---------------------------------------------------------------- registry
    _t("registry_training_runs", "registry",
       "run_id,model,method,data_regime,group_size,histories_per_update,updates,seed,init_from,lora_rank,kl_weight,"
       "learning_rate,gpus,gpu_type,precision,gpu_hours,note", "run_id",
       doc="training plan; gpu_hours is filled from the run's own wall clock after training"),
    _t("registry_evaluations", "registry",
       "eval_id,benchmark,model,method,data_regime,group_size,deployment,checkpoint_update,seed,n_units,"
       "n_gen_per_unit,heldout_scenario,guidance,sampler,sampler_noise_multiplier,training_run_id,source", "eval_id",
       doc="evaluation plan; every observation row carries an eval_id from this table"),
    # ---------------------------------------------------------------- PisaBench distribution protocol
    _t("pisabench_frames", "reference",
       "frame_id,object,image_elevation_tan,depth_min_m,depth_max_m,sim_iqr_frames,sim_mean_pairwise_frames,"
       "sim_width_quintile", "frame_id"),
    _t("pisabench_reference_mc", "reference",
       "frame_id,mc_idx,depth_m,camera_height_m,drop_height_m,landing_time_s,landing_frame", "frame_id,mc_idx"),
    _t("pisabench_generations", "observation", "eval_id,frame_id,gen_idx,landing_frame", "eval_id,frame_id,gen_idx",
       "eval_id"),
    _t("pisabench_simscene_iou_u25", "observation", "eval_id,frame_id,gen_idx,sim_mask_iou",
       "eval_id,frame_id,gen_idx", "eval_id"),
    _t("pisabench_realvideo_metrics", "observation", "eval_id,video_id,traj_l2,mask_iou,chamfer", "eval_id,video_id",
       "eval_id"),
    # ---------------------------------------------------------------- Physics-IQ / VBench
    _t("physicsiq_physical_variance", "reference",
       "scene_id,spatial_iou,spatiotemporal_iou,weighted_spatial_iou,mse", "scene_id"),
    _t("physicsiq_generations", "observation",
       "eval_id,scene_id,run_idx,spatial_iou,spatiotemporal_iou,weighted_spatial_iou,mse", "eval_id,scene_id,run_idx",
       "eval_id"),
    _t("vbench_i2v_dynamic", "observation", "eval_id,item_id,dynamic", "eval_id,item_id", "eval_id"),
    # ---------------------------------------------------------------- Physion
    _t("physion_stimuli", "reference", "video_id,scenario,true_contact", "video_id"),
    _t("physion_human_responses", "reference", "scenario,participant_id,excluded,video_id,response_contact",
       "participant_id,video_id"),
    _t("physion_continuations", "observation", "eval_id,video_id,cont_idx,readout_prob", "eval_id,video_id,cont_idx",
       "eval_id"),
    # ---------------------------------------------------------------- Kubric distributional split
    _t("kubric_training_pool", "reference",
       "family,history_id,visible_pose,restitution,initial_speed_mps,mass_ratio,outcome_value", "history_id"),
    _t("kubric_cells", "reference", "family,cell,lower,upper,definition", "family,cell"),
    _t("kubric_test_scenes", "reference", "scene_id,family,visible_pose", "scene_id"),
    _t("kubric_reference_reruns", "reference",
       "scene_id,rerun_idx,restitution,initial_speed_mps,mass_ratio,outcome_value,cell", "scene_id,rerun_idx"),
    _t("kubric_generations", "observation", "eval_id,scene_id,gen_idx,cell", "eval_id,scene_id,gen_idx", "eval_id"),
    # ---------------------------------------------------------------- PAWBench / CaliBench
    _t("pawbench_reference", "reference", "scene_id,scene,split,outcome,reference_prob", "scene_id,outcome"),
    _t("pawbench_scene_readability", "derived", "model,scene_id,passes_readability", "model,scene_id"),
    _t("pawbench_calibration_generations", "observation", "eval_id,scene_id,video_idx,outcome",
       "eval_id,scene_id,video_idx", "eval_id"),
    _t("pawbench_coverage_generations", "observation", "eval_id,scene_id,video_idx,outcome",
       "eval_id,scene_id,video_idx", "eval_id"),
    _t("calibench_reference", "reference", "scene_id,scene,outcome,reference_prob,expected_tvd_32_calibrated",
       "scene_id,outcome"),
    _t("calibench_generations", "observation", "eval_id,scene_id,video_idx,outcome", "eval_id,scene_id,video_idx",
       "eval_id"),
    # ---------------------------------------------------------------- iVideoGPT
    _t("rt1_generations", "observation", "eval_id,history_id,gen_idx,mse_x1e2,lpips_x1e2", "eval_id,history_id,gen_idx",
       "eval_id"),
    _t("rt1_history_dispersion", "observation", "eval_id,history_id,dispersion_l1_x1e2_first32", "eval_id,history_id",
       "eval_id"),
    _t("simpler_real_success_rates", "reference", "policy,task,real_success_rate,source", "policy,task"),
    _t("real2sim_rollouts", "observation", "eval_id,policy,task,rollout_idx,initial_frame_id,success",
       "eval_id,policy,task,rollout_idx", "eval_id"),
    # ---------------------------------------------------------------- appendix
    _t("shared_noise_replays", "observation",
       "model,sampler_noise,frame_id,replay_group,reference_landed_by_16,free_noise_landed_by_16,tied_noise_landed_by_16",
       "model,sampler_noise,frame_id,replay_group", "model"),
    _t("judge_readout_annotations", "annotation",
       "method,flip_prob,seed,video_id,annotator_1,annotator_2,readout_before_flip,flipped,training_readout",
       "method,flip_prob,seed,video_id", "method"),
    _t("recorded_readout_check", "observation", "video_id,simulator_landing_frame,training_readout", "video_id"),
    _t("readout_judge_agreement", "observation",
       "method,checkpoint_update,seed,video_id,official_judge_readable,readout_agrees_with_judge",
       "method,checkpoint_update,seed,video_id", "method"),
    _t("training_logs", "log",
       "run_id,update,kl_to_reference,mean_reward,advantage_scale_c,ppo_clip_fraction,"
       "frac_groups_with_two_or_more_outcome_cells", "run_id,update", "run_id"),
    _t("spread_matched_validation_sweep", "derived",
       "method,guidance,noise_multiplier,validation_scene,generated_mean_pairwise_frames,simulated_mean_pairwise_frames",
       "method,guidance,noise_multiplier,validation_scene", "method"),
    _t("figure_sample_counts", "derived",
       "figure,input,reference_share,model,method,n_generations,n_with_outcome,outcome", "figure,input,model,method",
       "figure"),
]}

# per-benchmark observation tables (registry_evaluations.benchmark -> tables written by that pass)
BENCH_TABLES = {
    "PisaBench-distribution": ("pisabench_generations",),
    "Physion-OCP": ("physion_continuations",),
    "Kubric-distributional": ("kubric_generations",),
    "PAWBench+CaliBench": ("pawbench_calibration_generations", "pawbench_coverage_generations", "calibench_generations"),
    "single-video (PisaBench real, Physics-IQ, VBench-I2V)": ("pisabench_realvideo_metrics", "physicsiq_generations",
                                                              "vbench_i2v_dynamic"),
    "single-video (PisaBench real)": ("pisabench_realvideo_metrics",),
    "iVideoGPT RT-1 + Real2Sim": ("rt1_generations", "rt1_history_dispersion", "real2sim_rollouts"),
}

UNREADABLE = -1
IMPOSSIBLE = "K"
