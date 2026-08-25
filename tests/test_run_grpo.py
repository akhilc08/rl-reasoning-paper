"""Tests for the Phase-2 real-run GRPO override builder (passk/train/run_grpo.py).

These encode WHY each override matters for a valid C0-baseline run, not just that a
key is present. The builder is the $0/no-GPU foundation of the AWS launcher (Phase-2
WIP file 1); it mirrors env/modal_app.py::build_overrides but at real-run scale, on
verl 0.8.0 confirmed keys.
"""
import pytest

from passk.train.run_grpo import build_command, build_overrides, main


def _kw(**over):
    base = dict(
        seed=1,
        beta=1e-4,  # C0 baseline = SimpleRL's verified value (D1); was 0.01 (unfaithful)
        steps=150,
        train_files="/data/train.parquet",
        val_files="/data/val.parquet",
        checkpoint_dir="/checkpoints/qwen_c0_s1",
        experiment_name="qwen25math1p5b_b0p01_s1",
    )
    base.update(over)
    return base


def _as_dict(overrides):
    d = {}
    for o in overrides:
        k, _, v = o.partition("=")
        d[k] = v
    return d


def test_seed_routes_to_data_seed():
    # data.seed is the swept axis distinguishing study seeds {1..5} for paired
    # comparisons (ADR-0006); it must carry the requested seed verbatim.
    d = _as_dict(build_overrides(**_kw(seed=4)))
    assert d["data.seed"] == "4"


def test_beta_is_kl_loss_not_kl_reward():
    # beta is THE identifier knob (ADR-0012). It must land on kl_loss_coef with use_kl_loss
    # on, and KL must NOT also be added to the reward, or the condition double-counts KL.
    # Whatever beta is passed must route through verbatim (the swept axis); the C0 baseline
    # value itself is 1e-4 (SimpleRL recipe, D1) -- asserted in test_c0_baseline_beta below.
    d = _as_dict(build_overrides(**_kw(beta=0.1)))
    assert d["actor_rollout_ref.actor.kl_loss_coef"] == "0.1"
    assert d["actor_rollout_ref.actor.use_kl_loss"] == "True"
    assert d["actor_rollout_ref.actor.kl_loss_type"] == "low_var_kl"
    assert d["algorithm.use_kl_in_reward"] == "False"


def test_c0_baseline_beta_matches_simplerl_recipe():
    # The C0 baseline KL coef is SimpleRL-Zoo's verified value (1e-4), NOT the old 0.01
    # that was 100x too strong and enshrined here before the 2026-06-18 audit (D1). The
    # ascending beta ladder sweeps UP from this anchor to separate KL drift from entropy.
    d = _as_dict(build_overrides(**_kw()))  # _kw default beta is the C0 value
    assert d["actor_rollout_ref.actor.kl_loss_coef"] == "0.0001"


def test_grpo_estimator_selected():
    d = _as_dict(build_overrides(**_kw()))
    assert d["algorithm.adv_estimator"] == "grpo"


def test_entropy_logging_enabled():
    # G0-critical: verl defaults calculate_entropy=False, but entropy is a primary
    # signal of the whole study. It must be explicitly on or the run is useless.
    d = _as_dict(build_overrides(**_kw()))
    assert d["actor_rollout_ref.actor.calculate_entropy"] == "True"
    assert d["actor_rollout_ref.rollout.calculate_log_probs"] == "True"


def test_c0_has_no_entropy_bonus():
    # C0 baseline must have zero entropy bonus; a nonzero coeff is condition C3, a
    # different cell of the matrix. Mislabeling here silently contaminates the baseline.
    d = _as_dict(build_overrides(**_kw()))
    assert d["actor_rollout_ref.actor.entropy_coeff"] == "0.0"


def test_steps_hard_caps_training():
    d = _as_dict(build_overrides(**_kw(steps=300)))
    assert d["trainer.total_training_steps"] == "300"


def test_batch_size_must_be_divisible_by_mini_batch():
    # verl requires train_batch_size % ppo_mini_batch_size == 0; a bad combo fails
    # only after the GPU spins up. Fail loud at build time ($0) instead.
    with pytest.raises(ValueError):
        build_overrides(**_kw(train_batch_size=512, ppo_mini_batch_size=300))


def test_wandb_logging_enabled_with_names():
    # Real runs (unlike the console-only tracer) must log to W&B with the given
    # project/experiment so seeds/conditions are distinguishable in the dashboard.
    d = _as_dict(build_overrides(**_kw(experiment_name="exp_x", wandb_project="proj_y")))
    assert d["trainer.logger"] == "[console,wandb]"
    assert d["trainer.project_name"] == "proj_y"
    assert d["trainer.experiment_name"] == "exp_x"


def test_checkpoint_dir_routes_to_default_local_dir():
    # On AWS this dir is the S3 MOUNT, so checkpoints survive box teardown.
    d = _as_dict(build_overrides(**_kw(checkpoint_dir="/checkpoints/run42")))
    assert d["trainer.default_local_dir"] == "/checkpoints/run42"


def test_checkpoint_is_hf_loadable():
    # Eval + G2 trace-dump load the checkpoint as plain HF; save_contents must include
    # hf_model or the downstream gates can't read the model.
    d = _as_dict(build_overrides(**_kw()))
    assert "hf_model" in d["actor_rollout_ref.actor.checkpoint.save_contents"]


def test_response_length_defaults_to_qwen_native_context():
    # Qwen2.5-Math base native ctx is 4096; SimpleRL's 8192 needs rope extension we
    # don't apply. Default must not exceed 4096 (WIP-doc verify-on-run warning).
    d = _as_dict(build_overrides(**_kw()))
    assert int(d["data.max_response_length"]) <= 4096


def test_data_files_routed():
    d = _as_dict(build_overrides(**_kw(train_files="/d/t.parquet", val_files="/d/v.parquet")))
    assert d["data.train_files"] == "/d/t.parquet"
    assert d["data.val_files"] == "/d/v.parquet"


def test_reward_path_is_parameterized():
    # On SkyPilot the repo syncs to ~/sky_workdir, NOT /root/passk (the Modal layout), so
    # the reward file path must be overridable or verl can't find the scorer at runtime.
    d = _as_dict(build_overrides(**_kw(reward_path="/home/ubuntu/sky_workdir/passk/train/verl_reward.py")))
    assert d["custom_reward_function.path"] == "/home/ubuntu/sky_workdir/passk/train/verl_reward.py"


def test_build_command_prepends_verl_entrypoint():
    # The launcher must invoke verl's main_ppo (NOT main_ppo_sync) followed by the overrides;
    # this is the exact argv the SkyPilot run: stage execs.
    cmd = build_command(**_kw())
    assert cmd[:3] == ["python", "-m", "verl.trainer.main_ppo"]
    assert cmd[3] == "algorithm.adv_estimator=grpo"  # overrides follow the entrypoint


def test_main_print_only_returns_command_without_exec():
    # --print-only is the $0/no-GPU dry run: it must build the full command (carrying the
    # CLI args through to overrides) and return it instead of exec'ing verl.
    cmd = main([
        "--seed", "3", "--beta", "0.0", "--steps", "200",
        "--train-files", "/d/t.parquet", "--val-files", "/d/v.parquet",
        "--checkpoint-dir", "/checkpoints/run3", "--experiment-name", "exp3",
        "--print-only",
    ])
    d = _as_dict(cmd[3:])  # drop the 3-token verl entrypoint
    assert cmd[:3] == ["python", "-m", "verl.trainer.main_ppo"]
    assert d["data.seed"] == "3"
    assert d["actor_rollout_ref.actor.kl_loss_coef"] == "0.0"
    assert d["trainer.total_training_steps"] == "200"
    assert d["trainer.default_local_dir"] == "/checkpoints/run3"
