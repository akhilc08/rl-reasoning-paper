# passk/train/run_grpo.py
"""Real-run GRPO override builder for the AWS launcher (Phase-2 WIP file 1).

Mirrors env/modal_app.py::build_overrides (Phase-0 tracer, confirmed verl 0.8.0 keys)
but at REAL-RUN scale and parameterized for the committed sweep: seed (the swept axis),
beta (the KL identifier knob), step budget, data files, batch sizes, checkpoint dir
(an S3 MOUNT on AWS), and W&B project/experiment. Defaults encode the C0 baseline
(ADR-0012): beta=0.01, no entropy bonus, no resets.

Pure function -> list of Hydra "key=value" overrides; unit-tested with no GPU ($0).
The actual launch (`python -m verl.trainer.main_ppo` + these overrides) runs on the
AWS box via infra/sky/train.yaml. Hydra list values are passed UNQUOTED so they survive
subprocess argv without shell mangling.

verify-on-first-run (WIP doc): data.seed seeds only the dataloader shuffle (full
generation determinism unverified); beta=0.01 producing collapse; real seconds/step.
"""
from __future__ import annotations

import argparse
import os

# Qwen2.5-Math base native context is 4096; SimpleRL's 8192 needs rope extension we do
# not apply, so the response length must not exceed this.
QWEN_NATIVE_CTX = 4096

# verl 0.8.0 entrypoint (NOT main_ppo_sync; the deprecation banner is cosmetic -- every
# v0.8.0 example uses main_ppo). Confirmed in the WIP-doc research.
VERL_ENTRYPOINT = ["python", "-m", "verl.trainer.main_ppo"]


def build_overrides(
    *,
    seed: int,
    beta: float,
    steps: int,
    train_files: str,
    val_files: str,
    checkpoint_dir: str,
    experiment_name: str,
    model_path: str = "Qwen/Qwen2.5-Math-1.5B",
    entropy_coeff: float = 0.0,
    n_gpus: int = 4,  # GPUs per node. 4 = g6e.12xlarge (FSDP shards optimizer across GPUs). 1 = g6e.4xlarge fallback.
    train_batch_size: int = 512,
    ppo_mini_batch_size: int = 128,
    ppo_micro_batch_size_per_gpu: int | None = None,  # derived from n_gpus below if None
    offload: bool | None = None,  # derived from n_gpus below if None
    max_prompt_length: int = 1024,
    max_response_length: int = QWEN_NATIVE_CTX,
    rollout_n: int = 8,
    gpu_memory_utilization: float = 0.5,  # vLLM memory is released before the backward, so gmu does NOT affect the backward OOM (proven 0.5==0.3); higher = faster generation. The backward is fixed by micro_batch, not gmu.
    lr: float = 5e-7,  # SimpleRL recipe (verified 2026-06-18); was 1e-6
    save_freq: int = 10,  # checkpoint every ~6h (steps ~37min) so a crash loses <=10 steps and resume_mode=auto can recover. Was 50 (~31h) -> a death before step 50 lost everything (seed1 died ~step 15, 8h lost, 2026-06-24).
    wandb_project: str = "passk_collapse",
    reward_path: str = "/root/passk/train/verl_reward.py",
) -> list[str]:
    """Build the verl 0.8.0 override list for one real GRPO run.

    seed -> data.seed (swept axis, ADR-0006). beta -> actor.kl_loss_coef with
    use_kl_loss=True and use_kl_in_reward=False (KL as loss only; no double-count).
    entropy_coeff defaults 0.0 (C0); set >0 for the C3 entropy matched-control.
    checkpoint_dir -> trainer.default_local_dir (the S3 MOUNT on AWS).
    """
    if train_batch_size % ppo_mini_batch_size != 0:
        raise ValueError(
            f"train_batch_size ({train_batch_size}) must be divisible by "
            f"ppo_mini_batch_size ({ppo_mini_batch_size}) -- verl requires an integer "
            "number of minibatches per PPO step."
        )
    if max_response_length > QWEN_NATIVE_CTX:
        raise ValueError(
            f"max_response_length ({max_response_length}) exceeds Qwen native context "
            f"({QWEN_NATIVE_CTX}); rope extension is not applied."
        )
    # Memory config derives from GPU count so the two can't be set inconsistently (each combo cost
    # cycles to learn). One L40S (44GB) can't hold the optimizer + activations, so it offloads the
    # optimizer to host and uses micro=2. Multi-GPU FSDP shards params/grads/optimizer across GPUs,
    # so no offload is needed and a larger micro fits. (2026-06-24)
    if offload is None:
        offload = n_gpus == 1
    if ppo_micro_batch_size_per_gpu is None:
        ppo_micro_batch_size_per_gpu = 2 if n_gpus == 1 else 4
    return [
        # --- GRPO selection: KL-as-loss, not KL-as-reward (no double-count) ---
        "algorithm.adv_estimator=grpo",
        "algorithm.use_kl_in_reward=False",
        # --- data ---
        f"data.train_files={train_files}",
        f"data.val_files={val_files}",
        f"data.train_batch_size={train_batch_size}",
        f"data.max_prompt_length={max_prompt_length}",
        f"data.max_response_length={max_response_length}",
        "data.filter_overlong_prompts=True",
        "data.truncation=error",
        f"data.seed={seed}",  # swept axis: distinct study seeds {1..5}
        # --- custom boxed-answer reward (mirrors tracer; no math_verify on this image) ---
        # verl loads this by FILE PATH (importlib from location), so passk need not be on
        # PYTHONPATH for the reward; the path just has to point at the synced file.
        f"custom_reward_function.path={reward_path}",
        "custom_reward_function.name=compute_score",
        # --- model: Qwen2.5-Math-1.5B base ---
        f"actor_rollout_ref.model.path={model_path}",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        # --- actor: GRPO KL-as-loss (beta knob) + entropy logging (G0-critical) ---
        f"actor_rollout_ref.actor.optim.lr={lr}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={ppo_mini_batch_size}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={ppo_micro_batch_size_per_gpu}",
        "actor_rollout_ref.actor.use_kl_loss=True",
        f"actor_rollout_ref.actor.kl_loss_coef={beta}",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        f"actor_rollout_ref.actor.entropy_coeff={entropy_coeff}",
        "actor_rollout_ref.actor.calculate_entropy=True",  # default False; primary signal
        # Offload (params+optimizer to host) only on 1 GPU, where they don't fit the 44GB L40S.
        # On multi-GPU, FSDP shards them across GPUs so no offload is needed (and it's faster).
        f"actor_rollout_ref.actor.fsdp_config.param_offload={offload}",
        f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={offload}",
        # hf_model so eval / G2 trace-dump can load the checkpoint as plain HF
        "actor_rollout_ref.actor.checkpoint.save_contents=[model,extra,hf_model]",
        # --- rollout: vLLM, single GPU, GRPO group size n ---
        "actor_rollout_ref.rollout.name=vllm",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        # No CUDA graphs: the wake_up OOM hit during graph capture, whose memory spike enforce_eager
        # removes. Single-L40S colocate only; slightly slower decode, no effect on the trained model.
        "actor_rollout_ref.rollout.enforce_eager=True",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={gpu_memory_utilization}",
        f"actor_rollout_ref.rollout.n={rollout_n}",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8",
        "actor_rollout_ref.rollout.calculate_log_probs=True",  # KL/likelihood signal
        # --- reference (base) model: auto-on via use_kl_loss; offload same as actor ---
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8",
        f"actor_rollout_ref.ref.fsdp_config.param_offload={offload}",
        # --- trainer: single GPU, W&B + console, S3-mounted checkpoint dir ---
        f"trainer.total_training_steps={steps}",  # hard cap
        "trainer.total_epochs=50",  # headroom only; total_training_steps is the real cap. MUST exceed steps/steps_per_epoch or verl stops early: at 2 it capped seed1 at 32 steps (8521 rows/512 = 16 steps/epoch x 2), never reaching --steps 150 (2026-06-27).
        f"trainer.n_gpus_per_node={n_gpus}",
        "trainer.nnodes=1",
        f"trainer.save_freq={save_freq}",
        "trainer.test_freq=-1",
        "trainer.val_before_train=False",
        # auto: on a fresh run dir there's no checkpoint so it trains from scratch (== disable);
        # on a relaunch after a crash it resumes from the last S3 checkpoint (step 50/100) instead
        # of restarting at 0 -- the safety net for a multi-day run (2026-06-23).
        "trainer.resume_mode=auto",
        "trainer.logger=[console,wandb]",
        f"trainer.project_name={wandb_project}",
        f"trainer.experiment_name={experiment_name}",
        f"trainer.default_local_dir={checkpoint_dir}",
    ]


def build_command(**kwargs) -> list[str]:
    """Full argv for one real GRPO run: the verl entrypoint + the built override list.

    Thin wrapper so the launch command is itself constructible/inspectable at $0 (no GPU,
    no verl import) -- the SkyPilot run: stage execs this; tests assert on it.
    """
    return [*VERL_ENTRYPOINT, *build_overrides(**kwargs)]


def _parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Launch one C0-baseline GRPO run on verl 0.8.0 (Phase-2 AWS launcher)."
    )
    ap.add_argument("--seed", type=int, required=True, help="swept axis -> data.seed {1..5}")
    # C0 baseline = SimpleRL's faithful value 1e-4 (verified 2026-06-18, D1); the β ladder
    # sweeps UP from here (drift suppressed) to separate KL drift from entropy collapse.
    ap.add_argument("--beta", type=float, default=1e-4, help="KL-loss coef; C0 baseline=1e-4")
    ap.add_argument("--steps", type=int, default=150, help="hard cap -> trainer.total_training_steps")
    ap.add_argument("--train-files", required=True)
    ap.add_argument("--val-files", required=True)
    ap.add_argument("--checkpoint-dir", required=True, help="S3 MOUNT dir on AWS")
    ap.add_argument("--experiment-name", required=True)
    ap.add_argument("--model-path", default="Qwen/Qwen2.5-Math-1.5B")
    ap.add_argument("--entropy-coeff", type=float, default=0.0, help=">0 only for the C3 control")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--n-gpus", type=int, default=4,
                    help="GPUs per node: 4=g6e.12xlarge (FSDP-sharded, no offload), 1=g6e.4xlarge fallback")
    ap.add_argument("--wandb-project", default="passk_collapse")
    ap.add_argument("--reward-path", default="/root/passk/train/verl_reward.py",
                    help="path to the synced verl_reward.py on the box")
    ap.add_argument("--print-only", action="store_true",
                    help="print the launch command and return it without exec (no GPU; for tests/dry-runs)")
    ap.add_argument("--smoke", action="store_true",
                    help="FAST PLUMBING TEST: tiny batch/group/response so a full step runs in minutes "
                         "(exercises data->generate->reward->backward->checkpoint->wake). NOT for real runs "
                         "and NOT representative of memory/timing -- use the full recipe for those.")
    return ap.parse_args(argv)


# Fast-smoke overrides: shrink the BATCH (few samples -> fast) but KEEP max_response_length at the
# real value -- a short response truncates the model before it can finish reasoning and box its
# answer, which zeros the reward and makes a smoke useless for validating correctness/reward.
# train_batch_size must stay divisible by ppo_mini_batch_size, so shrink both together.
_SMOKE_OVERRIDES = dict(train_batch_size=32, ppo_mini_batch_size=32, rollout_n=4)


def main(argv=None):
    a = _parse_args(argv)
    cmd = build_command(
        seed=a.seed, beta=a.beta, steps=a.steps,
        train_files=a.train_files, val_files=a.val_files,
        checkpoint_dir=a.checkpoint_dir, experiment_name=a.experiment_name,
        model_path=a.model_path, entropy_coeff=a.entropy_coeff,
        gpu_memory_utilization=a.gpu_memory_utilization, n_gpus=a.n_gpus,
        wandb_project=a.wandb_project, reward_path=a.reward_path,
        **(_SMOKE_OVERRIDES if a.smoke else {}),
    )
    print("LAUNCH:", " ".join(cmd), flush=True)
    if a.print_only:
        return cmd
    # replace this process with verl so its exit code IS the run's (clean SkyPilot status).
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
