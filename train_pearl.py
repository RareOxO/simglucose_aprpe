"""
train_pearl.py
==============
Entry point for PEARL meta-RL on the simglucose T1D simulator.

Usage
-----
    python train_pearl.py                     # default config
    python train_pearl.py --itr 100           # more iterations
    python train_pearl.py --device cuda       # GPU training
    python train_pearl.py --save-dir outputs  # checkpoint directory
    python train_pearl.py --eval-only path/to/checkpoint.pt

Overview
--------
This script:
  1. Loads the hyperparameter config from configs/pearl_config.py.
  2. Constructs MultiTaskT1DEnv instances for training & evaluation.
  3. Builds all neural networks (context encoder, policy, Q×2, V, V_target).
  4. Creates the PEARLAgent (encoder + policy) and PEARLSoftActorCritic trainer.
  5. Runs meta-training and periodically evaluates on the held-out cohort.

Algorithm
---------
PEARL (Rakelly et al., 2019) + ARLPE adaptations (Yuxue Hui et al.):
  • Probabilistic task embeddings via product-of-Gaussians context encoder.
  • Soft Actor-Critic with double-Q and value-function network.
  • KL regularisation forcing the encoder towards N(0, I).
  • Meta-batch training across multiple patient tasks per gradient step.
"""

import argparse
import copy
import os
import sys

import torch

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
from configs.pearl_config import default_config
from pearl.agent       import PEARLAgent
from pearl.networks    import MlpEncoder, FlattenMlp, Mlp
from pearl.policies    import TanhGaussianPolicy
from pearl.sac         import PEARLSoftActorCritic
from simglucose.envs.multi_task_env import MultiTaskT1DEnv


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="PEARL meta-RL for T1D glucose control")
    p.add_argument("--itr",       type=int,   default=None,
                   help="Override number of meta-training iterations")
    p.add_argument("--device",    type=str,   default="cpu",
                   help="'cpu' or 'cuda' (default: cpu)")
    p.add_argument("--seed",      type=int,   default=42,
                   help="Global random seed")
    p.add_argument("--save-dir",  type=str,   default="outputs",
                   help="Directory for model checkpoints")
    p.add_argument("--eval-only", type=str,   default=None,
                   help="Path to checkpoint; run evaluation only")
    p.add_argument("--no-ib",     action="store_true",
                   help="Disable information bottleneck (deterministic z)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Network factory
# ---------------------------------------------------------------------------

def build_networks(cfg, device):
    """
    Instantiate all PEARL networks according to the configuration dict.

    Returns
    -------
    context_encoder : MlpEncoder   [context_dim → 2*latent_dim]
    policy          : TanhGaussianPolicy  [obs_dim+latent_dim → action_dim]
    qf1, qf2        : FlattenMlp   [obs_dim+action_dim+latent_dim → 1]
    vf              : Mlp           [obs_dim+latent_dim → 1]
    target_vf       : Mlp           (identical architecture, separate params)
    """
    obs_dim    = cfg["obs_dim"]
    action_dim = cfg["action_dim"]
    ctx_dim    = cfg["context_dim"]
    ld         = cfg["latent_size"]
    ns         = cfg["net_size"]

    hidden = [ns, ns, ns]

    context_encoder = MlpEncoder(
        hidden_sizes=[ns, ns, ns],
        output_size=2 * ld,          # mu + log-sigma params
        input_size=ctx_dim,
    ).to(device)

    policy = TanhGaussianPolicy(
        hidden_sizes=hidden,
        obs_dim=obs_dim,
        latent_dim=ld,
        action_dim=action_dim,
    ).to(device)

    # Q-functions: input = [obs, action, z]
    q_input_dim = obs_dim + action_dim + ld
    qf1 = FlattenMlp(
        hidden_sizes=hidden,
        output_size=1,
        input_size=q_input_dim,
    ).to(device)
    qf2 = FlattenMlp(
        hidden_sizes=hidden,
        output_size=1,
        input_size=q_input_dim,
    ).to(device)

    # Value function: input = [obs, z]
    v_input_dim = obs_dim + ld
    vf = Mlp(
        hidden_sizes=hidden,
        output_size=1,
        input_size=v_input_dim,
    ).to(device)
    target_vf = copy.deepcopy(vf).to(device)

    return context_encoder, policy, qf1, qf2, vf, target_vf


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # ---- Seed ----
    torch.manual_seed(args.seed)
    import numpy as np
    np.random.seed(args.seed)

    # ---- Config ----
    cfg = default_config.copy()
    ap  = cfg["algo_params"]

    if args.itr is not None:
        ap["num_iterations"] = args.itr
    if args.no_ib:
        ap["use_information_bottleneck"] = False

    device = torch.device(args.device)
    print(f"Device : {device}")

    # ---- Environments ----
    print(f"Train patients : {cfg['train_patient_names']}")
    print(f"Eval  patients : {cfg['eval_patient_names']}")

    train_env = MultiTaskT1DEnv(
        patient_names=cfg["train_patient_names"],
        seed=args.seed,
    )
    eval_env = MultiTaskT1DEnv(
        patient_names=cfg["eval_patient_names"],
        seed=args.seed + 1,
    )

    # ---- Networks ----
    context_encoder, policy, qf1, qf2, vf, target_vf = build_networks(cfg, device)

    total_params = sum(
        p.numel() for net in [context_encoder, policy, qf1, qf2, vf]
        for p in net.parameters()
    )
    print(f"Total parameters : {total_params:,}")

    # ---- Agent ----
    agent = PEARLAgent(
        latent_dim=cfg["latent_size"],
        context_encoder=context_encoder,
        policy=policy,
        use_information_bottleneck=ap["use_information_bottleneck"],
        use_next_obs_in_context=ap["use_next_obs_in_context"],
        device=str(device),
    )

    # ---- Algorithm ----
    algorithm = PEARLSoftActorCritic(
        train_env=train_env,
        eval_env=eval_env,
        agent=agent,
        qf1=qf1,
        qf2=qf2,
        vf=vf,
        target_vf=target_vf,
        # schedule
        num_iterations=ap["num_iterations"],
        num_train_steps_per_itr=ap["num_train_steps_per_itr"],
        num_initial_steps=ap["num_initial_steps"],
        num_tasks_sample=ap["num_tasks_sample"],
        num_steps_prior=ap["num_steps_prior"],
        num_steps_posterior=ap["num_steps_posterior"],
        num_extra_rl_steps_posterior=ap["num_extra_rl_steps_posterior"],
        # batches
        batch_size=ap["batch_size"],
        embedding_batch_size=ap["embedding_batch_size"],
        embedding_mini_batch_size=ap["embedding_mini_batch_size"],
        meta_batch=ap["meta_batch"],
        max_path_length=ap["max_path_length"],
        # SAC
        discount=ap["discount"],
        soft_target_tau=ap["soft_target_tau"],
        policy_lr=ap["policy_lr"],
        qf_lr=ap["qf_lr"],
        vf_lr=ap["vf_lr"],
        context_lr=ap["context_lr"],
        reward_scale=ap["reward_scale"],
        kl_lambda=ap["kl_lambda"],
        use_information_bottleneck=ap["use_information_bottleneck"],
        policy_mean_reg_weight=ap["policy_mean_reg_weight"],
        policy_std_reg_weight=ap["policy_std_reg_weight"],
        device=str(device),
        save_dir=args.save_dir,
    )

    # ---- Eval-only mode ----
    if args.eval_only:
        algorithm.load(args.eval_only)
        stats = algorithm._evaluate()
        print(f"\nEval results:")
        print(f"  Mean return     : {sum(stats['returns'])/len(stats['returns']):.2f}")
        print(f"  Time-in-range   : {sum(stats['time_in_range'])/len(stats['time_in_range']):.1%}")
        return

    # ---- Train ----
    algorithm.train()


if __name__ == "__main__":
    main()
