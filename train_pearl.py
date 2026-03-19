"""
train_pearl.py
==============
Entry point for PEARL meta-RL on the simglucose T1D simulator.

Usage examples
--------------
    # Full training run (auto-detects GPU/CPU)
    python train_pearl.py --itr 1000 --save-dir outputs/run_001

    # Specify device explicitly
    python train_pearl.py --device cuda --itr 1000 --save-dir outputs/run_001

    # Quick test (1 iteration)
    python train_pearl.py --itr 1 --batch-size 4

    # Evaluate a saved checkpoint
    python train_pearl.py --eval-only outputs/run_001/pearl_itr1000.pt
"""

import argparse
import copy
import os
import sys

import torch
import numpy as np

from configs.pearl_config          import default_config
from pearl.agent                   import PEARLAgent
from pearl.networks                import MlpEncoder, FlattenMlp, Mlp
from pearl.policies                import TanhGaussianPolicy
from pearl.sac                     import PEARLSoftActorCritic
from simglucose.envs.multi_task_env import MultiTaskT1DEnv


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="PEARL meta-RL for T1D glucose control",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--itr", type=int, default=None,
        help="Number of meta-training iterations (overrides config)",
    )
    p.add_argument(
        "--device", type=str, default=None,
        help="'cpu' or 'cuda'.  Default: auto-detect (cuda if available, else cpu)",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Global random seed",
    )
    p.add_argument(
        "--save-dir", type=str, default="outputs",
        help="Root directory for model checkpoints",
    )
    p.add_argument(
        "--save-freq", type=int, default=50,
        help="Save a checkpoint every N iterations",
    )
    p.add_argument(
        "--log-dir", type=str, default=None,
        help="Directory for metrics CSV and training-curve plots "
             "(defaults to --save-dir)",
    )
    p.add_argument(
        "--eval-freq", type=int, default=5,
        help="Run evaluation every N iterations",
    )
    p.add_argument(
        "--batch-size", type=int, default=None,
        help="Override batch_size in config",
    )
    p.add_argument(
        "--eval-only", type=str, default=None,
        help="Path to checkpoint; skip training and only run evaluation",
    )
    p.add_argument(
        "--no-ib", action="store_true",
        help="Disable information bottleneck (use deterministic z)",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Network factory
# ---------------------------------------------------------------------------

def build_networks(cfg, device):
    """
    Build all PEARL networks and move them to `device`.

    Network I/O dimensions
    ----------------------
    context_encoder : [context_dim=3]          → [2 * latent_dim=20]
    policy          : [obs_dim+latent_dim=11]  → [action_dim=1]
    qf1, qf2        : [obs_dim+action_dim+latent_dim=12] → [1]
    vf, target_vf   : [obs_dim+latent_dim=11]  → [1]
    """
    obs_dim    = cfg["obs_dim"]
    action_dim = cfg["action_dim"]
    ctx_dim    = cfg["context_dim"]
    ld         = cfg["latent_size"]
    ns         = cfg["net_size"]
    hidden     = [ns, ns, ns]

    context_encoder = MlpEncoder(
        hidden_sizes=hidden,
        output_size=2 * ld,
        input_size=ctx_dim,
    ).to(device)

    policy = TanhGaussianPolicy(
        hidden_sizes=hidden,
        obs_dim=obs_dim,
        latent_dim=ld,
        action_dim=action_dim,
    ).to(device)

    qf1 = FlattenMlp(
        hidden_sizes=hidden,
        output_size=1,
        input_size=obs_dim + action_dim + ld,
    ).to(device)

    qf2 = FlattenMlp(
        hidden_sizes=hidden,
        output_size=1,
        input_size=obs_dim + action_dim + ld,
    ).to(device)

    vf = Mlp(
        hidden_sizes=hidden,
        output_size=1,
        input_size=obs_dim + ld,
    ).to(device)

    target_vf = copy.deepcopy(vf).to(device)

    return context_encoder, policy, qf1, qf2, vf, target_vf


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # ---- Device selection (auto-detect unless overridden) ----
    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device         : {device}")
    if device.type == "cuda":
        print(f"  GPU          : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM         : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()

    # ---- Reproducibility ----
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # ---- Config ----
    cfg = default_config.copy()
    ap  = cfg["algo_params"]

    if args.itr is not None:
        ap["num_iterations"] = args.itr
    if args.batch_size is not None:
        ap["batch_size"] = args.batch_size
    if args.no_ib:
        ap["use_information_bottleneck"] = False

    log_dir = args.log_dir or args.save_dir

    # ---- Environments ----
    print(f"Train patients : {cfg['train_patient_names']}")
    print(f"Eval  patients : {cfg['eval_patient_names']}")
    print()

    train_env = MultiTaskT1DEnv(
        patient_names=cfg["train_patient_names"], seed=args.seed)
    eval_env  = MultiTaskT1DEnv(
        patient_names=cfg["eval_patient_names"],  seed=args.seed + 1)

    # ---- Networks (all on device) ----
    context_encoder, policy, qf1, qf2, vf, target_vf = build_networks(cfg, device)

    total_params = sum(
        p.numel()
        for net in [context_encoder, policy, qf1, qf2, vf]
        for p in net.parameters()
    )
    print(f"Total trainable parameters : {total_params:,}")
    print()

    # ---- Agent ----
    agent = PEARLAgent(
        latent_dim=cfg["latent_size"],
        context_encoder=context_encoder,
        policy=policy,
        use_information_bottleneck=ap["use_information_bottleneck"],
        use_next_obs_in_context=ap["use_next_obs_in_context"],
        device=device,           # pass torch.device object directly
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
        num_iterations              = ap["num_iterations"],
        num_train_steps_per_itr     = ap["num_train_steps_per_itr"],
        num_initial_steps           = ap["num_initial_steps"],
        num_tasks_sample            = ap["num_tasks_sample"],
        num_steps_prior             = ap["num_steps_prior"],
        num_steps_posterior         = ap["num_steps_posterior"],
        num_extra_rl_steps_posterior= ap["num_extra_rl_steps_posterior"],
        # batches
        batch_size               = ap["batch_size"],
        embedding_batch_size     = ap["embedding_batch_size"],
        embedding_mini_batch_size= ap["embedding_mini_batch_size"],
        meta_batch               = ap["meta_batch"],
        max_path_length          = ap["max_path_length"],
        # SAC
        discount              = ap["discount"],
        soft_target_tau       = ap["soft_target_tau"],
        policy_lr             = ap["policy_lr"],
        qf_lr                 = ap["qf_lr"],
        vf_lr                 = ap["vf_lr"],
        context_lr            = ap["context_lr"],
        reward_scale          = ap["reward_scale"],
        kl_lambda             = ap["kl_lambda"],
        use_information_bottleneck= ap["use_information_bottleneck"],
        policy_mean_reg_weight= ap["policy_mean_reg_weight"],
        policy_std_reg_weight = ap["policy_std_reg_weight"],
        # logging
        device    = device,
        save_dir  = args.save_dir,
        save_freq = args.save_freq,
        eval_freq = args.eval_freq,
        log_dir   = log_dir,
    )

    # ---- Eval-only mode ----
    if args.eval_only:
        algorithm.load(args.eval_only)
        stats    = algorithm._evaluate()
        mean_ret = np.mean(stats["returns"])
        mean_tir = np.mean(stats["time_in_range"])
        print(f"\nEvaluation results")
        print(f"  Mean episode return : {mean_ret:.2f}")
        print(f"  Time-in-range (TIR) : {mean_tir:.1%}")
        return

    # ---- Train ----
    algorithm.train()


if __name__ == "__main__":
    main()
