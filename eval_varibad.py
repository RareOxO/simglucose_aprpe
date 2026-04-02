"""
Evaluation script for a trained VariBAD PPO checkpoint.

Usage:
    conda run -n simglucose_py311 python eval_varibad.py --checkpoint outputs/.../checkpoints/varibad_iter200.pt
    # evaluate on test patients (unseen):
    conda run -n simglucose_py311 python eval_varibad.py --checkpoint <path> --split test
"""
import argparse
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.varibad_config import get_config
from varibad.encoder import RNNEncoder
from varibad.policy import Policy, get_latent_for_policy
from envs.simglucose_varibad_env import VariBADGlucoseEnv

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--num-episodes', type=int, default=5,
                        help='Episodes per patient')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def evaluate_patient(encoder, policy_net, env, args, num_episodes: int = 5):
    """Run `num_episodes` episodes on one patient, return aggregated metrics."""
    all_bgs, all_rewards = [], []

    for ep in range(num_episodes):
        obs = env.reset()
        # start with prior; prior() returns [1, batch_size, latent_dim]
        # squeeze seq_len dim → [batch_size=1, latent_dim]
        z, mu, lv, h = encoder.prior(batch_size=1)
        z, mu, lv = z.squeeze(0), mu.squeeze(0), lv.squeeze(0)  # → [1, 16]

        total_rew = 0.0
        ep_bgs = []
        done = False

        while not done:
            obs_t = torch.from_numpy(obs).float().unsqueeze(0).to(device)
            # z/mu/lv are [1, latent_dim]; lat will be [1, latent_dim*2]
            lat = get_latent_for_policy(args, z, mu, lv)

            with torch.no_grad():
                action = policy_net.act(obs_t, lat, deterministic=True)[1]

            obs, rew, done, info = env.step(action.cpu().numpy()[0])
            total_rew += rew
            ep_bgs.append(info['cgm'])

            # update latent (single GRU step)
            obs_t2 = torch.from_numpy(obs).float().unsqueeze(0).to(device)
            rew_t = torch.tensor([[rew]], dtype=torch.float32).to(device)
            with torch.no_grad():
                z2, mu2, lv2, h2 = encoder(
                    actions=action.unsqueeze(0),
                    states=obs_t2.unsqueeze(0),
                    rewards=rew_t.unsqueeze(0),
                    hidden_state=h,
                    return_prior=False)
            z, mu, lv, h = z2, mu2, lv2, h2

        all_bgs.extend(ep_bgs)
        all_rewards.append(total_rew)

    bgs = np.array(all_bgs)
    metrics = {
        'mean_reward': float(np.mean(all_rewards)),
        'mean_bg': float(bgs.mean()),
        'std_bg': float(bgs.std()),
        'time_in_range': float(np.mean((bgs >= 70) & (bgs <= 180))),
        'time_hypo': float(np.mean(bgs < 70)),
        'time_hyper': float(np.mean(bgs > 180)),
        'min_bg': float(bgs.min()),
        'max_bg': float(bgs.max()),
    }
    return metrics


def main():
    cli = parse_args()
    args = get_config()
    args.seed = cli.seed

    # load checkpoint
    print(f"Loading checkpoint: {cli.checkpoint}")
    ckpt = torch.load(cli.checkpoint, map_location=device)

    # rebuild encoder
    encoder = RNNEncoder(
        args=args,
        layers_before_gru=args.encoder_layers_before_gru,
        hidden_size=args.encoder_gru_hidden_size,
        layers_after_gru=args.encoder_layers_after_gru,
        latent_dim=args.latent_dim,
        action_dim=args.action_dim,
        action_embed_dim=args.action_embedding_size,
        state_dim=args.state_dim,
        state_embed_dim=args.state_embedding_size,
        reward_size=1,
        reward_embed_size=args.reward_embedding_size,
    ).to(device)
    encoder.load_state_dict(ckpt['encoder'])
    encoder.eval()

    # rebuild policy
    import gym
    from gym import spaces
    action_space = spaces.Box(low=-np.ones(args.action_dim, dtype=np.float32),
                              high=np.ones(args.action_dim, dtype=np.float32))
    policy_net = Policy(
        args=args,
        pass_state_to_policy=args.pass_state_to_policy,
        pass_latent_to_policy=args.pass_latent_to_policy,
        pass_belief_to_policy=False,
        pass_task_to_policy=False,
        dim_state=args.state_dim,
        dim_latent=args.latent_dim * 2,
        hidden_layers=args.policy_layers,
        activation_function=args.policy_activation_function,
        policy_initialisation=args.policy_initialisation,
        action_space=action_space,
        init_std=args.policy_init_std,
    ).to(device)
    policy_net.load_state_dict(ckpt['policy'])
    policy_net.eval()

    # select patient split
    if cli.split == 'train':
        patients = args.train_patients
    elif cli.split == 'val':
        patients = args.val_patients
    else:
        patients = args.test_patients

    print(f"\nEvaluating on {cli.split} split ({len(patients)} patients), "
          f"{cli.num_episodes} episodes each")
    print(f"Checkpoint: iter={ckpt.get('iter_idx', '?')}, frames={ckpt.get('frames', '?'):,}")
    print("-" * 60)

    all_metrics = []
    for i, patient in enumerate(patients):
        env = VariBADGlucoseEnv(args, patient_name=patient, seed=cli.seed + i)
        m = evaluate_patient(encoder, policy_net, env, args, num_episodes=cli.num_episodes)
        env.close()

        print(f"{patient:20s}  "
              f"rew={m['mean_reward']:+.1f}  "
              f"BG={m['mean_bg']:.0f}±{m['std_bg']:.0f}  "
              f"TIR={m['time_in_range']:.1%}  "
              f"hypo={m['time_hypo']:.1%}  "
              f"hyper={m['time_hyper']:.1%}")
        all_metrics.append(m)

    # aggregate
    print("-" * 60)
    for key in ['mean_reward', 'mean_bg', 'time_in_range', 'time_hypo', 'time_hyper']:
        vals = [m[key] for m in all_metrics]
        print(f"  {key:20s}: {np.mean(vals):.3f} ± {np.std(vals):.3f}")


if __name__ == '__main__':
    main()
