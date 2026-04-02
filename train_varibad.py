"""
Entry point for PPO-based VariBAD training on simglucose.

Usage:
    conda run -n simglucose_py311 python train_varibad.py
    conda run -n simglucose_py311 python train_varibad.py --num-frames 1000000 --num-processes 2
"""
import argparse
import sys
import os

# ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.varibad_config import get_config
from varibad.metalearner import MetaLearner


def parse_args():
    parser = argparse.ArgumentParser(description='VariBAD PPO for simglucose')
    parser.add_argument('--num-frames', type=int, default=None)
    parser.add_argument('--num-processes', type=int, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--eval-interval', type=int, default=None)
    parser.add_argument('--save-interval', type=int, default=None)
    parser.add_argument('--log-interval', type=int, default=None)
    parser.add_argument('--latent-dim', type=int, default=None)
    parser.add_argument('--kl-weight', type=float, default=None)
    parser.add_argument('--lr-policy', type=float, default=None)
    parser.add_argument('--output-dir', type=str, default=None)
    return parser.parse_args()


def main():
    args = get_config()
    cli = parse_args()

    # override from command line
    if cli.num_frames is not None:
        args.num_frames = cli.num_frames
    if cli.num_processes is not None:
        args.num_processes = cli.num_processes
    if cli.seed is not None:
        args.seed = cli.seed
    if cli.eval_interval is not None:
        args.eval_interval = cli.eval_interval
    if cli.save_interval is not None:
        args.save_interval = cli.save_interval
    if cli.log_interval is not None:
        args.log_interval = cli.log_interval
    if cli.latent_dim is not None:
        args.latent_dim = cli.latent_dim
    if cli.kl_weight is not None:
        args.kl_weight = cli.kl_weight
    if cli.lr_policy is not None:
        args.lr_policy = cli.lr_policy
    if cli.output_dir is not None:
        args.output_dir = cli.output_dir

    print("=== VariBAD PPO for simglucose ===")
    print(f"  state_dim={args.state_dim}  action_dim={args.action_dim}")
    print(f"  latent_dim={args.latent_dim}  encoder_hidden={args.encoder_gru_hidden_size}")
    print(f"  num_frames={args.num_frames}  num_processes={args.num_processes}")
    print(f"  train_patients={len(args.train_patients)}  test_patients={len(args.test_patients)}")

    learner = MetaLearner(args)
    learner.train()


if __name__ == '__main__':
    main()
