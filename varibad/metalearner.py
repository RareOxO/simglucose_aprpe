"""
Meta-Learner for PPO-based VariBAD on simglucose.
Adapted from: https://github.com/lmzintgraf/varibad

Training loop:
1. Encode running trajectory → latent belief
2. Rollout policy_num_steps steps using (obs + latent) → collect to PPO & VAE buffers
3. PPO update + VAE update (separate)
4. Log and save periodically
"""
import gc
import os
import time
import csv
import numpy as np
import torch
import torch.nn as nn

from configs.varibad_config import get_config
from envs.vec_env import make_vec_envs
from varibad.encoder import RNNEncoder
from varibad.policy import Policy, get_latent_for_policy
from varibad.storage import OnlineStorage
from varibad.ppo import PPO
from varibad.vae import VaribadVAE

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class SimpleLogger:
    """CSV-based logger replacing TensorBoard for portability."""

    def __init__(self, log_dir: str):
        os.makedirs(log_dir, exist_ok=True)
        self._path = os.path.join(log_dir, 'training_log.csv')
        self._rows = []
        self._keys = None

    def log(self, key: str, value, step: int):
        """Log a scalar value. Buffered until flush()."""
        pass  # handled via log_row

    def log_row(self, row: dict):
        if self._keys is None:
            self._keys = list(row.keys())
            with open(self._path, 'w', newline='') as f:
                csv.DictWriter(f, fieldnames=self._keys).writeheader()
        with open(self._path, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=self._keys).writerow(row)


class MetaLearner:
    """
    PPO-based VariBAD meta-learner for simglucose.

    Key variables:
        state_dim = 52
        action_dim = 1
        latent_dim = 16
        encoder_hidden = 128
        policy_input_dim = 52 + 32 = 84  (state + latent_mean + latent_logvar)
    """

    def __init__(self, args):
        self.args = args

        # reproducibility
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        # compute total updates
        self.num_updates = int(args.num_frames) // args.policy_num_steps // args.num_processes
        self.frames = 0
        self.iter_idx = -1

        # output dirs
        run_tag = time.strftime('%Y%m%d_%H%M%S')
        self.output_dir = os.path.join(args.output_dir, f"{args.exp_label}_{run_tag}")
        self.ckpt_dir = os.path.join(self.output_dir, 'checkpoints')
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.logger = SimpleLogger(os.path.join(self.output_dir, 'logs'))
        print(f"[MetaLearner] output: {self.output_dir}")

        # environments
        self.envs = make_vec_envs(
            args=args,
            patient_list=args.train_patients,
            num_processes=args.num_processes,
            seed=args.seed,
        )

        # trajectory length for VAE buffer
        args.max_trajectory_len = args.episode_steps * args.max_rollouts_per_task

        # policy input/output dims
        args.state_dim = self.envs.observation_space.shape[0]  # 52
        args.action_dim = self.envs.action_space.shape[0]       # 1
        args.belief_dim = self.envs.belief_dim
        args.task_dim = self.envs.task_dim

        # assert dimensions
        assert args.state_dim == 52, f"Expected state_dim=52, got {args.state_dim}"
        assert args.action_dim == 1, f"Expected action_dim=1, got {args.action_dim}"

        # VAE (encoder + decoder + buffer)
        self.vae = VaribadVAE(args, self.logger, lambda: self.iter_idx)

        # PPO policy storage
        self.policy_storage = OnlineStorage(
            args=args,
            num_steps=args.policy_num_steps,
            num_processes=args.num_processes,
            state_dim=args.state_dim,
            belief_dim=args.belief_dim,
            task_dim=args.task_dim,
            action_space=self.envs.action_space,
            hidden_size=args.encoder_gru_hidden_size,
            latent_dim=args.latent_dim,
            normalise_rewards=args.norm_rew_for_policy,
        )

        # policy network
        # latent input dim = latent_dim * 2 (mean + logvar concatenated)
        policy_net = Policy(
            args=args,
            pass_state_to_policy=args.pass_state_to_policy,
            pass_latent_to_policy=args.pass_latent_to_policy,
            pass_belief_to_policy=args.pass_belief_to_policy,
            pass_task_to_policy=args.pass_task_to_policy,
            dim_state=args.state_dim,
            dim_latent=args.latent_dim * 2,
            dim_belief=args.belief_dim,
            dim_task=args.task_dim,
            hidden_layers=args.policy_layers,
            activation_function=args.policy_activation_function,
            policy_initialisation=args.policy_initialisation,
            action_space=self.envs.action_space,
            init_std=args.policy_init_std,
        ).to(device)

        # PPO trainer
        self.policy = PPO(
            args=args,
            policy=policy_net,
            value_loss_coef=args.policy_value_loss_coef,
            entropy_coef=args.policy_entropy_coef,
            policy_optimiser=args.policy_optimiser,
            policy_anneal_lr=args.policy_anneal_lr,
            train_steps=self.num_updates,
            lr=args.lr_policy,
            eps=args.policy_eps,
            ppo_epoch=args.ppo_num_epochs,
            num_mini_batch=args.ppo_num_minibatch,
            use_huber_loss=args.ppo_use_huberloss,
            use_clipped_value_loss=args.ppo_use_clipped_value_loss,
            clip_param=args.ppo_clip_param,
            optimiser_vae=self.vae.optimiser_vae,
        )

    # ── encoding helpers ─────────────────────────────────────────────────────

    def encode_running_trajectory(self):
        """Re-encode current running trajectory for each process."""
        prev_obs, next_obs, act, rew, lens = self.vae.rollout_storage.get_running_batch()
        all_z, all_mu, all_lv, all_h = self.vae.encoder(
            actions=act, states=next_obs, rewards=rew,
            hidden_state=None, return_prior=True)
        # pick embedding at each process's current timestep
        latent_sample = torch.stack([all_z[lens[i]][i] for i in range(len(lens))]).to(device)
        latent_mean   = torch.stack([all_mu[lens[i]][i] for i in range(len(lens))]).to(device)
        latent_logvar = torch.stack([all_lv[lens[i]][i] for i in range(len(lens))]).to(device)
        hidden_state  = torch.stack([all_h[lens[i]][i] for i in range(len(lens))]).to(device)
        return latent_sample, latent_mean, latent_logvar, hidden_state

    def update_encoding(self, next_obs, action, reward, done, hidden_state):
        """Single-step GRU update of latent belief."""
        # shapes: [1 × N × dim]
        next_obs_ = next_obs.unsqueeze(0)
        action_   = action.unsqueeze(0)
        reward_   = reward.unsqueeze(0)
        # reset hidden state at task boundaries
        h = self.vae.encoder.reset_hidden(hidden_state.unsqueeze(0), done)
        z, mu, lv, h_new = self.vae.encoder(
            actions=action_, states=next_obs_, rewards=reward_,
            hidden_state=h, return_prior=False)
        return z, mu, lv, h_new

    def select_action(self, state, latent_sample, latent_mean, latent_logvar, deterministic=False):
        """Sample action and value from policy."""
        latent = get_latent_for_policy(
            self.args, latent_sample=latent_sample,
            latent_mean=latent_mean, latent_logvar=latent_logvar)
        with torch.no_grad():
            value, action = self.policy.actor_critic.act(
                state=state, latent=latent, deterministic=deterministic)
        return value, action

    def get_value(self, state, latent_sample, latent_mean, latent_logvar):
        latent = get_latent_for_policy(
            self.args, latent_sample=latent_sample,
            latent_mean=latent_mean, latent_logvar=latent_logvar)
        with torch.no_grad():
            return self.policy.actor_critic.get_value(state=state, latent=latent).detach()

    # ── main training loop ───────────────────────────────────────────────────

    def train(self):
        start_time = time.time()
        args = self.args

        # initial reset
        prev_state = self.envs.reset()  # [N × 52]
        self.policy_storage.prev_state[0].copy_(prev_state)

        print(f"[MetaLearner] Starting training for {self.num_updates} updates")
        print(f"  state_dim={args.state_dim}, action_dim={args.action_dim}")
        print(f"  latent_dim={args.latent_dim}, encoder_hidden={args.encoder_gru_hidden_size}")
        print(f"  policy_input_dim={args.state_dim + args.latent_dim * 2}")

        for self.iter_idx in range(self.num_updates):

            # encode running trajectory (with no_grad since we update VAE separately)
            with torch.no_grad():
                latent_sample, latent_mean, latent_logvar, hidden_state = \
                    self.encode_running_trajectory()

            # store initial latent
            assert len(self.policy_storage.latent_mean) == 0
            self.policy_storage.hidden_states[0].copy_(hidden_state)
            self.policy_storage.latent_samples.append(latent_sample.clone())
            self.policy_storage.latent_mean.append(latent_mean.clone())
            self.policy_storage.latent_logvar.append(latent_logvar.clone())

            # ── rollout ──────────────────────────────────────────────────
            ep_rewards = []
            for step in range(args.policy_num_steps):
                with torch.no_grad():
                    value, action = self.select_action(
                        prev_state, latent_sample, latent_mean, latent_logvar)

                # step environments
                next_state, rew_raw, done, infos = self.envs.step(action)
                # rew_raw: [N × 1], done: [N × 1]

                # episode masks
                masks = (1.0 - done).float()
                bad_masks = torch.ones_like(done)  # no time-limit truncation tracking needed

                # update encoding (single step GRU)
                with torch.no_grad():
                    latent_sample, latent_mean, latent_logvar, hidden_state = \
                        self.update_encoding(next_state, action, rew_raw, done, hidden_state)

                # insert to VAE buffer
                self.vae.rollout_storage.insert(
                    prev_state=prev_state.clone(),
                    actions=action.detach().clone(),
                    next_state=next_state.clone(),
                    rewards=rew_raw.clone(),
                    done=done.clone(),
                    task=None,
                )

                # insert to PPO storage
                self.policy_storage.insert(
                    state=next_state,
                    belief=None, task=None,
                    actions=action,
                    rewards_raw=rew_raw,
                    rewards_normalised=rew_raw,  # no normalization
                    value_preds=value,
                    masks=masks,
                    bad_masks=bad_masks,
                    done=done,
                    hidden_states=hidden_state.squeeze(0),
                    latent_sample=latent_sample,
                    latent_mean=latent_mean,
                    latent_logvar=latent_logvar,
                )

                prev_state = next_state
                self.frames += args.num_processes
                ep_rewards.extend([info.get('risk_term', 0.0) for info in infos])

                # reset done environments
                done_indices = done.squeeze(1).bool().cpu().numpy()
                for i in np.where(done_indices)[0]:
                    patient = self.envs._task_sampler.sample()
                    self.envs._envs[i].set_task(patient)
                    self.envs._patients[i] = patient
                    obs_i = self.envs._envs[i].reset()
                    next_state[i] = torch.from_numpy(obs_i).float().to(device)

            # ── update ────────────────────────────────────────────────────
            if self.frames >= args.precollect_len:

                if self.iter_idx < args.pretrain_len:
                    # VAE only
                    for p in range(args.num_vae_updates_per_pretrain):
                        self.vae.compute_vae_loss(update=True, pretrain_index=p)
                else:
                    # normalize rewards by std only (NOT zero-mean) to stabilize value function.
                    # Zero-mean would flip reward signs (less-bad steps become "positive"),
                    # destroying the direction of learning. Std-only preserves sign and ordering.
                    if args.norm_rew_for_policy:
                        raw = self.policy_storage.rewards_raw
                        rew_std = raw.std() + 1e-8
                        self.policy_storage.rewards_normalised.copy_(raw / rew_std)

                    # bootstrap value
                    next_value = self.get_value(prev_state, latent_sample, latent_mean, latent_logvar)
                    self.policy_storage.compute_returns(
                        next_value,
                        use_gae=args.policy_use_gae,
                        gamma=args.policy_gamma,
                        tau=args.policy_tau,
                        use_proper_time_limits=args.use_proper_time_limits,
                    )
                    value_loss, action_loss, entropy, total_loss = self.policy.update(
                        self.policy_storage, self.vae)

                    # logging
                    if self.iter_idx % args.log_interval == 0:
                        elapsed = time.time() - start_time
                        fps = self.frames / elapsed
                        mean_rew = float(np.mean(ep_rewards)) if ep_rewards else 0.0
                        vae_rew = self.vae.last_rew_loss
                        vae_state = self.vae.last_state_loss
                        vae_kl = self.vae.last_kl
                        vae_elbo = self.vae.last_elbo
                        print(f"[{self.iter_idx:5d}/{self.num_updates}] "
                              f"frames={self.frames:,} fps={fps:.0f} "
                              f"v_loss={value_loss:.4f} a_loss={action_loss:.4f} "
                              f"ent={entropy:.4f} mean_step_reward={mean_rew:.4f} "
                              f"vae_rew={vae_rew:.4f} vae_state={vae_state:.4f} "
                              f"vae_kl={vae_kl:.4f} vae_elbo={vae_elbo:.4f}")
                        self.logger.log_row({
                            'iter': self.iter_idx,
                            'frames': self.frames,
                            'fps': fps,
                            'value_loss': value_loss,
                            'action_loss': action_loss,
                            'entropy': entropy,
                            'total_loss': total_loss,
                            'mean_step_reward': mean_rew,
                            'vae_rew_loss': vae_rew,
                            'vae_state_loss': vae_state,
                            'vae_kl': vae_kl,
                            'vae_elbo': vae_elbo,
                            'eval_mean_bg': '',
                            'eval_tir': '',
                        })

                    # checkpoint
                    if self.iter_idx % args.save_interval == 0:
                        self.save(self.iter_idx)
                        gc.collect()  # mitigate scipy/pandas memory accumulation over long runs

                    # eval
                    if self.iter_idx % args.eval_interval == 0 and self.iter_idx > 0:
                        self.evaluate(tag=f'iter{self.iter_idx}')

            self.policy_storage.after_update()

        self.envs.close()
        print("[MetaLearner] Training complete.")

    def save(self, iter_idx: int):
        path = os.path.join(self.ckpt_dir, f'varibad_iter{iter_idx}.pt')
        torch.save({
            'iter_idx': iter_idx,
            'frames': self.frames,
            'encoder': self.vae.encoder.state_dict(),
            'reward_decoder': self.vae.reward_decoder.state_dict() if self.vae.reward_decoder else None,
            'policy': self.policy.actor_critic.state_dict(),
            'optimizer_policy': self.policy.optimizer.state_dict(),
            'optimizer_vae': self.vae.optimiser_vae.state_dict(),
        }, path)
        print(f"  [save] {path}")

    def evaluate(self, tag: str = 'eval'):
        """Quick evaluation on val patients (deterministic policy).
        Reports mean reward, mean BG, and TIR (% steps with BG in [70, 180] mg/dL).
        """
        args = self.args
        eval_rewards = []
        eval_bg_means = []
        eval_tirs = []

        for patient in args.val_patients[:2]:
            from envs.simglucose_varibad_env import VariBADGlucoseEnv
            env = VariBADGlucoseEnv(args, patient_name=patient, seed=9999)
            obs = env.reset()

            # init latent from prior
            z, mu, lv, h = self.vae.encoder.prior(batch_size=1)
            z = z.squeeze(0)  # [1 × latent_dim] → [latent_dim]... keep [1 × latent_dim]
            mu = mu.squeeze(0)
            lv = lv.squeeze(0)

            total_rew = 0.0
            bgs = []
            done = False
            while not done:
                obs_t = torch.from_numpy(obs).float().unsqueeze(0).to(device)
                lat = get_latent_for_policy(args, z, mu, lv)
                with torch.no_grad():
                    action = self.policy.actor_critic.act(obs_t, lat, deterministic=True)[1]
                obs, rew, done, info = env.step(action.cpu().numpy()[0])
                total_rew += rew
                bgs.append(info['cgm'])

                # update latent
                obs_t2 = torch.from_numpy(obs).float().unsqueeze(0).to(device)
                act_t = action
                rew_t = torch.tensor([[rew]], dtype=torch.float32).to(device)
                done_t = torch.tensor([[float(done)]], dtype=torch.float32).to(device)
                with torch.no_grad():
                    z2, mu2, lv2, h2 = self.vae.encoder(
                        actions=act_t.unsqueeze(0),
                        states=obs_t2.unsqueeze(0),
                        rewards=rew_t.unsqueeze(0),
                        hidden_state=h,
                        return_prior=False)
                z, mu, lv = z2, mu2, lv2
                h = h2

            bgs_arr = np.array(bgs)
            tir = float(np.mean((bgs_arr >= 70.0) & (bgs_arr <= 180.0)) * 100.0)  # %
            eval_rewards.append(total_rew)
            eval_bg_means.append(float(np.mean(bgs_arr)))
            eval_tirs.append(tir)
            env.close()

        mean_rew = np.mean(eval_rewards)
        mean_bg = np.mean(eval_bg_means)
        mean_tir = np.mean(eval_tirs)
        print(f"  [eval/{tag}] mean_reward={mean_rew:.2f}  mean_BG={mean_bg:.1f} mg/dL  TIR={mean_tir:.1f}%")
        self.logger.log_row({
            'iter': f'eval_{tag}',
            'frames': self.frames,
            'fps': '',
            'value_loss': '',
            'action_loss': '',
            'entropy': '',
            'total_loss': '',
            'mean_step_reward': mean_rew,
            'vae_rew_loss': '',
            'vae_state_loss': '',
            'vae_kl': '',
            'vae_elbo': '',
            'eval_mean_bg': mean_bg,
            'eval_tir': mean_tir,
        })
        return mean_rew, mean_bg, mean_tir
