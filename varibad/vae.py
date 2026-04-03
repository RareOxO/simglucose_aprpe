"""
VariBAD VAE: encoder + decoder + ELBO loss computation.
Adapted from: https://github.com/lmzintgraf/varibad
"""
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

from varibad.encoder import RNNEncoder
from varibad.decoder import RewardDecoder, StateTransitionDecoder
from varibad.storage import RolloutStorageVAE

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class VaribadVAE:
    """
    VAE component of VariBAD.
    - encoder:   q(z | tau) — GRU-based
    - decoder:   p(r | z, s, a) — reward decoder
    - ELBO loss: KL + reconstruction
    """

    def __init__(self, args, logger, get_iter_idx):
        self.args = args
        self.logger = logger
        self.get_iter_idx = get_iter_idx

        # build encoder
        self.encoder = RNNEncoder(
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

        # build decoders
        self.reward_decoder = None
        self.state_decoder = None

        latent_dim = args.latent_dim
        if getattr(args, 'disable_stochasticity_in_latent', False):
            latent_dim *= 2  # feed mean+logvar instead of sample

        if args.decode_reward and not args.disable_decoder:
            self.reward_decoder = RewardDecoder(
                args=args,
                layers=args.reward_decoder_layers,
                latent_dim=latent_dim,
                state_dim=args.state_dim,
                state_embed_dim=args.state_embedding_size,
                action_dim=args.action_dim,
                action_embed_dim=args.action_embedding_size,
                num_states=args.num_states,
                multi_head=args.multihead_for_reward,
                pred_type=args.rew_pred_type,
                input_prev_state=args.input_prev_state,
                input_action=args.input_action,
            ).to(device)

        if args.decode_state and not args.disable_decoder:
            self.state_decoder = StateTransitionDecoder(
                args=args,
                layers=args.state_decoder_layers,
                latent_dim=latent_dim,
                action_dim=args.action_dim,
                action_embed_dim=args.action_embedding_size,
                state_dim=args.state_dim,
                state_embed_dim=args.state_embedding_size,
                pred_type=args.state_pred_type,
            ).to(device)

        # VAE trajectory buffer
        self.rollout_storage = RolloutStorageVAE(
            num_processes=args.num_processes,
            max_trajectory_len=args.max_trajectory_len,
            zero_pad=True,
            max_num_rollouts=args.size_vae_buffer,
            state_dim=args.state_dim,
            action_dim=args.action_dim,
            vae_buffer_add_thresh=args.vae_buffer_add_thresh,
            task_dim=None,
        )

        # optimizer: encoder + all active decoders
        params = list(self.encoder.parameters())
        if self.reward_decoder is not None:
            params += list(self.reward_decoder.parameters())
        if self.state_decoder is not None:
            params += list(self.state_decoder.parameters())
        self.optimiser_vae = torch.optim.Adam(params, lr=args.lr_vae)

        # cached loss values for logging (updated each compute_vae_loss call)
        self.last_rew_loss = 0.0
        self.last_state_loss = 0.0
        self.last_kl = 0.0
        self.last_elbo = 0.0

    # ── loss components ─────────────────────────────────────────────────────

    def _compute_rew_loss(self, latent, prev_obs, next_obs, actions, rewards):
        """MSE reward reconstruction loss. Shape: [num_elbos × num_decodes × num_trajs]."""
        rew_pred = self.reward_decoder(latent, next_obs, prev_obs, actions.float())
        return (rew_pred - rewards).pow(2).mean(dim=-1)

    def _compute_state_loss(self, latent, prev_obs, next_obs, actions):
        """MSE state reconstruction loss."""
        state_pred = self.state_decoder(latent, prev_obs, actions)
        return (state_pred - next_obs).pow(2).mean(dim=-1)

    def _compute_kl_loss(self, latent_mean, latent_logvar, elbo_indices, batchsize):
        """KL(q(z|tau) || N(0,I))."""
        # shape: [(traj_len+1) × num_trajs]
        kl = -0.5 * (1 + latent_logvar - latent_mean.pow(2) - latent_logvar.exp()).sum(dim=-1)
        if elbo_indices is not None:
            task_indices = torch.arange(batchsize).repeat(self.args.vae_subsample_elbos)
            kl = kl[elbo_indices, task_indices].reshape(self.args.vae_subsample_elbos, batchsize)
        return kl

    # ── main loss ────────────────────────────────────────────────────────────

    def compute_loss(self, latent_mean, latent_logvar,
                     vae_prev_obs, vae_next_obs, vae_actions, vae_rewards,
                     vae_tasks, trajectory_lens):
        """Compute batched ELBO loss (with optional subsampling)."""
        max_traj_len = int(np.max(trajectory_lens))
        latent_mean = latent_mean[:max_traj_len + 1]
        latent_logvar = latent_logvar[:max_traj_len + 1]
        vae_prev_obs = vae_prev_obs[:max_traj_len]
        vae_next_obs = vae_next_obs[:max_traj_len]
        vae_actions = vae_actions[:max_traj_len]
        vae_rewards = vae_rewards[:max_traj_len]

        if not getattr(self.args, 'disable_stochasticity_in_latent', False):
            latent_samples = self.encoder._sample_gaussian(latent_mean, latent_logvar)
        else:
            latent_samples = torch.cat((latent_mean, latent_logvar), dim=-1)

        num_elbos = latent_samples.shape[0]
        num_decodes = vae_prev_obs.shape[0]
        batchsize = latent_samples.shape[1]

        # subsample ELBO terms
        if self.args.vae_subsample_elbos is not None:
            n_unique = len(np.unique(trajectory_lens))
            if n_unique == 1:
                elbo_indices = torch.LongTensor(
                    self.args.vae_subsample_elbos * batchsize).random_(0, num_elbos)
            else:
                elbo_indices = np.concatenate([
                    np.random.choice(range(t + 1), self.args.vae_subsample_elbos,
                                     replace=self.args.vae_subsample_elbos > (t + 1))
                    for t in trajectory_lens])
            task_indices = torch.arange(batchsize).repeat(self.args.vae_subsample_elbos)
            latent_samples = latent_samples[elbo_indices, task_indices, :].reshape(
                self.args.vae_subsample_elbos, batchsize, -1)
            num_elbos = latent_samples.shape[0]
        else:
            elbo_indices = None

        # expand observations for broadcasting
        dec_prev = vae_prev_obs.unsqueeze(0).expand(num_elbos, *vae_prev_obs.shape)
        dec_next = vae_next_obs.unsqueeze(0).expand(num_elbos, *vae_next_obs.shape)
        dec_act = vae_actions.unsqueeze(0).expand(num_elbos, *vae_actions.shape)
        dec_rew = vae_rewards.unsqueeze(0).expand(num_elbos, *vae_rewards.shape)

        # subsample decoding terms
        if self.args.vae_subsample_decodes is not None:
            idx0 = torch.arange(num_elbos).repeat(self.args.vae_subsample_decodes * batchsize)
            n_unique = len(np.unique(trajectory_lens))
            if n_unique == 1:
                idx1 = torch.LongTensor(
                    num_elbos * self.args.vae_subsample_decodes * batchsize).random_(0, num_decodes)
            else:
                idx1 = np.concatenate([
                    np.random.choice(range(t), num_elbos * self.args.vae_subsample_decodes, replace=True)
                    for t in trajectory_lens])
            idx2 = torch.arange(batchsize).repeat(num_elbos * self.args.vae_subsample_decodes)
            dec_prev = dec_prev[idx0, idx1, idx2, :].reshape(num_elbos, self.args.vae_subsample_decodes, batchsize, -1)
            dec_next = dec_next[idx0, idx1, idx2, :].reshape(num_elbos, self.args.vae_subsample_decodes, batchsize, -1)
            dec_act = dec_act[idx0, idx1, idx2, :].reshape(num_elbos, self.args.vae_subsample_decodes, batchsize, -1)
            dec_rew = dec_rew[idx0, idx1, idx2, :].reshape(num_elbos, self.args.vae_subsample_decodes, batchsize, -1)
            num_decodes = dec_prev.shape[1]

        # expand latent to match decoder inputs: [num_elbos × num_decodes × batchsize × latent_dim]
        dec_z = latent_samples.unsqueeze(0).expand(num_decodes, *latent_samples.shape).transpose(1, 0)

        # reward reconstruction
        if self.args.decode_reward and self.reward_decoder is not None:
            rew_loss = self._compute_rew_loss(dec_z, dec_prev, dec_next, dec_act, dec_rew)
            rew_loss = rew_loss.mean(dim=0) if self.args.vae_avg_elbo_terms else rew_loss.sum(dim=0)
            rew_loss = rew_loss.mean(dim=0) if self.args.vae_avg_reconstruction_terms else rew_loss.sum(dim=0)
            rew_loss = rew_loss.mean()
        else:
            rew_loss = torch.tensor(0.0).to(device)

        # state reconstruction
        if self.args.decode_state and self.state_decoder is not None:
            state_loss = self._compute_state_loss(dec_z, dec_prev, dec_next, dec_act)
            state_loss = state_loss.mean(dim=0) if self.args.vae_avg_elbo_terms else state_loss.sum(dim=0)
            state_loss = state_loss.mean(dim=0) if self.args.vae_avg_reconstruction_terms else state_loss.sum(dim=0)
            state_loss = state_loss.mean()
        else:
            state_loss = torch.tensor(0.0).to(device)

        # KL
        if not self.args.disable_kl_term:
            kl = self._compute_kl_loss(latent_mean, latent_logvar, elbo_indices, batchsize)
            kl = kl.mean(dim=0) if self.args.vae_avg_elbo_terms else kl.sum(dim=0)
            kl = kl.sum(dim=0).mean()
        else:
            kl = torch.tensor(0.0).to(device)

        return rew_loss, state_loss, torch.tensor(0.0).to(device), kl

    # ── public entry point ───────────────────────────────────────────────────

    def compute_vae_loss(self, update: bool = False, pretrain_index=None):
        """Sample a batch from VAE buffer, compute ELBO, optionally update."""
        if not self.rollout_storage.ready_for_update():
            return torch.tensor(0.0)

        prev_obs, next_obs, actions, rewards, tasks, traj_lens = \
            self.rollout_storage.get_batch(batchsize=self.args.vae_batch_num_trajs)

        # encode full trajectories (with prior prepended)
        _, latent_mean, latent_logvar, _ = self.encoder(
            actions=actions,
            states=next_obs,
            rewards=rewards,
            hidden_state=None,
            return_prior=True,
            detach_every=self.args.tbptt_stepsize,
        )

        rew_loss, state_loss, task_loss, kl = self.compute_loss(
            latent_mean, latent_logvar,
            prev_obs, next_obs, actions, rewards, tasks, traj_lens)

        elbo = (self.args.rew_loss_coeff * rew_loss
                + self.args.state_loss_coeff * state_loss
                + self.args.kl_weight * kl)

        if update:
            self.optimiser_vae.zero_grad()
            elbo.backward()
            if self.args.encoder_max_grad_norm:
                nn.utils.clip_grad_norm_(self.encoder.parameters(),
                                         self.args.encoder_max_grad_norm)
            if self.args.decoder_max_grad_norm and self.reward_decoder is not None:
                nn.utils.clip_grad_norm_(self.reward_decoder.parameters(),
                                         self.args.decoder_max_grad_norm)
            if self.args.decoder_max_grad_norm and self.state_decoder is not None:
                nn.utils.clip_grad_norm_(self.state_decoder.parameters(),
                                         self.args.decoder_max_grad_norm)
            self.optimiser_vae.step()

        # cache latest values for external logging
        self.last_rew_loss = rew_loss.item()
        self.last_state_loss = state_loss.item()
        self.last_kl = kl.item()
        self.last_elbo = elbo.item()

        return elbo
