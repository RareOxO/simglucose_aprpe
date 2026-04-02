"""
RNN Encoder for VariBAD.
Adapted from: https://github.com/lmzintgraf/varibad
Computes q(z | tau_{0:t}) via a GRU over (action, state, reward) triples.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class FeatureExtractor(nn.Module):
    """Simple one-layer FC feature extractor with optional activation."""

    def __init__(self, input_dim: int, output_dim: int, activation=F.relu):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        self.activation = activation

    def forward(self, x):
        return self.activation(self.fc(x))


class RNNEncoder(nn.Module):
    """
    GRU-based trajectory encoder: (a_t, s_t, r_t) → q(z_t | tau_{0:t}).

    Input per step: action (action_dim), state (state_dim), reward (1)
    Output:         latent_sample, latent_mean, latent_logvar, hidden_state

    Shapes (batch = num_processes):
        input  : [seq_len × batch × dim]
        output : [seq_len (or seq_len+1 with prior) × batch × latent_dim]
    """

    def __init__(self,
                 args,
                 layers_before_gru=(),
                 hidden_size=128,
                 layers_after_gru=(),
                 latent_dim=16,
                 action_dim=1,
                 action_embed_dim=8,
                 state_dim=52,
                 state_embed_dim=32,
                 reward_size=1,
                 reward_embed_size=8):
        super().__init__()

        self.args = args
        self.latent_dim = latent_dim
        self.hidden_size = hidden_size

        # input embedders
        self.state_encoder = FeatureExtractor(state_dim, state_embed_dim, F.relu)
        self.action_encoder = FeatureExtractor(action_dim, action_embed_dim, F.relu)
        self.reward_encoder = FeatureExtractor(reward_size, reward_embed_size, F.relu)

        curr_dim = action_embed_dim + state_embed_dim + reward_embed_size

        # FC layers before GRU
        self.fc_before_gru = nn.ModuleList()
        for dim in layers_before_gru:
            self.fc_before_gru.append(nn.Linear(curr_dim, dim))
            curr_dim = dim

        # GRU
        self.gru = nn.GRU(input_size=curr_dim, hidden_size=hidden_size, num_layers=1)
        for name, param in self.gru.named_parameters():
            if 'bias' in name:
                nn.init.constant_(param, 0)
            elif 'weight' in name:
                nn.init.orthogonal_(param)

        # FC layers after GRU
        curr_dim = hidden_size
        self.fc_after_gru = nn.ModuleList()
        for dim in layers_after_gru:
            self.fc_after_gru.append(nn.Linear(curr_dim, dim))
            curr_dim = dim

        # output heads
        self.fc_mu = nn.Linear(curr_dim, latent_dim)
        self.fc_logvar = nn.Linear(curr_dim, latent_dim)

    # ── reparameterisation ──────────────────────────────────────────────────

    def _sample_gaussian(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps.mul(std).add_(mu)

    # ── prior (zero hidden state) ───────────────────────────────────────────

    def prior(self, batch_size: int, sample: bool = True):
        """Return prior distribution q(z | ∅) from zero hidden state."""
        # use the same device as model parameters
        param_device = next(self.parameters()).device
        h = torch.zeros((1, batch_size, self.hidden_size), requires_grad=True, device=param_device)
        hidden = h
        # post-GRU layers
        for layer in self.fc_after_gru:
            h = F.relu(layer(h))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self._sample_gaussian(mu, logvar) if sample else mu
        return z, mu, logvar, hidden

    # ── reset hidden state at task boundary ────────────────────────────────

    def reset_hidden(self, hidden_state, done):
        """Zero hidden state for finished episodes (task boundary)."""
        if hidden_state.dim() != done.dim():
            if done.dim() == 2:
                done = done.unsqueeze(0)
            elif done.dim() == 1:
                done = done.unsqueeze(0).unsqueeze(2)
        return hidden_state * (1 - done)

    # ── forward pass ────────────────────────────────────────────────────────

    def forward(self, actions, states, rewards, hidden_state,
                return_prior: bool = False, sample: bool = True,
                detach_every=None):
        """
        Args:
            actions:       [seq_len × batch × action_dim]
            states:        [seq_len × batch × state_dim]
            rewards:       [seq_len × batch × 1]
            hidden_state:  [1 × batch × hidden_size] or None
            return_prior:  if True, prepend prior embedding to outputs
            sample:        if True, sample z; else return mean
            detach_every:  TBPTT chunk length (None = no detach)

        Returns:
            latent_sample:  [(seq_len[+1]) × batch × latent_dim]
            latent_mean:    [(seq_len[+1]) × batch × latent_dim]
            latent_logvar:  [(seq_len[+1]) × batch × latent_dim]
            hidden_states:  [(seq_len[+1]) × batch × hidden_size]
        """
        # normalize actions to [-1, 1] if needed
        if getattr(self.args, 'norm_actions_post_sampling', False):
            actions = torch.tanh(actions)

        # ensure [seq_len × batch × dim]
        actions = actions.reshape((-1, *actions.shape[-2:]))
        states = states.reshape((-1, *states.shape[-2:]))
        rewards = rewards.reshape((-1, *rewards.shape[-2:]))
        if hidden_state is not None:
            hidden_state = hidden_state.reshape((-1, *hidden_state.shape[-2:]))

        if return_prior:
            prior_z, prior_mu, prior_logvar, prior_h = self.prior(actions.shape[1])
            hidden_state = prior_h.clone()

        # embed inputs
        ha = self.action_encoder(actions)
        hs = self.state_encoder(states)
        hr = self.reward_encoder(rewards)
        h = torch.cat((ha, hs, hr), dim=2)

        # pre-GRU FC layers
        for layer in self.fc_before_gru:
            h = F.relu(layer(h))

        # GRU forward
        if detach_every is None:
            output, _ = self.gru(h, hidden_state)
        else:
            output = []
            for i in range(int(np.ceil(h.shape[0] / detach_every))):
                chunk = h[i * detach_every: i * detach_every + detach_every]
                curr_out, hidden_state = self.gru(chunk, hidden_state)
                output.append(curr_out)
                hidden_state = hidden_state.detach()
            output = torch.cat(output, dim=0)

        gru_h = output.clone()

        # post-GRU FC layers
        for layer in self.fc_after_gru:
            gru_h = F.relu(layer(gru_h))

        # output heads
        mu = self.fc_mu(gru_h)
        logvar = self.fc_logvar(gru_h)
        z = self._sample_gaussian(mu, logvar) if sample else mu

        if return_prior:
            z = torch.cat((prior_z, z))
            mu = torch.cat((prior_mu, mu))
            logvar = torch.cat((prior_logvar, logvar))
            output = torch.cat((prior_h, output))

        # squeeze if single-step (seq_len == 1 and not return_prior)
        if mu.shape[0] == 1:
            z, mu, logvar = z[0], mu[0], logvar[0]

        return z, mu, logvar, output
