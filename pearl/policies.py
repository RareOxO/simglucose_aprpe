"""
Stochastic policy with tanh squashing for continuous action spaces.
The policy takes [obs, z] concatenated as input and outputs a TanhNormal distribution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from pearl.networks import Mlp
from pearl.distributions import TanhNormal

LOG_SIG_MAX = 2
LOG_SIG_MIN = -20


class TanhGaussianPolicy(Mlp):
    """
    Policy network outputting a Gaussian distribution squashed through tanh.

    Input:  [obs, z]  (observation concatenated with task embedding)
    Output: action sampled from tanh(N(mu(s,z), sigma(s,z)))

    The log_std is predicted by a separate head sharing the same hidden layers.
    """

    def __init__(
        self,
        hidden_sizes,
        obs_dim,
        latent_dim,
        action_dim,
        std=None,
        init_w=1e-3,
        **kwargs,
    ):
        super().__init__(
            hidden_sizes,
            output_size=action_dim,
            input_size=obs_dim + latent_dim,
            init_w=init_w,
            **kwargs,
        )
        self.latent_dim = latent_dim

        if std is None:
            last_hidden = hidden_sizes[-1] if hidden_sizes else obs_dim + latent_dim
            self.last_fc_log_std = nn.Linear(last_hidden, action_dim)
            self.last_fc_log_std.weight.data.uniform_(-init_w, init_w)
            self.last_fc_log_std.bias.data.uniform_(-init_w, init_w)
            self.std = None
        else:
            self.std = std
            self.log_std = np.log(std)

    def forward(
        self,
        obs,
        reparameterize=True,
        deterministic=False,
        return_log_prob=False,
    ):
        """
        Args:
            obs: [batch, obs_dim + latent_dim]  (obs already concatenated with z)
            reparameterize: use reparameterized sampling (for policy gradient)
            deterministic: return tanh(mean) with no stochasticity
            return_log_prob: compute and return log probability of sampled action

        Returns:
            action, mean, log_std, log_prob, pre_tanh_value
            (log_prob and pre_tanh_value are None if return_log_prob=False)
        """
        h = obs
        for fc in self.fcs:
            h = self.hidden_activation(fc(h))
        mean = self.last_fc(h)

        if self.std is None:
            log_std = self.last_fc_log_std(h)
            log_std = torch.clamp(log_std, LOG_SIG_MIN, LOG_SIG_MAX)
            std = torch.exp(log_std)
        else:
            std = torch.full_like(mean, self.std)
            log_std = torch.full_like(mean, self.log_std)

        log_prob = None
        pre_tanh_value = None

        if deterministic:
            action = torch.tanh(mean)
        else:
            tanh_normal = TanhNormal(mean, std)
            if reparameterize:
                action, pre_tanh_value = tanh_normal.rsample()
            else:
                action, pre_tanh_value = tanh_normal.sample()

            if return_log_prob:
                log_prob = tanh_normal.log_prob(
                    action, pre_tanh_value=pre_tanh_value
                )
                log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, mean, log_std, log_prob, pre_tanh_value
