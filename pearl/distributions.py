"""
TanhNormal distribution for continuous action spaces.
Represents X = tanh(Z) where Z ~ N(mean, std).
"""

import torch
from torch.distributions import Normal


class TanhNormal:
    """
    Distribution of X where X = tanh(Z), Z ~ N(mean, std).

    Provides numerically stable log_prob computation and both
    reparameterized (rsample) and non-reparameterized (sample) sampling.
    """

    def __init__(self, normal_mean, normal_std):
        self.normal_mean = normal_mean
        self.normal_std = normal_std
        self.normal = Normal(normal_mean, normal_std)

    def log_prob(self, value, pre_tanh_value=None):
        """
        Compute log probability of value under the TanhNormal distribution.

        Args:
            value: the tanh-squashed action in (-1, 1)
            pre_tanh_value: the pre-squash value z (optional, avoids inversion)
        """
        if pre_tanh_value is None:
            # Numerically stable tanh inverse: atanh(x) = 0.5 * log((1+x)/(1-x))
            eps = 1e-6
            pre_tanh_value = 0.5 * (
                torch.log((1 + value).clamp(min=eps))
                - torch.log((1 - value).clamp(min=eps))
            )
        return self.normal.log_prob(pre_tanh_value) - torch.log(
            1 - value.pow(2) + 1e-6
        )

    def sample(self):
        """Non-differentiable sample."""
        z = self.normal.sample().detach()
        return torch.tanh(z), z

    def rsample(self):
        """Differentiable (reparameterized) sample."""
        z = self.normal.rsample()
        return torch.tanh(z), z
