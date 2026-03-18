"""
Neural network building blocks for PEARL.
MLP, FlattenMlp (for Q-functions), and MlpEncoder (context encoder).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def identity(x):
    return x


class Mlp(nn.Module):
    """Standard multi-layer perceptron."""

    def __init__(
        self,
        hidden_sizes,
        output_size,
        input_size,
        init_w=3e-3,
        hidden_activation=F.relu,
        output_activation=identity,
        hidden_init=nn.init.xavier_uniform_,
        b_init_value=0.1,
        layer_norm=False,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.layer_norm = layer_norm

        self.fcs = nn.ModuleList()
        in_size = input_size
        for next_size in hidden_sizes:
            fc = nn.Linear(in_size, next_size)
            hidden_init(fc.weight)
            fc.bias.data.fill_(b_init_value)
            self.fcs.append(fc)
            in_size = next_size

        self.last_fc = nn.Linear(in_size, output_size)
        self.last_fc.weight.data.uniform_(-init_w, init_w)
        self.last_fc.bias.data.fill_(0)

        if layer_norm:
            self.layer_norms = nn.ModuleList(
                [nn.LayerNorm(s) for s in hidden_sizes]
            )

    def forward(self, x):
        h = x
        for i, fc in enumerate(self.fcs):
            h = fc(h)
            if self.layer_norm:
                h = self.layer_norms[i](h)
            h = self.hidden_activation(h)
        return self.output_activation(self.last_fc(h))


class FlattenMlp(Mlp):
    """
    MLP that concatenates all inputs along the last dimension before forward pass.
    Used for Q-functions: qf(obs, action, z) -> scalar.
    """

    def forward(self, *inputs, **kwargs):
        flat = torch.cat(inputs, dim=-1)
        return super().forward(flat, **kwargs)


class MlpEncoder(FlattenMlp):
    """
    Context encoder: maps a batch of transition tuples (o, a, r) to Gaussian
    parameters (mu, log_sigma) over the latent task space.

    Input:  [batch, context_dim]  where context_dim = obs_dim + action_dim + 1
    Output: [batch, 2 * latent_dim]  (first half = mu, second half = log_sigma params)
    """

    def reset(self, num_tasks=1):
        """No recurrent state — nothing to reset."""
        pass
