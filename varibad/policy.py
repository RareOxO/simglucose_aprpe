"""
Actor-Critic policy for VariBAD PPO.
Adapted from: https://github.com/lmzintgraf/varibad

Policy input: [state (52D), latent (latent_dim * 2)]  → dim = 52 + 32 = 84 (default)
Action space: continuous Box(1,) with squashed Gaussian
"""
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.distributions import Normal

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _normc_init(weight, std: float = 1.0):
    """Column-wise normalization initialization."""
    with torch.no_grad():
        weight.normal_(0, 1)
        weight.mul_(std / weight.norm(2, dim=0, keepdim=True).clamp(min=1e-8))


def _build_layers(input_dim, hidden_layers, activation):
    layers = []
    curr = input_dim
    for h in hidden_layers:
        layers.append(nn.Linear(curr, h))
        layers.append(activation())
        curr = h
    return nn.Sequential(*layers), curr


class DiagGaussian(nn.Module):
    """Diagonal Gaussian distribution head for continuous actions."""

    def __init__(self, input_dim: int, action_dim: int, init_std: float = 1.0):
        super().__init__()
        self.fc_mean = nn.Linear(input_dim, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), fill_value=float(init_std)).log())
        # init mean layer
        _normc_init(self.fc_mean.weight, std=0.01)
        nn.init.constant_(self.fc_mean.bias, 0)

    def forward(self, x):
        # tanh squashes mean to (-1, 1), preventing unbounded growth that
        # saturates clamp in act() → frozen deterministic policy
        mean = torch.tanh(self.fc_mean(x))
        # clamp logstd to prevent std collapse (→ NaN) or explosion
        std = self.log_std.clamp(min=-4.0, max=2.0).exp().expand_as(mean)
        return Normal(mean, std)


class Policy(nn.Module):
    """
    Actor-Critic policy.

    Architecture:
        [state | latent_mean | latent_logvar] → shared_mlp → actor_head + critic_head

    pass_state_to_policy: True
    pass_latent_to_policy: True  (concatenates mean + logvar → latent_dim * 2)
    pass_belief_to_policy: False (not used in simglucose)
    pass_task_to_policy: False
    """

    def __init__(self,
                 args,
                 pass_state_to_policy: bool = True,
                 pass_latent_to_policy: bool = True,
                 pass_belief_to_policy: bool = False,
                 pass_task_to_policy: bool = False,
                 dim_state: int = 52,
                 dim_latent: int = 32,      # latent_dim * 2
                 dim_belief: int = 0,
                 dim_task: int = 0,
                 hidden_layers=None,
                 activation_function: str = 'tanh',
                 policy_initialisation: str = 'normc',
                 action_space=None,
                 init_std: float = 1.0):
        super().__init__()

        if hidden_layers is None:
            hidden_layers = [256, 256]

        self.args = args
        self.pass_state = pass_state_to_policy
        self.pass_latent = pass_latent_to_policy
        self.pass_belief = pass_belief_to_policy
        self.pass_task = pass_task_to_policy

        # activation
        act_fn = {'tanh': nn.Tanh, 'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU}[activation_function]

        # compute input dim
        input_dim = 0
        if pass_state_to_policy:
            input_dim += dim_state
        if pass_latent_to_policy:
            input_dim += dim_latent
        if pass_belief_to_policy:
            input_dim += dim_belief
        if pass_task_to_policy:
            input_dim += dim_task

        assert input_dim > 0, "Policy has no inputs"

        # shared trunk
        self.shared, trunk_out_dim = _build_layers(input_dim, hidden_layers, act_fn)

        # actor head (outputs action distribution)
        action_dim = action_space.shape[0]
        self.dist = DiagGaussian(trunk_out_dim, action_dim, init_std=init_std)

        # critic head (outputs scalar value)
        self.critic_linear = nn.Linear(trunk_out_dim, 1)
        _normc_init(self.critic_linear.weight)
        nn.init.constant_(self.critic_linear.bias, 0)

        # init shared layers
        for layer in self.shared:
            if isinstance(layer, nn.Linear):
                if policy_initialisation == 'normc':
                    _normc_init(layer.weight)
                else:
                    nn.init.orthogonal_(layer.weight)
                nn.init.constant_(layer.bias, 0)

    def _get_input(self, state, latent, belief, task):
        parts = []
        if self.pass_state and state is not None:
            parts.append(state)
        if self.pass_latent and latent is not None:
            parts.append(latent)
        if self.pass_belief and belief is not None:
            parts.append(belief)
        if self.pass_task and task is not None:
            parts.append(task)
        return torch.cat(parts, dim=-1)

    def forward(self, state, latent, belief=None, task=None):
        """Returns (value, features_for_actor)."""
        x = self._get_input(state, latent, belief, task)
        features = self.shared(x)
        value = self.critic_linear(features)
        return value, features

    def act(self, state, latent, belief=None, task=None, deterministic: bool = False):
        """Sample action and return (value, action)."""
        value, features = self.forward(state, latent, belief, task)
        dist = self.dist(features)
        if deterministic:
            action = dist.mean
        else:
            action = dist.rsample()
        # clamp to valid policy range [-1, 1] — env adapter handles mapping to basal
        action = action.clamp(-1.0, 1.0)
        return value, action

    def get_value(self, state, latent, belief=None, task=None):
        value, _ = self.forward(state, latent, belief, task)
        return value

    def evaluate_actions(self, state, latent, belief, task, action):
        """Returns (value, log_prob, entropy) for given actions."""
        value, features = self.forward(state, latent, belief, task)
        dist = self.dist(features)
        log_probs = dist.log_prob(action).sum(-1, keepdim=True)
        entropy = dist.entropy().sum(-1).mean()
        return value, log_probs, entropy


def get_latent_for_policy(args, latent_sample, latent_mean, latent_logvar):
    """Concatenate [mean | logvar] as the latent belief for the policy."""
    if latent_mean is None:
        return None
    # shape: [..., latent_dim * 2]
    return torch.cat([latent_mean, latent_logvar], dim=-1)
