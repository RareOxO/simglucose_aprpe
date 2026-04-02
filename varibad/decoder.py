"""
Decoder networks for VariBAD VAE.
Adapted from: https://github.com/lmzintgraf/varibad

We use the standard (non-multihead) reward decoder only.
StateTransitionDecoder is available but disabled by default (decode_state=False).
"""
import torch
import torch.nn as nn
from torch.nn import functional as F

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _build_mlp(input_dim: int, hidden_layers: list, output_dim: int) -> nn.Sequential:
    layers = []
    curr = input_dim
    for h in hidden_layers:
        layers += [nn.Linear(curr, h), nn.ReLU()]
        curr = h
    layers.append(nn.Linear(curr, output_dim))
    return nn.Sequential(*layers)


class RewardDecoder(nn.Module):
    """
    Predicts r_t from (latent z, next_state, prev_state, action).

    Input:  latent z (latent_dim) + next_state embed + prev_state embed + action embed
    Output: scalar reward prediction
    """

    def __init__(self, args, layers, latent_dim, state_dim, state_embed_dim,
                 action_dim, action_embed_dim, num_states=0,
                 multi_head=False, pred_type='deterministic',
                 input_prev_state=True, input_action=True):
        super().__init__()

        assert not multi_head, "multi-head reward decoder not used in simglucose"
        self.input_prev_state = input_prev_state
        self.input_action = input_action
        self.pred_type = pred_type

        # embedders
        self.state_encoder = nn.Sequential(nn.Linear(state_dim, state_embed_dim), nn.ReLU())
        if input_prev_state:
            self.prev_state_encoder = nn.Sequential(nn.Linear(state_dim, state_embed_dim), nn.ReLU())
        if input_action:
            self.action_encoder = nn.Sequential(nn.Linear(action_dim, action_embed_dim), nn.ReLU())

        input_dim = latent_dim + state_embed_dim
        if input_prev_state:
            input_dim += state_embed_dim
        if input_action:
            input_dim += action_embed_dim

        self.fc = _build_mlp(input_dim, layers, 1)

    def forward(self, latent, next_state, prev_state=None, action=None):
        """
        Args:
            latent:     [... × latent_dim]
            next_state: [... × state_dim]
            prev_state: [... × state_dim] or None
            action:     [... × action_dim] or None

        Returns:
            rew_pred: [... × 1]
        """
        parts = [latent, self.state_encoder(next_state)]
        if self.input_prev_state and prev_state is not None:
            parts.append(self.prev_state_encoder(prev_state))
        if self.input_action and action is not None:
            parts.append(self.action_encoder(action))
        h = torch.cat(parts, dim=-1)
        return self.fc(h)


class StateTransitionDecoder(nn.Module):
    """
    Predicts next_state from (latent z, prev_state, action).
    Disabled by default (decode_state=False in config).
    """

    def __init__(self, args, layers, latent_dim, action_dim, action_embed_dim,
                 state_dim, state_embed_dim, pred_type='deterministic'):
        super().__init__()
        self.pred_type = pred_type
        self.state_encoder = nn.Sequential(nn.Linear(state_dim, state_embed_dim), nn.ReLU())
        self.action_encoder = nn.Sequential(nn.Linear(action_dim, action_embed_dim), nn.ReLU())
        input_dim = latent_dim + state_embed_dim + action_embed_dim
        out_dim = state_dim if pred_type == 'deterministic' else state_dim * 2
        self.fc = _build_mlp(input_dim, layers, out_dim)

    def forward(self, latent, prev_state, action):
        h = torch.cat([latent, self.state_encoder(prev_state), self.action_encoder(action)], dim=-1)
        return self.fc(h)
