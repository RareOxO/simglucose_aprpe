"""
PEARL Agent: manages task context accumulation and posterior inference.

The agent maintains a running context (list of transitions) and uses
the context encoder to infer a distribution over the latent task embedding z.
Actions are conditioned on both the observation and the current z sample.
"""

import torch
import torch.nn.functional as F
import numpy as np


class PEARLAgent:
    """
    Agent that conditions its policy on a probabilistic task embedding z.

    z is inferred from recent transitions via the context encoder using
    a product-of-Gaussians aggregation (information bottleneck posterior).

    Parameters
    ----------
    latent_dim : int
        Dimensionality of the latent task embedding z.
    context_encoder : MlpEncoder
        Maps transition tuples to Gaussian parameters over z.
    policy : TanhGaussianPolicy
        Maps [obs, z] to action distributions.
    use_information_bottleneck : bool
        If True, use product-of-Gaussians with KL regularization.
        If False, use mean aggregation (deterministic z).
    use_next_obs_in_context : bool
        If True, context transitions include next_obs.
    device : str
        'cpu' or 'cuda'.
    """

    def __init__(
        self,
        latent_dim,
        context_encoder,
        policy,
        use_information_bottleneck=True,
        use_next_obs_in_context=False,
        device="cpu",
    ):
        self.latent_dim = latent_dim
        self.context_encoder = context_encoder
        self.policy = policy
        self.use_information_bottleneck = use_information_bottleneck
        self.use_next_obs_in_context = use_next_obs_in_context
        self.device = device

        # Current posterior distribution parameters
        self.z_means = None
        self.z_vars = None
        self.z = None  # current sample from posterior
        # Online context buffer (accumulated during rollout)
        self._context = None

        self.clear_z()

    # ------------------------------------------------------------------
    # Context / posterior management
    # ------------------------------------------------------------------

    def clear_z(self, num_tasks=1):
        """Reset task embedding to the prior N(0, I)."""
        self.z_means = torch.zeros(num_tasks, self.latent_dim, device=self.device)
        self.z_vars = torch.ones(num_tasks, self.latent_dim, device=self.device)
        self.z = torch.zeros(num_tasks, self.latent_dim, device=self.device)
        self._context = None

    def sample_z(self):
        """Draw a new z sample from the current posterior."""
        if self.use_information_bottleneck:
            std = torch.sqrt(self.z_vars.clamp(min=1e-8))
            self.z = self.z_means + torch.randn_like(self.z_means) * std
        else:
            self.z = self.z_means

    def update_context(self, obs, action, reward, next_obs=None):
        """
        Append one transition to the online context buffer.

        obs, action : numpy arrays
        reward      : scalar float
        next_obs    : numpy array (used only if use_next_obs_in_context)
        """
        o = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a = torch.tensor(action, dtype=torch.float32, device=self.device).unsqueeze(0)
        r = torch.tensor([[reward]], dtype=torch.float32, device=self.device)

        if self.use_next_obs_in_context and next_obs is not None:
            no = torch.tensor(next_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            data = torch.cat([o, a, r, no], dim=-1)
        else:
            data = torch.cat([o, a, r], dim=-1)  # [1, context_dim]

        if self._context is None:
            self._context = data
        else:
            self._context = torch.cat([self._context, data], dim=0)

    def infer_posterior(self, context):
        """
        Infer the task posterior from a batch of context transitions.

        Uses a product-of-Gaussians over per-sample Gaussian predictions
        to aggregate context into a single posterior distribution.

        Parameters
        ----------
        context : Tensor [n_samples, context_dim]  or  [meta_batch, n_samples, context_dim]
        """
        if context.dim() == 2:
            context = context.unsqueeze(0)  # [1, n, ctx_dim]

        meta_batch, n_samples, _ = context.shape
        ctx_flat = context.reshape(meta_batch * n_samples, -1)

        params = self.context_encoder(ctx_flat)           # [MB*NS, 2*LD]
        params = params.view(meta_batch, n_samples, -1)   # [MB, NS, 2*LD]

        if self.use_information_bottleneck:
            mu = params[:, :, : self.latent_dim]                          # [MB, NS, LD]
            sigma_sq = F.softplus(params[:, :, self.latent_dim :]) + 1e-8  # [MB, NS, LD]

            # Product of Gaussians: aggregate across context samples
            precision = 1.0 / sigma_sq                                    # [MB, NS, LD]
            posterior_var = 1.0 / (precision.sum(dim=1) + 1e-8)          # [MB, LD]
            posterior_mu = posterior_var * (precision * mu).sum(dim=1)   # [MB, LD]
        else:
            posterior_mu = params[:, :, : self.latent_dim].mean(dim=1)   # [MB, LD]
            posterior_var = torch.zeros_like(posterior_mu)

        self.z_means = posterior_mu
        self.z_vars = posterior_var
        self.sample_z()

    def infer_posterior_from_online_context(self):
        """Infer posterior from the accumulated online context buffer."""
        if self._context is not None:
            self.infer_posterior(self._context)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def get_action(self, obs, deterministic=False):
        """
        Select an action for a single observation.

        Returns a numpy array in [-1, 1] (tanh-squashed).
        The environment wrapper converts this to the real action range.
        """
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
        if obs_t.dim() == 1:
            obs_t = obs_t.unsqueeze(0)

        z = self.z if self.z is not None else torch.zeros(
            1, self.latent_dim, device=self.device
        )
        # Ensure z matches batch size (z is [num_tasks, LD], take first task)
        z_single = z[:1]
        obs_z = torch.cat([obs_t, z_single], dim=-1)

        with torch.no_grad():
            action, _, _, _, _ = self.policy(obs_z, deterministic=deterministic)

        return action.cpu().numpy().flatten()

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @property
    def networks(self):
        return [self.context_encoder, self.policy]
