"""
PPO update for VariBAD.
Adapted from: https://github.com/lmzintgraf/varibad
"""
import torch
import torch.nn as nn

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class PPO:
    """
    PPO trainer. Manages policy optimizer, learning rate schedule, and update loop.

    The VAE (encoder + decoder) is updated separately via vae.compute_vae_loss().
    rlloss_through_encoder=False (default): RL loss does NOT backprop through encoder.
    """

    def __init__(self, args, policy, value_loss_coef, entropy_coef,
                 policy_optimiser='adam', policy_anneal_lr=False,
                 train_steps=None, lr=3e-4, eps=1e-5,
                 ppo_epoch=5, num_mini_batch=4, use_huber_loss=False,
                 use_clipped_value_loss=True, clip_param=0.2,
                 optimiser_vae=None):

        self.args = args
        self.actor_critic = policy
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.clip_param = clip_param
        self.ppo_epoch = ppo_epoch
        self.num_mini_batch = num_mini_batch
        self.use_huber_loss = use_huber_loss
        self.use_clipped_value_loss = use_clipped_value_loss
        self.optimiser_vae = optimiser_vae

        if policy_optimiser == 'adam':
            self.optimizer = torch.optim.Adam(policy.parameters(), lr=lr, eps=eps)
        elif policy_optimiser == 'rmsprop':
            self.optimizer = torch.optim.RMSprop(policy.parameters(), lr=lr, eps=eps)
        else:
            raise ValueError(f"Unknown optimiser {policy_optimiser}")

        self.lr_scheduler = None
        if policy_anneal_lr and train_steps is not None:
            lam = lambda step: 1.0 - step / train_steps
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lam)

    def update(self, policy_storage, vae):
        """
        Run PPO update over the current rollout.

        Args:
            policy_storage: OnlineStorage with current rollout
            vae:            VaribadVAE for separate VAE updates

        Returns:
            (value_loss, action_loss, dist_entropy, total_loss) averaged over epochs
        """
        from varibad.policy import get_latent_for_policy

        # compute advantages
        advantages = policy_storage.returns[:-1] - policy_storage.value_preds[:-1]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)

        # compute old log-probs under current policy
        policy_storage.before_update(self.actor_critic)

        value_loss_epoch = 0.0
        action_loss_epoch = 0.0
        dist_entropy_epoch = 0.0
        loss_epoch = 0.0

        for _ in range(self.ppo_epoch):
            generator = policy_storage.feed_forward_generator(
                advantages, num_mini_batch=self.num_mini_batch)

            for batch in generator:
                (state_b, _, _,
                 action_b,
                 lat_s_b, lat_m_b, lat_lv_b,
                 value_b, return_b, old_lp_b, adv_b) = batch

                # concatenate latent [mean | logvar]
                latent_b = get_latent_for_policy(
                    self.args,
                    latent_sample=lat_s_b,
                    latent_mean=lat_m_b,
                    latent_logvar=lat_lv_b,
                )

                values, log_probs, dist_entropy = self.actor_critic.evaluate_actions(
                    state_b, latent_b, None, None, action_b)

                # PPO clipped objective
                ratio = torch.exp(log_probs - old_lp_b)
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_b
                action_loss = -torch.min(surr1, surr2).mean()

                # value loss
                if self.use_clipped_value_loss:
                    value_pred_clipped = value_b + (values - value_b).clamp(
                        -self.clip_param, self.clip_param)
                    vf_loss1 = (values - return_b).pow(2)
                    vf_loss2 = (value_pred_clipped - return_b).pow(2)
                    value_loss = 0.5 * torch.max(vf_loss1, vf_loss2).mean()
                elif self.use_huber_loss:
                    value_loss = nn.functional.smooth_l1_loss(values, return_b)
                else:
                    value_loss = 0.5 * (values - return_b).pow(2).mean()

                loss = (value_loss * self.value_loss_coef
                        + action_loss
                        - dist_entropy * self.entropy_coef)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(),
                                         self.args.policy_max_grad_norm)
                self.optimizer.step()

                value_loss_epoch += value_loss.item()
                action_loss_epoch += action_loss.item()
                dist_entropy_epoch += dist_entropy.item()
                loss_epoch += loss.item()

        # VAE updates (separate from policy)
        if not self.args.rlloss_through_encoder:
            for _ in range(self.args.num_vae_updates):
                vae.compute_vae_loss(update=True)

        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        n = self.ppo_epoch * self.num_mini_batch
        return (value_loss_epoch / n, action_loss_epoch / n,
                dist_entropy_epoch / n, loss_epoch / n)
