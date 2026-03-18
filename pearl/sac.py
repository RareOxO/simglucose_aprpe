"""
PEARL Soft Actor-Critic meta-RL algorithm.

Architecture follows the ARLPE paper (Yuxue Hui et al.) which adapts
PEARL (Rakelly et al., 2019) for glucose control across multiple T1D patients.

Key additions over standard SAC:
  1. Context encoder q(z|c): infers a Gaussian task embedding from transitions.
  2. All networks conditioned on z: policy π(a|s,z), Q(s,a,z), V(s,z).
  3. KL regularisation: KL(q(z|c) || N(0,I)) encourages task-relevant encoding.
  4. Meta-batch training: update jointly across multiple patient tasks per step.

Training loop
-------------
  for iteration in range(num_iterations):
      sample num_tasks_sample tasks
      for each task:
          collect num_steps_prior transitions with z ~ prior
          infer posterior z ~ q(z|context)
          collect num_steps_posterior transitions with z ~ posterior
      for train_step in range(num_train_steps_per_itr):
          sample meta_batch tasks
          update context_encoder + Q1 (joint, Q1-loss + KL)
          update Q2
          update V
          update policy
          soft-update target V
"""

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import os

from pearl.replay_buffer import MultiTaskReplayBuffer


class PEARLSoftActorCritic:
    """
    PEARL meta-RL trainer for multi-patient glucose control.

    Parameters
    ----------
    train_env : MultiTaskT1DEnv
        Environment with n_train_tasks patient tasks.
    eval_env : MultiTaskT1DEnv
        Environment with n_eval_tasks patient tasks (held-out population).
    agent : PEARLAgent
        Holds the context encoder and policy.
    qf1, qf2 : FlattenMlp
        Two Q-function networks (double-Q trick).
    vf : Mlp
        Value function network.
    target_vf : Mlp
        Exponential moving-average copy of vf used for stable Q-targets.
    """

    def __init__(
        self,
        train_env,
        eval_env,
        agent,
        qf1,
        qf2,
        vf,
        target_vf,
        # Meta-training schedule
        num_iterations=50,
        num_train_steps_per_itr=1000,
        num_initial_steps=400,
        num_tasks_sample=5,
        num_steps_prior=200,
        num_steps_posterior=200,
        num_extra_rl_steps_posterior=0,
        # Batch sizes
        batch_size=64,
        embedding_batch_size=64,
        embedding_mini_batch_size=64,
        # Episode length
        max_path_length=480,
        meta_batch=16,
        # SAC hyper-parameters
        discount=0.99,
        soft_target_tau=0.005,
        policy_lr=3e-4,
        qf_lr=3e-4,
        vf_lr=3e-4,
        context_lr=3e-4,
        reward_scale=5.0,
        kl_lambda=0.1,
        use_information_bottleneck=True,
        policy_mean_reg_weight=1e-3,
        policy_std_reg_weight=1e-3,
        # Misc
        device="cpu",
        save_dir=None,
    ):
        self.train_env = train_env
        self.eval_env = eval_env
        self.agent = agent
        self.qf1 = qf1
        self.qf2 = qf2
        self.vf = vf
        self.target_vf = target_vf

        self.num_iterations = num_iterations
        self.num_train_steps_per_itr = num_train_steps_per_itr
        self.num_initial_steps = num_initial_steps
        self.num_tasks_sample = num_tasks_sample
        self.num_steps_prior = num_steps_prior
        self.num_steps_posterior = num_steps_posterior
        self.num_extra_rl_steps_posterior = num_extra_rl_steps_posterior

        self.batch_size = batch_size
        self.embedding_batch_size = embedding_batch_size
        self.embedding_mini_batch_size = embedding_mini_batch_size
        self.max_path_length = max_path_length
        self.meta_batch = meta_batch

        self.discount = discount
        self.soft_target_tau = soft_target_tau
        self.reward_scale = reward_scale
        self.kl_lambda = kl_lambda
        self.use_information_bottleneck = use_information_bottleneck
        self.policy_mean_reg_weight = policy_mean_reg_weight
        self.policy_std_reg_weight = policy_std_reg_weight

        self.device = device
        self.save_dir = save_dir

        # Optimizers
        self.policy_optimizer = optim.Adam(agent.policy.parameters(), lr=policy_lr)
        self.qf1_optimizer = optim.Adam(qf1.parameters(), lr=qf_lr)
        self.qf2_optimizer = optim.Adam(qf2.parameters(), lr=qf_lr)
        self.vf_optimizer = optim.Adam(vf.parameters(), lr=vf_lr)
        self.context_optimizer = optim.Adam(
            agent.context_encoder.parameters(), lr=context_lr
        )

        # Replay buffers (one per task)
        obs_dim = train_env.obs_dim
        action_dim = train_env.action_dim
        n_train = train_env.n_tasks

        self.replay_buffer = MultiTaskReplayBuffer(
            max_size=1_000_000,
            obs_dim=obs_dim,
            action_dim=action_dim,
            n_tasks=n_train,
        )
        self.enc_replay_buffer = MultiTaskReplayBuffer(
            max_size=1_000_000,
            obs_dim=obs_dim,
            action_dim=action_dim,
            n_tasks=n_train,
        )

        # Context input dimension: obs + action + reward
        use_next = agent.use_next_obs_in_context
        self._context_dim = obs_dim + action_dim + 1 + (obs_dim if use_next else 0)

        # Latent dimension (inferred from encoder output size)
        self._latent_dim = agent.context_encoder.output_size // 2

        # Initialise target network
        self._hard_update_target()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self):
        """Run the full meta-training loop."""
        print("=== PEARL Meta-Training ===")
        print(f"Training tasks : {self.train_env.n_tasks} patients")
        print(f"Eval tasks     : {self.eval_env.n_tasks} patients")
        print(f"Iterations     : {self.num_iterations}")
        print(f"Train steps/itr: {self.num_train_steps_per_itr}")
        print()

        # --- Initial data collection (random policy, z ~ prior) ---
        print("Collecting initial data...")
        for task_idx in range(self.train_env.n_tasks):
            self.train_env.reset_task(task_idx)
            self.agent.clear_z()
            self._collect_data(
                task_idx,
                self.num_initial_steps,
                add_to_enc=True,
                add_to_rl=True,
                z_from_prior=True,
            )
        print(f"  Collected {self.num_initial_steps} steps per task.\n")

        # --- Meta-training iterations ---
        for itr in range(self.num_iterations):
            print(f"[Iter {itr + 1:3d}/{self.num_iterations}]", end="  ")

            # Sample tasks and collect context + RL data
            task_indices = np.random.choice(
                self.train_env.n_tasks,
                size=self.num_tasks_sample,
                replace=False,
            )
            for task_idx in task_indices:
                self.train_env.reset_task(task_idx)
                self.agent.clear_z()

                # 1) Prior rollout: z ~ N(0,I)
                self._collect_data(
                    task_idx,
                    self.num_steps_prior,
                    add_to_enc=True,
                    add_to_rl=False,
                    z_from_prior=True,
                )
                # 2) Infer posterior from encoder buffer
                self._infer_posterior_from_buffer(task_idx)

                # 3) Posterior rollout: z ~ q(z|c)
                self._collect_data(
                    task_idx,
                    self.num_steps_posterior,
                    add_to_enc=True,
                    add_to_rl=True,
                    z_from_prior=False,
                )
                # 4) Optional extra RL steps
                if self.num_extra_rl_steps_posterior > 0:
                    self._collect_data(
                        task_idx,
                        self.num_extra_rl_steps_posterior,
                        add_to_enc=False,
                        add_to_rl=True,
                        z_from_prior=False,
                    )

            # --- Network updates ---
            q1_losses, q2_losses, vf_losses, pi_losses, kl_losses = [], [], [], [], []
            for _ in range(self.num_train_steps_per_itr):
                indices = np.random.choice(
                    self.train_env.n_tasks, size=self.meta_batch, replace=True
                )
                losses = self._do_training(indices)
                if losses is not None:
                    q1_losses.append(losses[0])
                    q2_losses.append(losses[1])
                    vf_losses.append(losses[2])
                    pi_losses.append(losses[3])
                    kl_losses.append(losses[4])

            # --- Evaluation ---
            eval_stats = self._evaluate()
            mean_ret = np.mean(eval_stats["returns"])
            tir = np.mean(eval_stats["time_in_range"])

            if q1_losses:
                print(
                    f"Q1={np.mean(q1_losses):.3f}  "
                    f"Q2={np.mean(q2_losses):.3f}  "
                    f"V={np.mean(vf_losses):.3f}  "
                    f"π={np.mean(pi_losses):.3f}  "
                    f"KL={np.mean(kl_losses):.4f}  "
                    f"|| EvalRet={mean_ret:.2f}  TIR={tir:.1%}"
                )
            else:
                print(f"(no valid batches)  || EvalRet={mean_ret:.2f}  TIR={tir:.1%}")

            if self.save_dir and (itr + 1) % 10 == 0:
                self._save(itr + 1)

        print("\nTraining complete.")

    # ------------------------------------------------------------------
    # Data collection
    # ------------------------------------------------------------------

    def _collect_data(self, task_idx, num_samples, add_to_enc, add_to_rl, z_from_prior):
        """
        Roll out the agent in the current task environment.

        z_from_prior : if True, reset z to N(0,I) before collecting.
                       if False, use the current posterior z.
        """
        if z_from_prior:
            self.agent.clear_z()

        obs = self.train_env.reset()
        n = 0

        while n < num_samples:
            action = self.agent.get_action(obs)
            next_obs, reward, done, _ = self.train_env.step(action)

            if add_to_enc:
                self.enc_replay_buffer.add_sample(
                    task_idx, obs, action, reward, next_obs, float(done)
                )
            if add_to_rl:
                self.replay_buffer.add_sample(
                    task_idx, obs, action, reward, next_obs, float(done)
                )

            # Update online context and re-infer posterior at each step
            self.agent.update_context(obs, action, reward, next_obs)

            obs = next_obs
            n += 1

            if done:
                obs = self.train_env.reset()
                if not z_from_prior:
                    self._infer_posterior_from_buffer(task_idx)

    def _infer_posterior_from_buffer(self, task_idx):
        """Sample context from enc buffer and infer z posterior."""
        if self.enc_replay_buffer.num_steps_can_be_sampled(task_idx) < self.embedding_batch_size:
            return
        batch = self.enc_replay_buffer.random_batch(task_idx, self.embedding_batch_size)
        context = self._build_context_tensor(batch)  # [n, ctx_dim]
        self.agent.infer_posterior(context)

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def _do_training(self, indices):
        """
        Perform one PEARL meta-gradient update across a batch of tasks.

        Returns tuple of scalar loss values, or None if insufficient data.
        """
        # ---- Build context tensors for all tasks ----
        ctx_list = []
        for idx in indices:
            n_avail = self.enc_replay_buffer.num_steps_can_be_sampled(idx)
            if n_avail < self.embedding_mini_batch_size:
                ctx_list.append(
                    torch.zeros(
                        self.embedding_mini_batch_size,
                        self._context_dim,
                        device=self.device,
                    )
                )
            else:
                batch = self.enc_replay_buffer.random_batch(idx, self.embedding_mini_batch_size)
                ctx_list.append(self._build_context_tensor(batch))

        # context: [meta_batch, embedding_mini_batch_size, context_dim]
        context = torch.stack(ctx_list, dim=0)
        MB = len(indices)
        NS = self.embedding_mini_batch_size

        # ---- Infer z for all tasks (batched) ----
        ctx_flat = context.view(MB * NS, self._context_dim)
        params = self.agent.context_encoder(ctx_flat)            # [MB*NS, 2*LD]
        params = params.view(MB, NS, -1)                          # [MB, NS, 2*LD]

        LD = self._latent_dim
        if self.use_information_bottleneck:
            mu = params[:, :, :LD]                                # [MB, NS, LD]
            sigma_sq = F.softplus(params[:, :, LD:]) + 1e-8       # [MB, NS, LD]
            precision = 1.0 / sigma_sq
            z_var = 1.0 / (precision.sum(dim=1) + 1e-8)          # [MB, LD]
            z_mean = z_var * (precision * mu).sum(dim=1)          # [MB, LD]
            z = z_mean + torch.randn_like(z_mean) * z_var.sqrt()  # [MB, LD]
            # KL(q || N(0,I))
            kl = 0.5 * (z_mean.pow(2) + z_var - z_var.clamp(min=1e-8).log() - 1)
            kl_loss = kl.sum(dim=-1).mean()
        else:
            z = params[:, :, :LD].mean(dim=1)                     # [MB, LD]
            z_mean = z
            kl_loss = torch.tensor(0.0, device=self.device)

        # ---- Sample RL batches ----
        valid_indices = []
        rl_batches = []
        for i, idx in enumerate(indices):
            if self.replay_buffer.num_steps_can_be_sampled(idx) >= self.batch_size:
                valid_indices.append(i)
                rl_batches.append(self.replay_buffer.random_batch(idx, self.batch_size))

        if not valid_indices:
            return None

        # Select z for valid tasks only
        valid_mask = torch.tensor(valid_indices, dtype=torch.long, device=self.device)
        z_valid = z[valid_mask]            # [n_valid, LD]
        z_mean_valid = z_mean[valid_mask]  # for KL (already computed globally)

        # Recompute KL only over valid tasks if IB is on
        if self.use_information_bottleneck:
            z_var_valid = z_var[valid_mask]
            kl_valid = 0.5 * (
                z_mean_valid.pow(2) + z_var_valid
                - z_var_valid.clamp(min=1e-8).log() - 1
            ).sum(dim=-1).mean()
        else:
            kl_valid = kl_loss

        n_valid = len(valid_indices)
        BS = self.batch_size

        # Stack RL data: [n_valid * BS, dim]
        obs_all = torch.from_numpy(
            np.concatenate([b["observations"] for b in rl_batches])
        ).to(self.device)
        actions_all = torch.from_numpy(
            np.concatenate([b["actions"] for b in rl_batches])
        ).to(self.device)
        rewards_all = torch.from_numpy(
            np.concatenate([b["rewards"] for b in rl_batches])
        ).to(self.device)
        next_obs_all = torch.from_numpy(
            np.concatenate([b["next_observations"] for b in rl_batches])
        ).to(self.device)
        terminals_all = torch.from_numpy(
            np.concatenate([b["terminals"] for b in rl_batches])
        ).to(self.device)

        # Expand z to match RL batch: [n_valid, LD] → [n_valid * BS, LD]
        # z_valid has gradient (for context encoder update)
        z_exp = z_valid.unsqueeze(1).expand(-1, BS, -1).reshape(n_valid * BS, LD)

        # ---- Q-targets (no gradient through target network) ----
        z_detached = z_exp.detach()
        next_obs_z = torch.cat([next_obs_all, z_detached], dim=-1)
        with torch.no_grad():
            v_next = self.target_vf(next_obs_z)
            q_target = (
                self.reward_scale * rewards_all
                + (1.0 - terminals_all) * self.discount * v_next
            )

        # ---- Update Q1 + context encoder (joint, gradient flows through z_exp) ----
        qf1_pred = self.qf1(obs_all, actions_all, z_exp)
        qf1_loss = F.mse_loss(qf1_pred, q_target.detach())
        context_q1_loss = qf1_loss + self.kl_lambda * kl_valid

        self.qf1_optimizer.zero_grad()
        self.context_optimizer.zero_grad()
        context_q1_loss.backward(retain_graph=True)  # retain for Q2 (shares z graph)
        self.qf1_optimizer.step()
        self.context_optimizer.step()

        # ---- Update Q2 (z already detached after Q1 backward? No: retain_graph) ----
        # z_exp still alive because of retain_graph above
        qf2_pred = self.qf2(obs_all, actions_all, z_exp.detach())
        qf2_loss = F.mse_loss(qf2_pred, q_target.detach())

        self.qf2_optimizer.zero_grad()
        qf2_loss.backward()
        self.qf2_optimizer.step()

        # ---- Policy + V update (z fully detached from encoder graph) ----
        obs_z = torch.cat([obs_all, z_detached], dim=-1)
        new_actions, mean, log_std, log_pi, _ = self.agent.policy(
            obs_z, reparameterize=True, return_log_prob=True
        )

        # Q values for new actions (detach actions' effect on Q to stabilise)
        q1_pi = self.qf1(obs_all, new_actions, z_detached)
        q2_pi = self.qf2(obs_all, new_actions, z_detached)
        q_pi = torch.min(q1_pi, q2_pi)

        # ---- Update V ----
        vf_pred = self.vf(obs_z)
        # Target: E[Q - log_pi] (both detached so no policy gradient here)
        vf_target = (q_pi - log_pi).detach()
        vf_loss = F.mse_loss(vf_pred, vf_target)

        self.vf_optimizer.zero_grad()
        vf_loss.backward(retain_graph=True)  # retain: new_actions still used below
        self.vf_optimizer.step()

        # ---- Update policy ----
        policy_loss = (log_pi - q_pi).mean()
        mean_reg = self.policy_mean_reg_weight * mean.pow(2).mean()
        std_reg = self.policy_std_reg_weight * log_std.pow(2).mean()
        policy_loss = policy_loss + mean_reg + std_reg

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        # ---- Soft-update target V ----
        self._soft_update_target()

        return (
            qf1_loss.item(),
            qf2_loss.item(),
            vf_loss.item(),
            policy_loss.item(),
            kl_valid.item() if self.use_information_bottleneck else 0.0,
        )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate(self, num_episodes_per_task=1):
        """
        Evaluate on eval_env tasks with deterministic policy and updated z.

        Tracks episode return and time-in-range (TIR: glucose 70–180 mg/dL).
        """
        returns = []
        tirs = []

        for task_idx in range(self.eval_env.n_tasks):
            self.eval_env.reset_task(task_idx)
            self.agent.clear_z()

            for _ in range(num_episodes_per_task):
                obs = self.eval_env.reset()
                episode_return = 0.0
                in_range_steps = 0
                total_steps = 0

                for _ in range(self.max_path_length):
                    action = self.agent.get_action(obs, deterministic=True)
                    next_obs, reward, done, _ = self.eval_env.step(action)

                    episode_return += reward
                    # next_obs is normalised CGM / 400; unnormalise to mg/dL
                    cgm_mgdl = float(next_obs[0]) * 400.0
                    if 70.0 <= cgm_mgdl <= 180.0:
                        in_range_steps += 1
                    total_steps += 1

                    # Accumulate context so z improves during evaluation
                    self.agent.update_context(obs, action, reward, next_obs)
                    obs = next_obs
                    if done:
                        break

                returns.append(episode_return)
                tirs.append(in_range_steps / max(total_steps, 1))

        return {"returns": returns, "time_in_range": tirs}

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _build_context_tensor(self, batch):
        """Convert a replay-buffer batch dict to a context tensor."""
        obs = torch.from_numpy(batch["observations"]).to(self.device)
        actions = torch.from_numpy(batch["actions"]).to(self.device)
        rewards = torch.from_numpy(batch["rewards"]).to(self.device)

        if self.agent.use_next_obs_in_context:
            next_obs = torch.from_numpy(batch["next_observations"]).to(self.device)
            return torch.cat([obs, actions, rewards, next_obs], dim=-1)
        return torch.cat([obs, actions, rewards], dim=-1)

    def _soft_update_target(self):
        tau = self.soft_target_tau
        for p, tp in zip(self.vf.parameters(), self.target_vf.parameters()):
            tp.data.copy_(tau * p.data + (1 - tau) * tp.data)

    def _hard_update_target(self):
        for p, tp in zip(self.vf.parameters(), self.target_vf.parameters()):
            tp.data.copy_(p.data)

    def _save(self, itr):
        if self.save_dir is None:
            return
        os.makedirs(self.save_dir, exist_ok=True)
        torch.save(
            {
                "itr": itr,
                "context_encoder": self.agent.context_encoder.state_dict(),
                "policy": self.agent.policy.state_dict(),
                "qf1": self.qf1.state_dict(),
                "qf2": self.qf2.state_dict(),
                "vf": self.vf.state_dict(),
                "target_vf": self.target_vf.state_dict(),
            },
            os.path.join(self.save_dir, f"pearl_itr{itr}.pt"),
        )
        print(f"  Saved checkpoint → {self.save_dir}/pearl_itr{itr}.pt")

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.agent.context_encoder.load_state_dict(checkpoint["context_encoder"])
        self.agent.policy.load_state_dict(checkpoint["policy"])
        self.qf1.load_state_dict(checkpoint["qf1"])
        self.qf2.load_state_dict(checkpoint["qf2"])
        self.vf.load_state_dict(checkpoint["vf"])
        self.target_vf.load_state_dict(checkpoint["target_vf"])
        print(f"Loaded checkpoint from {path}")
