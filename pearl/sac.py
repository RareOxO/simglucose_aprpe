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

import csv
import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MATPLOTLIB = True
except ImportError:
    _HAS_MATPLOTLIB = False

from pearl.replay_buffer import MultiTaskReplayBuffer


class PEARLSoftActorCritic:
    """
    PEARL meta-RL trainer for multi-patient glucose control.

    Parameters
    ----------
    train_env : MultiTaskT1DEnv
    eval_env  : MultiTaskT1DEnv
    agent     : PEARLAgent
    qf1, qf2  : FlattenMlp  (double-Q)
    vf        : Mlp
    target_vf : Mlp          (EMA copy of vf)
    save_freq : int          Checkpoint every N iterations (default 50)
    eval_freq : int          Evaluate every N iterations (default 5)
    log_dir   : str | None   Where to write metrics CSV and training plots
                             (defaults to save_dir if None)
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
        # Episode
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
        # Logging / checkpointing
        device="cpu",
        save_dir=None,
        save_freq=50,
        eval_freq=5,
        log_dir=None,
    ):
        self.train_env = train_env
        self.eval_env  = eval_env
        self.agent     = agent
        self.qf1       = qf1
        self.qf2       = qf2
        self.vf        = vf
        self.target_vf = target_vf

        self.num_iterations               = num_iterations
        self.num_train_steps_per_itr      = num_train_steps_per_itr
        self.num_initial_steps            = num_initial_steps
        self.num_tasks_sample             = num_tasks_sample
        self.num_steps_prior              = num_steps_prior
        self.num_steps_posterior          = num_steps_posterior
        self.num_extra_rl_steps_posterior = num_extra_rl_steps_posterior

        self.batch_size               = batch_size
        self.embedding_batch_size     = embedding_batch_size
        self.embedding_mini_batch_size = embedding_mini_batch_size
        self.max_path_length          = max_path_length
        self.meta_batch               = meta_batch

        self.discount              = discount
        self.soft_target_tau       = soft_target_tau
        self.reward_scale          = reward_scale
        self.kl_lambda             = kl_lambda
        self.use_information_bottleneck = use_information_bottleneck
        self.policy_mean_reg_weight = policy_mean_reg_weight
        self.policy_std_reg_weight  = policy_std_reg_weight

        # device is stored as a torch.device for consistent .to() calls
        self.device   = torch.device(device) if isinstance(device, str) else device
        self.save_dir = save_dir
        self.save_freq = save_freq
        self.eval_freq = eval_freq
        self.log_dir  = log_dir or save_dir   # fallback to save_dir

        # Optimizers
        self.policy_optimizer  = optim.Adam(agent.policy.parameters(),            lr=policy_lr)
        self.qf1_optimizer     = optim.Adam(qf1.parameters(),                     lr=qf_lr)
        self.qf2_optimizer     = optim.Adam(qf2.parameters(),                     lr=qf_lr)
        self.vf_optimizer      = optim.Adam(vf.parameters(),                      lr=vf_lr)
        self.context_optimizer = optim.Adam(agent.context_encoder.parameters(),   lr=context_lr)

        # Replay buffers
        obs_dim    = train_env.obs_dim
        action_dim = train_env.action_dim
        n_train    = train_env.n_tasks

        self.replay_buffer = MultiTaskReplayBuffer(
            max_size=1_000_000, obs_dim=obs_dim, action_dim=action_dim, n_tasks=n_train,
        )
        self.enc_replay_buffer = MultiTaskReplayBuffer(
            max_size=1_000_000, obs_dim=obs_dim, action_dim=action_dim, n_tasks=n_train,
        )

        use_next = agent.use_next_obs_in_context
        self._context_dim = obs_dim + action_dim + 1 + (obs_dim if use_next else 0)
        self._latent_dim  = agent.context_encoder.output_size // 2

        # Metrics history  (one dict per iteration)
        self._metrics_history = []

        self._hard_update_target()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self):
        """Run the full meta-training loop."""
        dev_str = str(self.device)
        print("=== PEARL Meta-Training ===")
        print(f"Device         : {dev_str}")
        print(f"Training tasks : {self.train_env.n_tasks} patients")
        print(f"Eval tasks     : {self.eval_env.n_tasks} patients")
        print(f"Iterations     : {self.num_iterations}")
        print(f"Train steps/itr: {self.num_train_steps_per_itr}")
        print(f"Save freq      : every {self.save_freq} itr  →  {self.save_dir or 'disabled'}")
        print(f"Eval  freq     : every {self.eval_freq} itr")
        print(f"Log   dir      : {self.log_dir or 'disabled'}")
        print()

        # Prepare CSV logger
        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
            self._csv_path = os.path.join(self.log_dir, "metrics.csv")
            self._init_csv()
        else:
            self._csv_path = None

        # --- Initial data collection ---
        print("Collecting initial data...")
        for task_idx in range(self.train_env.n_tasks):
            self.train_env.reset_task(task_idx)
            self.agent.clear_z()
            self._collect_data(
                task_idx, self.num_initial_steps,
                add_to_enc=True, add_to_rl=True, z_from_prior=True,
            )
        print(f"  {self.num_initial_steps} steps per task collected.\n")

        # --- Meta-training iterations ---
        for itr in range(self.num_iterations):
            # ---- Data collection ----
            task_indices = np.random.choice(
                self.train_env.n_tasks, size=self.num_tasks_sample, replace=False,
            )
            for task_idx in task_indices:
                self.train_env.reset_task(task_idx)
                self.agent.clear_z()

                self._collect_data(task_idx, self.num_steps_prior,
                                   add_to_enc=True,  add_to_rl=False, z_from_prior=True)
                self._infer_posterior_from_buffer(task_idx)
                self._collect_data(task_idx, self.num_steps_posterior,
                                   add_to_enc=True,  add_to_rl=True,  z_from_prior=False)
                if self.num_extra_rl_steps_posterior > 0:
                    self._collect_data(task_idx, self.num_extra_rl_steps_posterior,
                                       add_to_enc=False, add_to_rl=True, z_from_prior=False)

            # ---- Network updates ----
            q1_l, q2_l, vf_l, pi_l, kl_l = [], [], [], [], []
            for _ in range(self.num_train_steps_per_itr):
                idx = np.random.choice(self.train_env.n_tasks, size=self.meta_batch, replace=True)
                losses = self._do_training(idx)
                if losses is not None:
                    q1_l.append(losses[0]); q2_l.append(losses[1])
                    vf_l.append(losses[2]); pi_l.append(losses[3])
                    kl_l.append(losses[4])

            # ---- Evaluation (every eval_freq iterations) ----
            eval_ret, eval_tir = float("nan"), float("nan")
            if (itr + 1) % self.eval_freq == 0:
                stats    = self._evaluate()
                eval_ret = float(np.mean(stats["returns"]))
                eval_tir = float(np.mean(stats["time_in_range"]))

            # ---- Console output ----
            header = f"[Iter {itr + 1:4d}/{self.num_iterations}]"
            if q1_l:
                loss_str = (
                    f"Q1={np.mean(q1_l):.3f}  Q2={np.mean(q2_l):.3f}  "
                    f"V={np.mean(vf_l):.3f}  π={np.mean(pi_l):.3f}  "
                    f"KL={np.mean(kl_l):.4f}"
                )
            else:
                loss_str = "(no valid batches)"

            eval_str = (
                f"EvalRet={eval_ret:.2f}  TIR={eval_tir:.1%}"
                if not np.isnan(eval_ret) else "eval skipped"
            )
            print(f"{header}  {loss_str}  ||  {eval_str}")

            # ---- Metrics logging ----
            row = dict(
                itr        = itr + 1,
                q1_loss    = float(np.mean(q1_l))  if q1_l else float("nan"),
                q2_loss    = float(np.mean(q2_l))  if q2_l else float("nan"),
                vf_loss    = float(np.mean(vf_l))  if vf_l else float("nan"),
                pi_loss    = float(np.mean(pi_l))  if pi_l else float("nan"),
                kl_loss    = float(np.mean(kl_l))  if kl_l else float("nan"),
                eval_return = eval_ret,
                eval_tir    = eval_tir,
            )
            self._metrics_history.append(row)
            if self._csv_path:
                self._append_csv(row)
            if self.log_dir and _HAS_MATPLOTLIB:
                self._save_training_plot()

            # ---- Checkpoint ----
            if self.save_dir and (itr + 1) % self.save_freq == 0:
                self._save(itr + 1)

        # Save final checkpoint (only if not already saved by save_freq)
        if self.save_dir and self.num_iterations % self.save_freq != 0:
            self._save(self.num_iterations)

        print("\nTraining complete.")

    # ------------------------------------------------------------------
    # Data collection
    # ------------------------------------------------------------------

    def _collect_data(self, task_idx, num_samples, add_to_enc, add_to_rl, z_from_prior):
        if z_from_prior:
            self.agent.clear_z()

        obs = self.train_env.reset()
        n = 0
        while n < num_samples:
            action                    = self.agent.get_action(obs)
            next_obs, reward, done, _ = self.train_env.step(action)

            if add_to_enc:
                self.enc_replay_buffer.add_sample(
                    task_idx, obs, action, reward, next_obs, float(done))
            if add_to_rl:
                self.replay_buffer.add_sample(
                    task_idx, obs, action, reward, next_obs, float(done))

            self.agent.update_context(obs, action, reward, next_obs)
            obs = next_obs
            n  += 1

            if done:
                obs = self.train_env.reset()
                if not z_from_prior:
                    self._infer_posterior_from_buffer(task_idx)

    def _infer_posterior_from_buffer(self, task_idx):
        if self.enc_replay_buffer.num_steps_can_be_sampled(task_idx) < self.embedding_batch_size:
            return
        batch   = self.enc_replay_buffer.random_batch(task_idx, self.embedding_batch_size)
        context = self._build_context_tensor(batch)
        self.agent.infer_posterior(context)

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def _do_training(self, indices):
        """
        One PEARL meta-gradient step.

        All numpy arrays from the replay buffer are converted to tensors on
        self.device via .to(self.device), matching the location of the
        neural networks.  No CPU/GPU mixing can occur.
        """
        # ---- Context tensors → device ----
        ctx_list = []
        for idx in indices:
            if self.enc_replay_buffer.num_steps_can_be_sampled(idx) < self.embedding_mini_batch_size:
                ctx_list.append(
                    torch.zeros(self.embedding_mini_batch_size, self._context_dim,
                                device=self.device)
                )
            else:
                batch = self.enc_replay_buffer.random_batch(idx, self.embedding_mini_batch_size)
                ctx_list.append(self._build_context_tensor(batch))  # already on self.device

        context  = torch.stack(ctx_list, dim=0)   # [MB, NS, ctx_dim]  on self.device
        MB, NS   = len(indices), self.embedding_mini_batch_size
        LD       = self._latent_dim

        # ---- Encode context → z distribution ----
        ctx_flat = context.view(MB * NS, self._context_dim)
        params   = self.agent.context_encoder(ctx_flat)   # [MB*NS, 2*LD]
        params   = params.view(MB, NS, -1)                # [MB, NS, 2*LD]

        if self.use_information_bottleneck:
            mu        = params[:, :, :LD]
            sigma_sq  = F.softplus(params[:, :, LD:]) + 1e-8
            precision = 1.0 / sigma_sq
            z_var     = 1.0 / (precision.sum(dim=1) + 1e-8)          # [MB, LD]
            z_mean    = z_var * (precision * mu).sum(dim=1)           # [MB, LD]
            z         = z_mean + torch.randn_like(z_mean) * z_var.sqrt()
            kl_loss   = 0.5 * (z_mean.pow(2) + z_var
                               - z_var.clamp(min=1e-8).log() - 1).sum(dim=-1).mean()
        else:
            z         = params[:, :, :LD].mean(dim=1)
            z_mean    = z
            kl_loss   = torch.tensor(0.0, device=self.device)

        # ---- RL batches ----
        valid_indices, rl_batches = [], []
        for i, idx in enumerate(indices):
            if self.replay_buffer.num_steps_can_be_sampled(idx) >= self.batch_size:
                valid_indices.append(i)
                rl_batches.append(self.replay_buffer.random_batch(idx, self.batch_size))

        if not valid_indices:
            return None

        vm        = torch.tensor(valid_indices, dtype=torch.long, device=self.device)
        z_valid   = z[vm]       # [n_valid, LD]  — still on self.device with gradient
        z_mv      = z_mean[vm]

        if self.use_information_bottleneck:
            z_vv    = z_var[vm]
            kl_valid = 0.5 * (z_mv.pow(2) + z_vv
                              - z_vv.clamp(min=1e-8).log() - 1).sum(dim=-1).mean()
        else:
            kl_valid = kl_loss

        BS, n_valid = self.batch_size, len(valid_indices)

        # Convert numpy replay data → float32 tensors on self.device
        def _t(key):
            return torch.from_numpy(
                np.concatenate([b[key] for b in rl_batches])
            ).to(self.device)

        obs_all      = _t("observations")
        actions_all  = _t("actions")
        rewards_all  = _t("rewards")
        next_obs_all = _t("next_observations")
        terminals_all= _t("terminals")

        # Expand z: [n_valid, LD] → [n_valid * BS, LD]
        z_exp      = z_valid.unsqueeze(1).expand(-1, BS, -1).reshape(n_valid * BS, LD)
        z_detached = z_exp.detach()

        # ---- Q-targets ----
        with torch.no_grad():
            v_next   = self.target_vf(torch.cat([next_obs_all, z_detached], dim=-1))
            q_target = (self.reward_scale * rewards_all
                        + (1.0 - terminals_all) * self.discount * v_next)

        # ---- Update Q1 + context encoder (joint) ----
        qf1_pred        = self.qf1(obs_all, actions_all, z_exp)
        qf1_loss        = F.mse_loss(qf1_pred, q_target.detach())
        context_q1_loss = qf1_loss + self.kl_lambda * kl_valid

        self.qf1_optimizer.zero_grad()
        self.context_optimizer.zero_grad()
        context_q1_loss.backward(retain_graph=True)
        self.qf1_optimizer.step()
        self.context_optimizer.step()

        # ---- Update Q2 ----
        qf2_pred = self.qf2(obs_all, actions_all, z_exp.detach())
        qf2_loss = F.mse_loss(qf2_pred, q_target.detach())

        self.qf2_optimizer.zero_grad()
        qf2_loss.backward()
        self.qf2_optimizer.step()

        # ---- Policy + V (fully detached z) ----
        obs_z       = torch.cat([obs_all, z_detached], dim=-1)
        new_actions, mean, log_std, log_pi, _ = self.agent.policy(
            obs_z, reparameterize=True, return_log_prob=True
        )
        q1_pi = self.qf1(obs_all, new_actions, z_detached)
        q2_pi = self.qf2(obs_all, new_actions, z_detached)
        q_pi  = torch.min(q1_pi, q2_pi)

        # V update
        vf_pred  = self.vf(obs_z)
        vf_loss  = F.mse_loss(vf_pred, (q_pi - log_pi).detach())
        self.vf_optimizer.zero_grad()
        vf_loss.backward(retain_graph=True)
        self.vf_optimizer.step()

        # Policy update
        policy_loss = (log_pi - q_pi).mean()
        policy_loss = (policy_loss
                       + self.policy_mean_reg_weight * mean.pow(2).mean()
                       + self.policy_std_reg_weight  * log_std.pow(2).mean())
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        self._soft_update_target()

        return (qf1_loss.item(), qf2_loss.item(), vf_loss.item(),
                policy_loss.item(),
                kl_valid.item() if self.use_information_bottleneck else 0.0)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate(self, num_episodes_per_task=1):
        """Evaluate on eval_env tasks — deterministic policy, context accumulated online."""
        returns, tirs = [], []
        for task_idx in range(self.eval_env.n_tasks):
            self.eval_env.reset_task(task_idx)
            self.agent.clear_z()
            for _ in range(num_episodes_per_task):
                obs           = self.eval_env.reset()
                ep_return     = 0.0
                in_range_steps = 0
                total_steps   = 0
                for _ in range(self.max_path_length):
                    action                    = self.agent.get_action(obs, deterministic=True)
                    next_obs, reward, done, _ = self.eval_env.step(action)
                    ep_return += reward
                    cgm_mgdl   = float(next_obs[0]) * 400.0
                    if 70.0 <= cgm_mgdl <= 180.0:
                        in_range_steps += 1
                    total_steps += 1
                    self.agent.update_context(obs, action, reward, next_obs)
                    obs = next_obs
                    if done:
                        break
                returns.append(ep_return)
                tirs.append(in_range_steps / max(total_steps, 1))
        return {"returns": returns, "time_in_range": tirs}

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------

    _CSV_FIELDS = ["itr", "q1_loss", "q2_loss", "vf_loss",
                   "pi_loss", "kl_loss", "eval_return", "eval_tir"]

    def _init_csv(self):
        """Write CSV header (overwrites existing file)."""
        with open(self._csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._CSV_FIELDS)
            writer.writeheader()

    def _append_csv(self, row):
        """Append one metrics row to the CSV."""
        with open(self._csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._CSV_FIELDS)
            writer.writerow({k: row.get(k, float("nan")) for k in self._CSV_FIELDS})

    def _save_training_plot(self):
        """Save a two-panel training curve figure to log_dir/training_curves.png."""
        if not _HAS_MATPLOTLIB or len(self._metrics_history) < 2:
            return

        hist     = self._metrics_history
        itrs     = [r["itr"]      for r in hist]
        q1_vals  = [r["q1_loss"]  for r in hist]
        q2_vals  = [r["q2_loss"]  for r in hist]
        vf_vals  = [r["vf_loss"]  for r in hist]
        pi_vals  = [r["pi_loss"]  for r in hist]
        kl_vals  = [r["kl_loss"]  for r in hist]
        ret_vals = [r["eval_return"] for r in hist]
        tir_vals = [r["eval_tir"]    for r in hist]

        fig, axes = plt.subplots(1, 2, figsize=(13, 4))

        # Left panel: training losses
        ax = axes[0]
        ax.plot(itrs, q1_vals,  label="Q1 loss",     linewidth=1.2)
        ax.plot(itrs, q2_vals,  label="Q2 loss",     linewidth=1.2)
        ax.plot(itrs, vf_vals,  label="V  loss",     linewidth=1.2)
        ax.plot(itrs, pi_vals,  label="π  loss",     linewidth=1.2)
        ax.plot(itrs, kl_vals,  label="KL loss",     linewidth=1.2, linestyle="--")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Loss")
        ax.set_title("Training Losses")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Right panel: evaluation metrics
        ax2 = axes[1]
        valid = [(i, r, t) for i, r, t in zip(itrs, ret_vals, tir_vals)
                 if not (np.isnan(r) or np.isnan(t))]
        if valid:
            ei, er, et = zip(*valid)
            color_ret = "tab:blue"
            color_tir = "tab:orange"
            ax2.plot(ei, er, color=color_ret, label="Eval Return", linewidth=1.5)
            ax2.set_ylabel("Episode Return", color=color_ret)
            ax2.tick_params(axis="y", labelcolor=color_ret)
            ax3 = ax2.twinx()
            ax3.plot(ei, [t * 100 for t in et], color=color_tir,
                     label="TIR (%)", linewidth=1.5, linestyle="--")
            ax3.set_ylabel("Time-in-Range (%)", color=color_tir)
            ax3.tick_params(axis="y", labelcolor=color_tir)
            ax2.set_title("Evaluation (held-out cohort)")
        ax2.set_xlabel("Iteration")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(self.log_dir, "training_curves.png")
        plt.savefig(plot_path, dpi=120)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def _build_context_tensor(self, batch):
        obs     = torch.from_numpy(batch["observations"]).to(self.device)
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
        path = os.path.join(self.save_dir, f"pearl_itr{itr}.pt")
        torch.save(
            dict(
                itr            = itr,
                context_encoder= self.agent.context_encoder.state_dict(),
                policy         = self.agent.policy.state_dict(),
                qf1            = self.qf1.state_dict(),
                qf2            = self.qf2.state_dict(),
                vf             = self.vf.state_dict(),
                target_vf      = self.target_vf.state_dict(),
            ),
            path,
        )
        print(f"  [ckpt] Saved → {path}")

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.agent.context_encoder.load_state_dict(ckpt["context_encoder"])
        self.agent.policy.load_state_dict(ckpt["policy"])
        self.qf1.load_state_dict(ckpt["qf1"])
        self.qf2.load_state_dict(ckpt["qf2"])
        self.vf.load_state_dict(ckpt["vf"])
        self.target_vf.load_state_dict(ckpt["target_vf"])
        print(f"Loaded checkpoint from {path}")
