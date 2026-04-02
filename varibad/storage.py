"""
Rollout storage for PPO (OnlineStorage) and VAE trajectory buffer (RolloutStorageVAE).
Adapted from: https://github.com/lmzintgraf/varibad
"""
import numpy as np
import torch
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ── VAE buffer ───────────────────────────────────────────────────────────────

class RolloutStorageVAE:
    """
    Circular buffer of full trajectories for VAE training.
    Each trajectory is a full episode (max_trajectory_len steps).

    Storage layout (axis 0 = time, axis 1 = trajectory index):
        prev_state: [max_traj_len × max_buffer_size × state_dim]
        next_state: [max_traj_len × max_buffer_size × state_dim]
        actions:    [max_traj_len × max_buffer_size × action_dim]
        rewards:    [max_traj_len × max_buffer_size × 1]
    """

    def __init__(self, num_processes: int, max_trajectory_len: int,
                 zero_pad: bool, max_num_rollouts: int,
                 state_dim: int, action_dim: int,
                 vae_buffer_add_thresh: float = 1.0, task_dim=None):

        self.obs_dim = state_dim
        self.action_dim = action_dim
        self.task_dim = task_dim
        self.vae_buffer_add_thresh = vae_buffer_add_thresh
        self.max_buffer_size = max_num_rollouts
        self.insert_idx = 0
        self.buffer_len = 0
        self.max_traj_len = max_trajectory_len
        self.zero_pad = zero_pad

        # permanent buffer (CPU)
        if self.max_buffer_size > 0:
            self.prev_state = torch.zeros((max_trajectory_len, max_num_rollouts, state_dim))
            self.next_state = torch.zeros((max_trajectory_len, max_num_rollouts, state_dim))
            self.actions = torch.zeros((max_trajectory_len, max_num_rollouts, action_dim))
            self.rewards = torch.zeros((max_trajectory_len, max_num_rollouts, 1))
            if task_dim is not None and task_dim > 0:
                self.tasks = torch.zeros((max_num_rollouts, task_dim))
            else:
                self.tasks = None
            self.trajectory_lens = [0] * max_num_rollouts

        # running buffer per process (GPU)
        self.num_processes = num_processes
        self.curr_timestep = torch.zeros(num_processes, dtype=torch.long)
        self.running_prev_state = torch.zeros((max_trajectory_len, num_processes, state_dim)).to(device)
        self.running_next_state = torch.zeros((max_trajectory_len, num_processes, state_dim)).to(device)
        self.running_rewards = torch.zeros((max_trajectory_len, num_processes, 1)).to(device)
        self.running_actions = torch.zeros((max_trajectory_len, num_processes, action_dim)).to(device)
        if task_dim is not None and task_dim > 0:
            self.running_tasks = torch.zeros((num_processes, task_dim)).to(device)
        else:
            self.running_tasks = None

    def get_running_batch(self):
        """Return (prev_state, next_state, actions, rewards, curr_timestep) for running episodes."""
        return (self.running_prev_state, self.running_next_state,
                self.running_actions, self.running_rewards, self.curr_timestep)

    def insert(self, prev_state, actions, next_state, rewards, done, task):
        """Insert a transition and flush to permanent buffer on episode end."""
        # fast path: all processes at same timestep
        if len(np.unique(self.curr_timestep.numpy())) == 1:
            t = self.curr_timestep[0].item()
            self.running_prev_state[t] = prev_state
            self.running_next_state[t] = next_state
            self.running_rewards[t] = rewards
            self.running_actions[t] = actions
            if self.running_tasks is not None and task is not None:
                self.running_tasks = task
            self.curr_timestep += 1
            already_inserted = True
        else:
            already_inserted = False

        if done.sum().item() == self.num_processes:
            self._flush_all()
            already_reset = True
        else:
            already_reset = False

        if (not already_inserted) or (not already_reset):
            for i in range(self.num_processes):
                if not already_inserted:
                    t = self.curr_timestep[i].item()
                    self.running_prev_state[t, i] = prev_state[i]
                    self.running_next_state[t, i] = next_state[i]
                    self.running_rewards[t, i] = rewards[i]
                    self.running_actions[t, i] = actions[i]
                    if self.running_tasks is not None and task is not None:
                        self.running_tasks[i] = task[i]
                    self.curr_timestep[i] += 1
                if not already_reset and done[i]:
                    self._flush_process(i)

    def _flush_all(self):
        """Flush all running trajectories to permanent buffer."""
        if self.max_buffer_size > 0 and np.random.random() < self.vae_buffer_add_thresh:
            n = self.num_processes
            end_idx = self.insert_idx + n
            if end_idx > self.max_buffer_size:
                self.buffer_len = self.insert_idx
                self.insert_idx = 0
                end_idx = n
            else:
                self.buffer_len = max(self.buffer_len, end_idx)
            self.prev_state[:, self.insert_idx:end_idx] = self.running_prev_state.cpu()
            self.next_state[:, self.insert_idx:end_idx] = self.running_next_state.cpu()
            self.actions[:, self.insert_idx:end_idx] = self.running_actions.cpu()
            self.rewards[:, self.insert_idx:end_idx] = self.running_rewards.cpu()
            if self.tasks is not None and self.running_tasks is not None:
                self.tasks[self.insert_idx:end_idx] = self.running_tasks.cpu()
            for i in range(n):
                self.trajectory_lens[self.insert_idx + i] = self.curr_timestep[i].item()
            self.insert_idx = end_idx % self.max_buffer_size
        self._reset_running()

    def _flush_process(self, i: int):
        """Flush trajectory of process i."""
        if self.max_buffer_size > 0 and np.random.random() < self.vae_buffer_add_thresh:
            if self.insert_idx + 1 > self.max_buffer_size:
                self.buffer_len = self.insert_idx
                self.insert_idx = 0
            else:
                self.buffer_len = max(self.buffer_len, self.insert_idx + 1)
            self.prev_state[:, self.insert_idx] = self.running_prev_state[:, i].cpu()
            self.next_state[:, self.insert_idx] = self.running_next_state[:, i].cpu()
            self.actions[:, self.insert_idx] = self.running_actions[:, i].cpu()
            self.rewards[:, self.insert_idx] = self.running_rewards[:, i].cpu()
            if self.tasks is not None and self.running_tasks is not None:
                self.tasks[self.insert_idx] = self.running_tasks[i].cpu()
            self.trajectory_lens[self.insert_idx] = self.curr_timestep[i].item()
            self.insert_idx += 1
        # clear running for this process
        self.running_prev_state[:, i] *= 0
        self.running_next_state[:, i] *= 0
        self.running_rewards[:, i] *= 0
        self.running_actions[:, i] *= 0
        if self.running_tasks is not None:
            self.running_tasks[i] *= 0
        self.curr_timestep[i] = 0

    def _reset_running(self):
        self.running_prev_state *= 0
        self.running_next_state *= 0
        self.running_rewards *= 0
        self.running_actions *= 0
        if self.running_tasks is not None:
            self.running_tasks *= 0
        self.curr_timestep *= 0

    def ready_for_update(self) -> bool:
        return self.buffer_len > 0

    def __len__(self) -> int:
        return self.buffer_len

    def get_batch(self, batchsize: int = 16, replace: bool = False):
        """Sample a batch of trajectories."""
        batchsize = min(self.buffer_len, batchsize)
        indices = np.random.choice(self.buffer_len, batchsize, replace=replace)
        traj_lens = np.array(self.trajectory_lens)[indices]
        prev_obs = self.prev_state[:, indices].to(device)
        next_obs = self.next_state[:, indices].to(device)
        actions = self.actions[:, indices].to(device)
        rewards = self.rewards[:, indices].to(device)
        tasks = self.tasks[indices].to(device) if self.tasks is not None else None
        return prev_obs, next_obs, actions, rewards, tasks, traj_lens


# ── PPO rollout storage ───────────────────────────────────────────────────────

class OnlineStorage:
    """
    On-policy rollout buffer for PPO.

    Stores num_steps transitions per process.
    Latents are stored as Python lists and stacked in before_update().

    Shape convention: [time × num_processes × dim]
    """

    def __init__(self, args, num_steps: int, num_processes: int,
                 state_dim: int, belief_dim: int, task_dim: int,
                 action_space, hidden_size: int, latent_dim: int,
                 normalise_rewards: bool = False):

        self.args = args
        self.state_dim = state_dim
        self.num_steps = num_steps
        self.num_processes = num_processes
        self.step = 0
        self.normalise_rewards = normalise_rewards

        # observations
        self.prev_state = torch.zeros(num_steps + 1, num_processes, state_dim).to(device)
        self.next_state = torch.zeros(num_steps, num_processes, state_dim).to(device)

        # latents (lists; will be stacked in before_update)
        self.latent_dim = latent_dim
        self.hidden_size = hidden_size
        self.latent_samples: list = []
        self.latent_mean: list = []
        self.latent_logvar: list = []
        self.hidden_states = torch.zeros(num_steps + 1, num_processes, hidden_size).to(device)

        # rewards
        self.rewards_raw = torch.zeros(num_steps, num_processes, 1).to(device)
        self.rewards_normalised = torch.zeros(num_steps, num_processes, 1).to(device)

        # episode flags
        self.done = torch.zeros(num_steps + 1, num_processes, 1).to(device)
        self.masks = torch.ones(num_steps + 1, num_processes, 1).to(device)
        self.bad_masks = torch.ones(num_steps + 1, num_processes, 1).to(device)

        # actions
        action_shape = action_space.shape[0]
        self.actions = torch.zeros(num_steps, num_processes, action_shape).to(device)
        self.action_log_probs = None

        # value & returns
        self.value_preds = torch.zeros(num_steps + 1, num_processes, 1).to(device)
        self.returns = torch.zeros(num_steps + 1, num_processes, 1).to(device)

        # belief / task not used
        self.beliefs = None
        self.tasks = None

    def insert(self, state, belief, task, actions, rewards_raw, rewards_normalised,
               value_preds, masks, bad_masks, done,
               hidden_states=None, latent_sample=None, latent_mean=None, latent_logvar=None):
        self.prev_state[self.step + 1].copy_(state)
        self.next_state[self.step].copy_(state)  # next_state == state after reset
        if latent_sample is not None:
            self.latent_samples.append(latent_sample.detach().clone())
            self.latent_mean.append(latent_mean.detach().clone())
            self.latent_logvar.append(latent_logvar.detach().clone())
            self.hidden_states[self.step + 1].copy_(hidden_states.detach())
        self.actions[self.step].copy_(actions.detach())
        self.rewards_raw[self.step].copy_(rewards_raw)
        self.rewards_normalised[self.step].copy_(rewards_normalised)
        if isinstance(value_preds, list):
            self.value_preds[self.step].copy_(value_preds[0].detach())
        else:
            self.value_preds[self.step].copy_(value_preds.detach())
        self.masks[self.step + 1].copy_(masks)
        self.bad_masks[self.step + 1].copy_(bad_masks)
        self.done[self.step + 1].copy_(done)
        self.step = (self.step + 1) % self.num_steps

    def after_update(self):
        self.prev_state[0].copy_(self.prev_state[-1])
        self.hidden_states[0].copy_(self.hidden_states[-1])
        self.done[0].copy_(self.done[-1])
        self.masks[0].copy_(self.masks[-1])
        self.bad_masks[0].copy_(self.bad_masks[-1])
        self.latent_samples = []
        self.latent_mean = []
        self.latent_logvar = []
        self.action_log_probs = None

    def compute_returns(self, next_value, use_gae: bool, gamma: float, tau: float,
                        use_proper_time_limits: bool = False):
        rewards = self.rewards_normalised.clone() if self.normalise_rewards else self.rewards_raw.clone()
        if use_proper_time_limits:
            if use_gae:
                self.value_preds[-1] = next_value
                gae = 0
                for step in reversed(range(rewards.size(0))):
                    delta = (rewards[step] + gamma * self.value_preds[step + 1] * self.masks[step + 1]
                             - self.value_preds[step])
                    gae = delta + gamma * tau * self.masks[step + 1] * gae
                    gae = gae * self.bad_masks[step + 1]
                    self.returns[step] = gae + self.value_preds[step]
            else:
                self.returns[-1] = next_value
                for step in reversed(range(rewards.size(0))):
                    self.returns[step] = (self.returns[step + 1] * gamma * self.masks[step + 1]
                                          + rewards[step]) * self.bad_masks[step + 1] + \
                                         (1 - self.bad_masks[step + 1]) * self.value_preds[step]
        else:
            if use_gae:
                self.value_preds[-1] = next_value
                gae = 0
                for step in reversed(range(rewards.size(0))):
                    delta = (rewards[step] + gamma * self.value_preds[step + 1] * self.masks[step + 1]
                             - self.value_preds[step])
                    gae = delta + gamma * tau * self.masks[step + 1] * gae
                    self.returns[step] = gae + self.value_preds[step]
            else:
                self.returns[-1] = next_value
                for step in reversed(range(rewards.size(0))):
                    self.returns[step] = self.returns[step + 1] * gamma * self.masks[step + 1] + rewards[step]

    def before_update(self, policy):
        """Compute old action log-probs for PPO ratio."""
        from varibad.policy import get_latent_for_policy
        latent = get_latent_for_policy(
            self.args,
            latent_sample=torch.stack(self.latent_samples[:-1]) if self.latent_samples else None,
            latent_mean=torch.stack(self.latent_mean[:-1]) if self.latent_mean else None,
            latent_logvar=torch.stack(self.latent_logvar[:-1]) if self.latent_logvar else None,
        )
        # latent: [num_steps × num_processes × latent_dim*2]
        # reshape for evaluate_actions: [num_steps*num_processes × ...]
        T, N = self.num_steps, self.num_processes
        state = self.prev_state[:-1].reshape(T * N, -1)
        lat = latent.reshape(T * N, -1) if latent is not None else None
        act = self.actions.reshape(T * N, -1)
        _, log_probs, _ = policy.evaluate_actions(state, lat, None, None, act)
        self.action_log_probs = log_probs.detach()

    def feed_forward_generator(self, advantages, num_mini_batch=None, mini_batch_size=None):
        """Yield mini-batches for PPO update."""
        T, N = self.num_steps, self.num_processes
        batch_size = T * N
        if mini_batch_size is None:
            assert batch_size >= num_mini_batch
            mini_batch_size = batch_size // num_mini_batch

        sampler = BatchSampler(SubsetRandomSampler(range(batch_size)), mini_batch_size, drop_last=True)
        for indices in sampler:
            state_b = self.prev_state[:-1].reshape(batch_size, -1)[indices]
            lat_s_b = torch.cat(self.latent_samples[:-1]).reshape(batch_size, -1)[indices]
            lat_m_b = torch.cat(self.latent_mean[:-1]).reshape(batch_size, -1)[indices]
            lat_lv_b = torch.cat(self.latent_logvar[:-1]).reshape(batch_size, -1)[indices]
            action_b = self.actions.reshape(batch_size, -1)[indices]
            value_b = self.value_preds[:-1].reshape(batch_size, 1)[indices]
            return_b = self.returns[:-1].reshape(batch_size, 1)[indices]
            old_lp_b = self.action_log_probs.reshape(batch_size, 1)[indices]
            adv_b = advantages.reshape(batch_size, 1)[indices] if advantages is not None else None
            yield (state_b, None, None,
                   action_b,
                   lat_s_b, lat_m_b, lat_lv_b,
                   value_b, return_b, old_lp_b, adv_b)
