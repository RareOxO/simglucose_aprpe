"""
Replay buffers for PEARL.

SimpleReplayBuffer  – circular buffer for a single task.
MultiTaskReplayBuffer – collection of per-task buffers supporting
                        task-indexed sampling.
"""

import numpy as np


class SimpleReplayBuffer:
    """Circular replay buffer for a single task."""

    def __init__(self, max_size, obs_dim, action_dim):
        self._max_size = int(max_size)
        self._obs = np.zeros((self._max_size, obs_dim), dtype=np.float32)
        self._next_obs = np.zeros((self._max_size, obs_dim), dtype=np.float32)
        self._actions = np.zeros((self._max_size, action_dim), dtype=np.float32)
        self._rewards = np.zeros((self._max_size, 1), dtype=np.float32)
        self._terminals = np.zeros((self._max_size, 1), dtype=np.float32)
        self._top = 0
        self._size = 0

    def add_sample(self, obs, action, reward, next_obs, terminal):
        self._obs[self._top] = obs
        self._next_obs[self._top] = next_obs
        self._actions[self._top] = action
        self._rewards[self._top] = reward
        self._terminals[self._top] = terminal
        self._top = (self._top + 1) % self._max_size
        self._size = min(self._size + 1, self._max_size)

    def add_path(self, path):
        for obs, action, reward, next_obs, terminal in zip(
            path["observations"],
            path["actions"],
            path["rewards"],
            path["next_observations"],
            path["terminals"],
        ):
            self.add_sample(obs, action, reward, next_obs, terminal)

    def random_batch(self, batch_size):
        indices = np.random.randint(0, self._size, size=batch_size)
        return dict(
            observations=self._obs[indices],
            actions=self._actions[indices],
            rewards=self._rewards[indices],
            next_observations=self._next_obs[indices],
            terminals=self._terminals[indices],
        )

    @property
    def size(self):
        return self._size

    def num_steps_can_be_sampled(self):
        return self._size


class MultiTaskReplayBuffer:
    """
    Collection of per-task replay buffers.

    Supports:
      - add_sample(task_idx, ...)   – add one transition to task buffer
      - add_path(task_idx, path)    – add a full trajectory
      - random_batch(task_idx, BS) – sample from one task
      - sample_batch_of_tasks(indices, BS) – stack batches across tasks
    """

    def __init__(self, max_size, obs_dim, action_dim, n_tasks):
        self.task_buffers = {
            i: SimpleReplayBuffer(max_size, obs_dim, action_dim)
            for i in range(n_tasks)
        }

    def add_sample(self, task_idx, obs, action, reward, next_obs, terminal):
        self.task_buffers[task_idx].add_sample(obs, action, reward, next_obs, terminal)

    def add_path(self, task_idx, path):
        self.task_buffers[task_idx].add_path(path)

    def add_paths(self, task_idx, paths):
        for path in paths:
            self.add_path(task_idx, path)

    def random_batch(self, task_idx, batch_size):
        return self.task_buffers[task_idx].random_batch(batch_size)

    def sample_batch_of_tasks(self, task_indices, batch_size):
        """
        Returns dict with arrays of shape [len(task_indices), batch_size, dim].
        """
        batches = [self.random_batch(idx, batch_size) for idx in task_indices]
        combined = {}
        for key in batches[0]:
            combined[key] = np.stack([b[key] for b in batches], axis=0)
        return combined

    def num_steps_can_be_sampled(self, task_idx):
        return self.task_buffers[task_idx].num_steps_can_be_sampled()
