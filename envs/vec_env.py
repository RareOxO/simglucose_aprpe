"""
Simple synchronous vectorized environment for VariBAD.
Runs num_processes environments sequentially (not truly parallel).
Provides the same interface as VariBAD's parallel_envs.make_vec_envs.
"""
import numpy as np
import torch

from envs.simglucose_varibad_env import VariBADGlucoseEnv
from envs.task_sampler import TaskSampler

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class SyncVecEnv:
    """
    Synchronous vectorized wrapper over N VariBADGlucoseEnv instances.
    Each env runs independently with its own patient (task).

    Interface mirrors VariBAD's VecPyTorch for drop-in compatibility.
    """

    def __init__(self, args, patient_list: list, num_processes: int, seed: int = 0):
        self.args = args
        self.num_processes = num_processes
        self._task_sampler = TaskSampler(patient_list, rng_seed=seed)

        # create envs with random patients
        self._envs = []
        self._patients = []
        for i in range(num_processes):
            patient = self._task_sampler.sample()
            env = VariBADGlucoseEnv(args, patient_name=patient, seed=seed + i)
            self._envs.append(env)
            self._patients.append(patient)

        # derive spaces from first env
        self.observation_space = self._envs[0].observation_space
        self.action_space = self._envs[0].action_space
        self._max_episode_steps = args.episode_steps

        # belief/task dims (not used in policy but needed by metalearner interface)
        self.belief_dim = 0
        self.task_dim = 0
        self.num_states = 0

    def reset(self):
        """Reset all envs with new randomly sampled patients."""
        obs_list = []
        for i, env in enumerate(self._envs):
            patient = self._task_sampler.sample()
            env.set_task(patient)
            self._patients[i] = patient
            obs_list.append(env.reset())
        obs = np.stack(obs_list, axis=0)  # [N × state_dim]
        return torch.from_numpy(obs).float().to(device)

    def reset_at(self, index: int):
        """Reset one environment and return its new obs."""
        patient = self._task_sampler.sample()
        self._envs[index].set_task(patient)
        self._patients[index] = patient
        obs = self._envs[index].reset()
        return torch.from_numpy(obs).float().to(device)

    def step(self, actions):
        """
        Step all environments.

        Args:
            actions: torch.Tensor [N × action_dim] (values in [-1, 1])

        Returns:
            next_obs: [N × state_dim]
            rewards:  [N × 1]
            dones:    [N × 1]
            infos:    list of N dicts
        """
        actions_np = actions.detach().cpu().numpy()  # [N × action_dim]

        obs_list, rew_list, done_list, infos = [], [], [], []
        for i, env in enumerate(self._envs):
            obs, rew, done, info = env.step(actions_np[i])
            obs_list.append(obs)
            rew_list.append([rew])
            done_list.append([float(done)])
            infos.append(info)

        obs = torch.from_numpy(np.stack(obs_list)).float().to(device)
        rew = torch.from_numpy(np.array(rew_list, dtype=np.float32)).to(device)
        done = torch.from_numpy(np.array(done_list, dtype=np.float32)).to(device)
        return obs, rew, done, infos

    def get_task(self):
        """Return task array (patient indices) — not used in policy, just for logging."""
        return np.array([hash(p) % (2**31) for p in self._patients], dtype=np.float32)

    def get_belief(self):
        return np.zeros((self.num_processes, max(self.belief_dim, 1)), dtype=np.float32)

    def close(self):
        for env in self._envs:
            env.close()


def make_vec_envs(args, patient_list: list, num_processes: int, seed: int = 0) -> SyncVecEnv:
    """Factory function matching VariBAD interface."""
    return SyncVecEnv(args=args, patient_list=patient_list,
                      num_processes=num_processes, seed=seed)
