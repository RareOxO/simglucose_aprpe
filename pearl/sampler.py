"""
Rollout sampler for PEARL.

Collects trajectories from a MultiTaskT1DEnv using a PEARLAgent.
Supports accumulating context online and re-inferring the posterior
at episode boundaries.
"""

import numpy as np


class InPlacePathSampler:
    """
    Collects transitions from an environment using a PEARL agent.

    The same environment object is reused in-place (no vectorization).

    Parameters
    ----------
    env : MultiTaskT1DEnv
        The (single-task) environment instance for the current task.
    agent : PEARLAgent
    max_path_length : int
        Maximum steps per episode.
    """

    def __init__(self, env, agent, max_path_length):
        self.env = env
        self.agent = agent
        self.max_path_length = max_path_length

    def obtain_samples(
        self,
        max_samples,
        deterministic=False,
        accum_context=True,
        resample_z_rate=1,
    ):
        """
        Collect up to max_samples transitions.

        Parameters
        ----------
        max_samples : int
            Stop after collecting this many transitions.
        deterministic : bool
            Use deterministic policy (no sampling noise).
        accum_context : bool
            Append each transition to the agent's online context buffer
            and re-infer z at episode boundaries.
        resample_z_rate : int
            Re-sample z every this many episodes (default 1 = every episode).

        Returns
        -------
        list of path dicts, each with keys:
            observations, actions, rewards, next_observations, terminals
        """
        paths = []
        n_steps_total = 0
        episode_idx = 0

        while n_steps_total < max_samples:
            obs = self.env.reset()
            if accum_context and episode_idx % resample_z_rate == 0:
                self.agent.infer_posterior_from_online_context()

            observations, actions, rewards, next_observations, terminals = (
                [], [], [], [], []
            )
            path_length = 0

            while path_length < self.max_path_length and n_steps_total < max_samples:
                action = self.agent.get_action(obs, deterministic=deterministic)
                next_obs, reward, done, info = self.env.step(action)

                observations.append(obs.copy())
                actions.append(action.copy())
                rewards.append(reward)
                next_observations.append(next_obs.copy())
                terminals.append(float(done))

                if accum_context:
                    self.agent.update_context(obs, action, reward, next_obs)

                obs = next_obs
                path_length += 1
                n_steps_total += 1

                if done:
                    break

            paths.append(
                dict(
                    observations=np.array(observations, dtype=np.float32),
                    actions=np.array(actions, dtype=np.float32),
                    rewards=np.array(rewards, dtype=np.float32).reshape(-1, 1),
                    next_observations=np.array(next_observations, dtype=np.float32),
                    terminals=np.array(terminals, dtype=np.float32).reshape(-1, 1),
                )
            )
            episode_idx += 1

        return paths
