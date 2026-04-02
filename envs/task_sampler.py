"""
Task sampler for meta-RL with simglucose.

A 'task' is a (patient_name, random_seed) pair that determines:
- the virtual patient physiology
- the random meal/exercise scenario for the episode

The task_id is used for reproducible resampling; re-seeding the scenario
on each episode reset gives variation within the same patient.
"""
import numpy as np


class TaskSampler:
    """
    Samples tasks (patients) for meta-training.

    Args:
        patient_list: list of patient name strings
        rng_seed:     base random seed
    """

    def __init__(self, patient_list: list, rng_seed: int = 0):
        self.patient_list = list(patient_list)
        self.rng = np.random.RandomState(rng_seed)

    def sample(self) -> str:
        """Return a random patient name."""
        return self.rng.choice(self.patient_list)

    def sample_n(self, n: int) -> list:
        """Return n random patient names (with replacement)."""
        return [self.rng.choice(self.patient_list) for _ in range(n)]

    def __len__(self) -> int:
        return len(self.patient_list)
