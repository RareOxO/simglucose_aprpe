"""
Multi-task T1D environment wrapper for PEARL meta-RL.

Each "task" is one virtual patient from the simglucose patient pool.
The wrapper provides the interface expected by PEARLSoftActorCritic:

    env.n_tasks          → int
    env.obs_dim          → int  (= 1, normalised CGM)
    env.action_dim       → int  (= 1, tanh-scaled insulin)
    env.reset_task(idx)  → switch active patient
    env.reset()          → np.ndarray [obs_dim]
    env.step(action)     → (obs, reward, done, info)
                           action ∈ [-1, 1]  (tanh output from policy)

Observation normalisation
--------------------------
    obs = cgm / 400.0   →  roughly [0, 1]

Action convention
-----------------
    Policy outputs tanh action a ∈ (-1, 1).
    Real insulin = (a + 1) / 2 * max_basal   →  [0, max_basal] U/h

Reward function (ARLPE-style)
-------------------------------
    For each step the reward is based on proximity to the target
    glucose range [70, 180] mg/dL with optimum at 125 mg/dL:

        penalty_offset  = max(0, 70 - bg) + max(0, bg - 180)
        penalty_center  = |clamp(bg, 70, 180) - 125|
        reward          = 24 - penalty_offset - 0.2 * penalty_center

    This yields a maximum reward of ~13 (at bg=125) and strongly
    penalises hypoglycaemia (bg < 70).
"""

import numpy as np
from datetime import datetime

from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.actuator.pump import InsulinPump
from simglucose.simulation.env import T1DSimEnv as _CoreEnv
from simglucose.simulation.scenario_gen import RandomScenario
from simglucose.controller.base import Action


# ---------------------------------------------------------------------------
# Reward function
# ---------------------------------------------------------------------------

def pearl_reward(BG_last_hour):
    """
    ARLPE-style dense reward from the last CGM reading.

    BG_last_hour : list of CGM readings (mg/dL) — we use only the latest.
    Returns      : float reward
    """
    bg = float(BG_last_hour[-1])
    penalty_offset = max(0.0, 70.0 - bg) + max(0.0, bg - 180.0)
    bg_clamped = min(180.0, max(70.0, bg))
    penalty_center = abs(bg_clamped - 125.0)
    return 24.0 - penalty_offset - 0.2 * penalty_center


# ---------------------------------------------------------------------------
# Multi-task environment
# ---------------------------------------------------------------------------

class MultiTaskT1DEnv:
    """
    Multi-patient T1D simulation environment for PEARL meta-RL.

    Parameters
    ----------
    patient_names : list[str]
        e.g. ['adult#001', 'adult#002', ...]
    reward_fun : callable, optional
        Custom reward function f(BG_last_hour) → float.
        Defaults to pearl_reward.
    seed : int, optional
        Base random seed (per-task seeds are derived from this).
    """

    SENSOR_HARDWARE = "Dexcom"
    INSULIN_PUMP_HARDWARE = "Insulet"

    def __init__(self, patient_names, reward_fun=None, seed=None):
        self.patient_names = list(patient_names)
        self.n_tasks = len(patient_names)
        self.reward_fun = reward_fun if reward_fun is not None else pearl_reward

        self._seed = seed if seed is not None else 0
        self._rng = np.random.RandomState(self._seed)

        # Dimensions (fixed for all patients)
        self.obs_dim = 1      # normalised CGM
        self.action_dim = 1   # tanh-scaled insulin

        # Internal state
        self._current_task = 0
        self._core_env = None
        self._max_basal = 30.0   # Insulet pump default; updated on task reset

        # Create initial environment
        self.reset_task(0)

    # ------------------------------------------------------------------
    # Task management
    # ------------------------------------------------------------------

    def reset_task(self, task_idx):
        """Switch the environment to patient task `task_idx`."""
        assert 0 <= task_idx < self.n_tasks, (
            f"task_idx {task_idx} out of range [0, {self.n_tasks})"
        )
        self._current_task = task_idx
        self._build_core_env(self.patient_names[task_idx])

    def _build_core_env(self, patient_name):
        """Instantiate a fresh simglucose core environment for the given patient."""
        seed2 = int(self._rng.randint(0, 2**31))
        seed3 = int(self._rng.randint(0, 2**31))
        seed4 = int(self._rng.randint(0, 2**31))

        hour = self._rng.randint(0, 24)
        start_time = datetime(2018, 1, 1, hour, 0, 0)

        patient = T1DPatient.withName(patient_name, random_init_bg=True, seed=seed4)
        sensor  = CGMSensor.withName(self.SENSOR_HARDWARE, seed=seed2)
        pump    = InsulinPump.withName(self.INSULIN_PUMP_HARDWARE)
        scenario = RandomScenario(start_time=start_time, seed=seed3)

        self._core_env = _CoreEnv(patient, sensor, pump, scenario)
        self._max_basal = float(pump._params["max_basal"])

    # ------------------------------------------------------------------
    # Gym-style API
    # ------------------------------------------------------------------

    def reset(self):
        """
        Reset the current patient's simulation to its initial state.

        Returns
        -------
        obs : np.ndarray [obs_dim]  normalised CGM reading
        """
        # Rebuild the core env so the patient starts fresh with a new scenario
        self._build_core_env(self.patient_names[self._current_task])
        step = self._core_env.reset()
        return self._normalise_obs(step.observation.CGM)

    def step(self, action):
        """
        Advance the simulation by one CGM sample step (~3 min).

        Parameters
        ----------
        action : array-like, shape (1,) or scalar
            Tanh-scaled action in [-1, 1].  Converted to [0, max_basal] U/h.

        Returns
        -------
        obs    : np.ndarray [obs_dim]
        reward : float
        done   : bool
        info   : dict
        """
        action_float = float(np.clip(action, -1.0, 1.0).flat[0])
        basal = self._to_real_action(action_float)

        act = Action(basal=basal, bolus=0)
        step = self._core_env.step(act, reward_fun=self.reward_fun)

        obs    = self._normalise_obs(step.observation.CGM)
        reward = float(step.reward)
        done   = bool(step.done)
        info   = {
            "bg":          step.info.get("bg",   None),
            "cgm":         step.observation.CGM,
            "insulin":     step.info.get("meal", None),
            "patient_name": self.patient_names[self._current_task],
        }
        return obs, reward, done, info

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _normalise_obs(self, cgm):
        """Map CGM [mg/dL] → roughly [0, 1]."""
        return np.array([cgm / 400.0], dtype=np.float32)

    def _to_real_action(self, tanh_action):
        """Map tanh action ∈ [-1, 1] → basal insulin ∈ [0, max_basal]."""
        return float((tanh_action + 1.0) / 2.0 * self._max_basal)

    @property
    def current_patient_name(self):
        return self.patient_names[self._current_task]
