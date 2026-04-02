"""
simglucose environment wrapper for VariBAD.

Provides:
- 52-dimensional observation vector
- Continuous action space [-1, 1] (maps to basal rate via ActionAdapter)
- Asymmetric quadratic reward
- Task = patient_name (determines physiology)
"""
import sys
import numpy as np
from datetime import datetime

import gym
from gym import spaces

# simglucose imports
from simglucose.simulation.env import T1DSimEnv as _T1DSimEnv
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.actuator.pump import InsulinPump
from simglucose.simulation.scenario_gen import RandomScenario
from simglucose.controller.base import Action

from envs.observation_builder import ObservationBuilder
from envs.action_adapter import ActionAdapter
from envs.reward_fn import compute_reward
from envs.iob import IOBCalculator


SENSOR_HARDWARE = 'Dexcom'
INSULIN_PUMP_HARDWARE = 'Insulet'


class VariBADGlucoseEnv(gym.Env):
    """
    Single simglucose environment adapted for VariBAD meta-RL.

    Task: patient_name string (encodes physiology).
    Episode: 1 simulated day (episode_steps = steps_per_day).

    Observation (52-D):
        [G(12), ΔG(12), I(24), IOB(1), sin(1), cos(1), a_prev(1)]

    Action (1-D):
        a_t ∈ [-1, 1] (continuous); ActionAdapter maps to basal rate.

    Reward:
        -risk_coef*phi(G) - delta_g_coef*|ΔG| - action_coef*|a| - smooth_coef*|a-a_prev|
    """

    metadata = {'render.modes': ['human']}

    def __init__(self, args, patient_name: str = 'adolescent#001', seed: int = 0):
        super().__init__()
        self.args = args
        self.patient_name = patient_name
        self._seed = seed
        self._rng = np.random.RandomState(seed)

        # sub-components
        self._obs_builder = ObservationBuilder(args)
        self._action_adapter = ActionAdapter(
            action_delta=args.action_delta,
            max_basal=args.max_basal,
            init_basal=args.init_basal,
        )
        self._iob = IOBCalculator(
            dia_minutes=args.iob_dia_minutes,
            step_minutes=args.step_minutes,
        )

        # spaces (gym 0.9.4 compatible — no dtype kwarg)
        self.observation_space = spaces.Box(
            low=-5.0 * np.ones(args.state_dim, dtype=np.float32),
            high=5.0 * np.ones(args.state_dim, dtype=np.float32))
        self.action_space = spaces.Box(
            low=-1.0 * np.ones(args.action_dim, dtype=np.float32),
            high=1.0 * np.ones(args.action_dim, dtype=np.float32))

        # episode tracking
        self._step_count = 0
        self._max_steps = args.episode_steps
        self._prev_bg = 0.0
        self._prev_action = 0.0

        # simglucose core env (created on first reset)
        self._sim_env = None
        self._patient = None

    # ── task interface ──────────────────────────────────────────────────────

    def get_task(self):
        """Return task identifier (patient name as bytes for compatibility)."""
        return np.array([hash(self.patient_name) % (2**31)], dtype=np.float32)

    def set_task(self, patient_name: str):
        """Set a new task (patient). Takes effect on next reset()."""
        self.patient_name = patient_name

    # ── gym interface ───────────────────────────────────────────────────────

    def seed(self, seed=None):
        if seed is not None:
            self._seed = seed
            self._rng = np.random.RandomState(seed)
        return [self._seed]

    def reset(self):
        """Reset for a new episode with the current patient."""
        seed2 = int(self._rng.randint(0, 2**31))
        seed3 = int(self._rng.randint(0, 2**31))
        seed4 = int(self._rng.randint(0, 2**31))

        hour = self._rng.randint(0, 24)
        start_time = datetime(2018, 1, 1, hour, 0, 0)

        patient = T1DPatient.withName(self.patient_name, random_init_bg=True, seed=seed4)
        sensor = CGMSensor.withName(SENSOR_HARDWARE, seed=seed2)
        pump = InsulinPump.withName(INSULIN_PUMP_HARDWARE)
        scenario = RandomScenario(start_time=start_time, seed=seed3)

        self._sim_env = _T1DSimEnv(patient, sensor, pump, scenario)
        self._patient = patient

        # reset sub-components
        self._obs_builder.reset()
        self._action_adapter.reset()
        self._iob.reset()
        self._step_count = 0
        self._prev_action = 0.0

        # get initial CGM
        step_result = self._sim_env.reset()
        cgm = float(step_result.observation.CGM)
        self._prev_bg = cgm

        # build initial obs (no history yet → all zeros except current CGM)
        iob = self._iob.step(self._action_adapter.current_basal)
        obs = self._obs_builder.update(
            cgm=cgm,
            insulin_rate=self._action_adapter.current_basal,
            iob=iob,
            action=self._prev_action,
        )
        return obs

    def step(self, action: np.ndarray):
        """
        Args:
            action: np.ndarray of shape (1,), values in [-1, 1]

        Returns:
            obs (52,), reward (float), done (bool), info (dict)
        """
        a_float = float(np.clip(action[0], -1.0, 1.0))

        # map policy action to basal rate
        basal = self._action_adapter(a_float)

        # step simglucose
        act = Action(basal=basal, bolus=0)
        step_result = self._sim_env.step(act)

        cgm = float(step_result.observation.CGM)
        bg = float(step_result.info.get('bg', cgm))  # true BG if available
        done_env = bool(step_result.done)

        # update IOB
        iob = self._iob.step(basal)

        # compute reward
        delta_bg = cgm - self._prev_bg
        reward, components = compute_reward(
            bg=cgm,
            delta_bg=delta_bg,
            action=a_float,
            prev_action=self._prev_action,
            args=self.args,
        )

        # build new obs (a_t-1 is the *previous* action, stored before update)
        obs = self._obs_builder.update(
            cgm=cgm,
            insulin_rate=basal,
            iob=iob,
            action=self._prev_action,  # a_{t-1}
        )

        self._prev_bg = cgm
        self._prev_action = a_float
        self._step_count += 1

        done = done_env or (self._step_count >= self._max_steps)

        info = {
            'cgm': cgm,
            'bg': bg,
            'basal': basal,
            'action_policy': a_float,
            'iob': iob,
            **components,
        }

        return obs, reward, done, info

    def render(self, mode='human'):
        pass

    def close(self):
        pass
