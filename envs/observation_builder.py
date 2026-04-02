"""
Observation builder for the 52-dimensional state vector.

s_t = [
    G_{t-11:t}   (12)  — last 12 CGM values, normalized by cgm_norm
    ΔG_{t-11:t}  (12)  — last 12 CGM differences (G_t - G_{t-1}), normalized by delta_g_norm
    I_{t-23:t}   (24)  — last 24 insulin delivery values (U/h), normalized by insulin_norm
    IOB_t         (1)  — insulin on board, normalized by iob_norm
    sin(2πt/T)   (1)  — time-of-day encoding (T = steps_per_day)
    cos(2πt/T)   (1)  — time-of-day encoding
    a_{t-1}      (1)  — previous action in [-1, 1]
]

Total: 12 + 12 + 24 + 1 + 1 + 1 + 1 = 52 dimensions.

Padding rule: episodes start with insufficient history → zero-padding.
"""
import numpy as np
from collections import deque


class ObservationBuilder:
    """
    Maintains rolling history of CGM and insulin values and builds 52-D obs.

    Args:
        args: config namespace with state/normalization parameters
    """

    # Expected obs dimension
    OBS_DIM = 52

    def __init__(self, args):
        self.cgm_window = args.cgm_window          # 12
        self.insulin_window = args.insulin_window  # 24
        self.steps_per_day = args.steps_per_day    # 480
        self.cgm_norm = args.cgm_norm              # 300
        self.delta_g_norm = args.delta_g_norm      # 50
        self.insulin_norm = args.insulin_norm      # 30
        self.iob_norm = args.iob_norm              # 30

        # rolling buffers (oldest at left, newest at right)
        self._cgm_buf = deque([0.0] * self.cgm_window, maxlen=self.cgm_window)
        self._ins_buf = deque([0.0] * self.insulin_window, maxlen=self.insulin_window)
        self._step = 0          # current env step (for time encoding)
        self._prev_action = 0.0  # a_{t-1}

    def reset(self):
        """Zero-pad all buffers on episode start."""
        self._cgm_buf = deque([0.0] * self.cgm_window, maxlen=self.cgm_window)
        self._ins_buf = deque([0.0] * self.insulin_window, maxlen=self.insulin_window)
        self._step = 0
        self._prev_action = 0.0

    def update(self, cgm: float, insulin_rate: float, iob: float,
               action: float) -> np.ndarray:
        """
        Append latest measurements and return the new 52-D observation.

        Args:
            cgm:          current CGM reading (mg/dL)
            insulin_rate: insulin delivered this step (U/h)
            iob:          current insulin-on-board (U/h equivalent)
            action:       policy action taken this step (in [-1, 1])

        Returns:
            obs: shape (52,) normalized observation
        """
        self._cgm_buf.append(cgm)
        self._ins_buf.append(insulin_rate)

        obs = self._build(iob=iob, action=action)
        self._prev_action = float(action)
        self._step += 1
        return obs

    def _build(self, iob: float, action: float) -> np.ndarray:
        """Build the 52-D feature vector."""
        cgm_arr = np.array(self._cgm_buf, dtype=np.float32)  # (12,)
        ins_arr = np.array(self._ins_buf, dtype=np.float32)  # (24,)

        # ΔG: diff of consecutive CGM values, oldest first
        # For step 0, diffs will be 0 (padding)
        delta_g = np.diff(cgm_arr, prepend=cgm_arr[0])  # (12,) same length
        # Note: prepend makes diff[0] = cgm[0] - cgm[0] = 0 (first element has no prev)

        # time-of-day encoding
        t = self._step % self.steps_per_day
        sin_t = np.sin(2.0 * np.pi * t / self.steps_per_day)
        cos_t = np.cos(2.0 * np.pi * t / self.steps_per_day)

        obs = np.concatenate([
            cgm_arr / self.cgm_norm,                   # [0:12]
            delta_g / self.delta_g_norm,               # [12:24]
            ins_arr / self.insulin_norm,               # [24:48]
            [float(iob) / self.iob_norm],              # [48]
            [sin_t],                                   # [49]
            [cos_t],                                   # [50]
            [float(action)],                           # [51]  a_{t-1}
        ]).astype(np.float32)

        assert obs.shape == (self.OBS_DIM,), f"Obs shape {obs.shape} != (52,)"
        return obs
