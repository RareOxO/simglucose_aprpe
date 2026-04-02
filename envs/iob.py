"""
Insulin-On-Board (IOB) computation using simple exponential decay.

IOB decays with a half-life derived from the duration of insulin action (DIA).
This is a simplified model; replace with a more physiological model if needed.

Assumption:
    IOB(t) = sum_tau [ insulin(t - tau) * decay(tau) ]
    decay(tau) = exp(-tau / tau_decay) if tau <= DIA
               = 0 otherwise

tau_decay = DIA / ln(2) for exponential decay with half-life = DIA/2
(configurable via args.iob_dia_minutes)

Units: U/h (same as insulin delivery rate stored in history)
"""
import numpy as np


class IOBCalculator:
    """
    Maintains insulin history and computes IOB on demand.

    Args:
        dia_minutes: Duration of insulin action in minutes
        step_minutes: Simulator step size in minutes (e.g. 3 for Dexcom)
    """

    def __init__(self, dia_minutes: float = 240.0, step_minutes: float = 3.0):
        self.dia_minutes = dia_minutes
        self.step_minutes = step_minutes
        # Number of steps to look back (DIA / step_minutes)
        self.n_steps = int(np.ceil(dia_minutes / step_minutes))
        # Precompute decay weights: decay[k] = weight for insulin k steps ago
        # Exponential: decay(tau) = exp(-tau / tau_decay), tau_decay = DIA_steps / ln(2)*2
        # We use a simple triangular / trapezoidal approximation as well
        # Here: exponential with mean lifetime = DIA / 2 steps
        tau_decay = (dia_minutes / step_minutes) / 2.0  # half-DIA in steps
        lags = np.arange(self.n_steps, dtype=np.float64)  # 0, 1, ..., n_steps-1
        weights = np.exp(-lags / tau_decay)
        weights /= weights.sum()  # normalize so IOB is in [0, max_dose] units
        self._weights = weights  # shape: (n_steps,)

        # circular buffer for insulin history
        self._buf = np.zeros(self.n_steps, dtype=np.float64)
        self._head = 0  # points to slot for newest insert

    def reset(self):
        """Reset history to zero (call on episode start)."""
        self._buf[:] = 0.0
        self._head = 0

    def step(self, insulin_rate: float) -> float:
        """
        Record one step of insulin delivery and return current IOB.

        Args:
            insulin_rate: insulin delivered this step (U/h)

        Returns:
            iob: current insulin on board (U/h equivalent)
        """
        self._buf[self._head] = insulin_rate
        self._head = (self._head + 1) % self.n_steps

        # Compute IOB = weighted sum of history (newest first)
        # _head now points to the oldest slot; we want newest-first order
        iob = 0.0
        for k in range(self.n_steps):
            idx = (self._head - 1 - k) % self.n_steps
            iob += self._weights[k] * self._buf[idx]
        return float(iob)

    def get_history(self, n: int) -> np.ndarray:
        """
        Return the last n insulin values (newest last, i.e. oldest at index 0).

        Args:
            n: number of steps to retrieve (must be <= n_steps)

        Returns:
            shape (n,) array of insulin rates, oldest first
        """
        assert n <= self.n_steps, f"Requested {n} steps but only {self.n_steps} stored"
        result = np.empty(n, dtype=np.float64)
        for k in range(n):
            # k=0 → oldest of the n most recent; k=n-1 → most recent
            idx = (self._head - n + k) % self.n_steps
            result[k] = self._buf[idx]
        return result
