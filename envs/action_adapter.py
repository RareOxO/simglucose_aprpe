"""
Action adapter: maps policy output in [-1, 1] to actual basal rate (U/h).

Policy outputs:  a_t ∈ [-1, 1]
Basal correction: u_t = clip(u_{t-1} + delta * a_t, 0, max_basal)

The adapter maintains the running basal state u_t.
The actual action fed to simglucose is u_t (U/h basal rate).
"""


class ActionAdapter:
    """
    Stateful action adapter for incremental basal control.

    Args:
        action_delta: scaling factor (U/h per unit policy action)
        max_basal:    maximum allowed basal rate (U/h)
        init_basal:   initial basal rate on episode reset (U/h)
    """

    def __init__(self, action_delta: float = 0.5, max_basal: float = 3.0,
                 init_basal: float = 0.5):
        self.action_delta = action_delta
        self.max_basal = max_basal
        self.init_basal = init_basal
        self._u = init_basal  # current basal rate

    def reset(self):
        """Reset to initial basal on episode start."""
        self._u = self.init_basal

    @property
    def current_basal(self) -> float:
        """Current basal rate (U/h)."""
        return self._u

    def __call__(self, action: float) -> float:
        """
        Convert policy action to basal rate.

        Args:
            action: policy output in [-1, 1]

        Returns:
            basal: clipped basal rate in [0, max_basal] (U/h)
        """
        self._u = float(
            min(max(self._u + self.action_delta * action, 0.0), self.max_basal)
        )
        return self._u
