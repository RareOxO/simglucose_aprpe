"""
Asymmetric quadratic risk reward for glucose control.

r_t = -risk_coef * phi(G_t) - delta_g_coef * |ΔG_t| - action_coef * |a_t| - smooth_coef * |a_t - a_{t-1}|

phi(G_t): low-BG-penalized asymmetric quadratic risk function.
    phi(G) = low_coef  * (G - target)^2   if G < target   (hypoglycaemia, heavy penalty)
           = high_coef * (G - target)^2   if G >= target  (hyperglycaemia, lighter penalty)

All coefficients are configurable via the args object.
"""
import numpy as np


def asymmetric_risk(bg: float, target: float, low_coef: float, high_coef: float) -> float:
    """Low-BG-penalized asymmetric quadratic risk. low_coef > high_coef required."""
    deviation = bg - target
    if deviation < 0:
        return low_coef * (deviation ** 2)
    else:
        return high_coef * (deviation ** 2)


def compute_reward(bg: float, delta_bg: float, action: float, prev_action: float, args) -> tuple:
    """
    Compute reward for one timestep.

    Args:
        bg:          current blood glucose (mg/dL)
        delta_bg:    BG change from previous step (mg/dL)
        action:      current policy action (in [-1, 1])
        prev_action: previous policy action (in [-1, 1])
        args:        config namespace with reward coefficients

    Returns:
        (reward: float, components: dict)
    """
    # phi(G): asymmetric quadratic risk
    risk = asymmetric_risk(
        bg=bg,
        target=args.reward_target_bg,
        low_coef=args.reward_low_coef,
        high_coef=args.reward_high_coef,
    )
    # scale by reward_scale so that phi term is O(1) in typical BG range
    risk_scaled = risk * getattr(args, 'reward_scale', 1e-4)

    delta_g_penalty = abs(delta_bg)
    action_mag_penalty = abs(action)
    action_smooth_penalty = abs(action - prev_action)

    reward = (
        - args.reward_risk_coef   * risk_scaled
        - args.reward_delta_g_coef * delta_g_penalty
        - args.reward_action_coef  * action_mag_penalty
        - args.reward_smooth_coef  * action_smooth_penalty
    )

    components = {
        'risk_term':         -args.reward_risk_coef   * risk_scaled,
        'delta_g_term':      -args.reward_delta_g_coef * delta_g_penalty,
        'action_mag_term':   -args.reward_action_coef  * action_mag_penalty,
        'action_smooth_term': -args.reward_smooth_coef * action_smooth_penalty,
        'bg':                bg,
        'delta_bg':          delta_bg,
    }

    return float(reward), components
