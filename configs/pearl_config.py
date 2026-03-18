"""
PEARL hyperparameter configuration for simglucose.

Patients
--------
Training  : adult#001 – adult#010   (10 tasks, UVa/Padova adult cohort)
Evaluation: adolescent#001 – adolescent#010  (held-out population)

This matches the ARLPE experimental design (train on one cohort, evaluate
zero-shot adaptation on an unseen cohort).

Network dimensions
------------------
  obs_dim      = 1   (normalised CGM: cgm / 400)
  action_dim   = 1   (tanh-squashed insulin ∈ (-1,1))
  context_dim  = obs_dim + action_dim + 1 = 3   (obs, action, reward)
  latent_dim   = 10  (task embedding dimensionality, same as ARLPE)
  net_size     = 300 (hidden layer width, same as ARLPE)

Episode length
--------------
  max_path_length = 480  (24 h × 60 min/h ÷ 3 min/step = 480 steps)
"""

# ---------------------------------------------------------------------------
# Patient task splits
# ---------------------------------------------------------------------------

TRAIN_PATIENT_NAMES = [f"adult#0{i:02d}" for i in range(1, 11)]       # 10 adults
EVAL_PATIENT_NAMES  = [f"adolescent#0{i:02d}" for i in range(1, 11)]  # 10 adolescents

# ---------------------------------------------------------------------------
# Network architecture
# ---------------------------------------------------------------------------

OBS_DIM     = 1
ACTION_DIM  = 1
CONTEXT_DIM = OBS_DIM + ACTION_DIM + 1   # obs + action + reward
LATENT_DIM  = 10
NET_SIZE    = 300

# ---------------------------------------------------------------------------
# Full configuration dict (mirrors ARLPE's default_config structure)
# ---------------------------------------------------------------------------

default_config = {
    # ------ task setup ------
    "train_patient_names": TRAIN_PATIENT_NAMES,
    "eval_patient_names":  EVAL_PATIENT_NAMES,
    "n_train_tasks": len(TRAIN_PATIENT_NAMES),
    "n_eval_tasks":  len(EVAL_PATIENT_NAMES),

    # ------ network ------
    "obs_dim":      OBS_DIM,
    "action_dim":   ACTION_DIM,
    "context_dim":  CONTEXT_DIM,
    "latent_size":  LATENT_DIM,
    "net_size":     NET_SIZE,

    # ------ algorithm ------
    "algo_params": {
        # Meta-training schedule
        "num_iterations":               50,
        "num_train_steps_per_itr":    1000,
        "num_initial_steps":           400,   # random warm-up steps per task
        "num_tasks_sample":              5,   # tasks sampled per iteration
        "num_steps_prior":             200,   # prior-rollout steps per task
        "num_steps_posterior":         200,   # posterior-rollout steps per task
        "num_extra_rl_steps_posterior":  0,

        # Batch sizes
        "batch_size":                   64,
        "embedding_batch_size":         64,
        "embedding_mini_batch_size":    64,
        "meta_batch":                   16,   # tasks per gradient step

        # Episode
        "max_path_length":             480,   # 24 h at 3-min sample time

        # SAC hyper-parameters
        "discount":           0.99,
        "soft_target_tau":    0.005,
        "policy_lr":          3e-4,
        "qf_lr":              3e-4,
        "vf_lr":              3e-4,
        "context_lr":         3e-4,
        "reward_scale":       5.0,

        # Information bottleneck
        "kl_lambda":                   0.1,
        "use_information_bottleneck":  True,
        "use_next_obs_in_context":     False,

        # Policy regularisation (prevents mean / std explosion)
        "policy_mean_reg_weight": 1e-3,
        "policy_std_reg_weight":  1e-3,
    },
}
