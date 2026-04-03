"""
Configuration for PPO-based VariBAD on simglucose.

Key environment facts:
- Dexcom CGM sample_time = 3 min
- steps_per_day = 480 (24*60/3)
- Insulet pump max_basal = 30 U/h
- 30 patients: 10 adolescent, 10 adult, 10 child
"""
from argparse import Namespace


def get_config():
    args = Namespace()

    # ── environment ──────────────────────────────────────────────────────────
    args.env_name = 'simglucose_varibad'
    args.seed = 73
    args.deterministic_execution = False

    # patient splits
    args.train_patients = [
        'adolescent#001', 'adolescent#002', 'adolescent#003', 'adolescent#004',
        'adolescent#005', 'adolescent#006', 'adolescent#007',
        'adult#001', 'adult#002', 'adult#003', 'adult#004', 'adult#005',
        'adult#006', 'adult#007',
        'child#001', 'child#002', 'child#003', 'child#004', 'child#005',
        'child#006', 'child#007',
    ]
    args.val_patients = [
        'adolescent#008', 'adult#008', 'child#008',  # one unseen individual per cohort
    ]
    args.test_patients = [
        'adolescent#009', 'adolescent#010',
        'adult#009', 'adult#010',
        'child#009', 'child#010',
    ]

    # ── timestep info ─────────────────────────────────────────────────────────
    # Dexcom sample_time = 3 min → 480 steps per day
    args.step_minutes = 3.0
    args.steps_per_day = int(24 * 60 / args.step_minutes)  # 480
    args.episode_steps = args.steps_per_day  # 1 day = 1 episode

    # ── state dimensions ─────────────────────────────────────────────────────
    # s_t = [G_{t-11:t}(12), ΔG_{t-11:t}(12), I_{t-23:t}(24), IOB(1), sin(1), cos(1), a_{t-1}(1)]
    args.cgm_window = 12
    args.insulin_window = 24
    args.state_dim = 52  # 12+12+24+1+2+1

    # normalization constants for obs
    args.cgm_norm = 300.0     # divide CGM by this
    args.delta_g_norm = 50.0  # divide ΔG by this
    args.insulin_norm = 30.0  # divide insulin history by max_basal (pump max)
    args.iob_norm = 30.0      # divide IOB by max_basal

    # ── action ───────────────────────────────────────────────────────────────
    args.action_dim = 1
    # policy outputs a ∈ [-1,1]; u_t = clip(u_{t-1} + delta * a_t, 0, max_basal)
    args.action_delta = 0.1   # U/h per unit action (basal correction step size)
                              # 0.1: ~25 steps to reach max basal from init (75 min), more stable
    args.max_basal = 3.0      # safety clamp; pump max is 30 U/h
    args.init_basal = 0.5     # initial basal rate U/h

    # ── reward ───────────────────────────────────────────────────────────────
    # r_t = -risk_coef*phi(G) - delta_g_coef*|ΔG| - action_coef*|a| - smooth_coef*|a-a_prev|
    # phi(G): asymmetric quadratic risk (low BG penalized more)
    args.reward_target_bg = 110.0  # target glucose mg/dL
    args.reward_low_coef = 2.0     # low-BG penalty multiplier (> high_coef)
    args.reward_high_coef = 0.5    # high-BG penalty multiplier
    args.reward_risk_coef = 1.0
    args.reward_delta_g_coef = 0.01  # reduced from 0.1: at 0.1 delta_g penalty (-0.3/step)
                                     # dominated risk term (-0.135/step at BG=84), causing
                                     # stable hypoglycemia to be rationally preferred over
                                     # normoglycemia with fluctuations
    args.reward_action_coef = 0.01
    args.reward_smooth_coef = 0.05
    # scale reward to reasonable range
    args.reward_scale = 1e-4  # divide phi term to get reward O(1)

    # ── IOB (insulin-on-board) ────────────────────────────────────────────────
    # Simple exponential decay model: IOB accumulates insulin and decays
    # DIA = duration of insulin action (minutes)
    args.iob_dia_minutes = 240.0  # typical DIA = 4 hours

    # ── VariBAD VAE ──────────────────────────────────────────────────────────
    args.latent_dim = 16
    args.encoder_gru_hidden_size = 128
    args.encoder_layers_before_gru = []
    args.encoder_layers_after_gru = []
    args.action_embedding_size = 8
    args.state_embedding_size = 32
    args.reward_embedding_size = 8

    # decoder
    args.decode_reward = True
    args.decode_state = True   # state decoder: p(s_{t+1}|z,s_t,a_t), richer task signal than reward alone
    args.decode_task = False
    args.disable_decoder = False
    args.disable_kl_term = False
    args.disable_stochasticity_in_latent = False
    args.rew_loss_coeff = 1.0
    args.state_loss_coeff = 1.0  # equal weight; state has 49 task-relevant dims vs 1 for reward
    args.task_loss_coeff = 0.0
    args.kl_weight = 0.01  # reduced from 0.1: KL collapsed to ~0.005 within 10 iters (posterior collapse)
    args.vae_subsample_elbos = 32
    args.vae_subsample_decodes = 32
    args.vae_avg_elbo_terms = True
    args.vae_avg_reconstruction_terms = True
    args.split_batches_by_elbo = False
    args.split_batches_by_task = False
    args.decode_only_past = False
    args.rew_pred_type = 'deterministic'
    args.state_pred_type = 'deterministic'
    args.task_pred_type = 'task_description'
    args.multihead_for_reward = False
    args.input_prev_state = True
    args.input_action = True
    args.reward_decoder_layers = [64, 32]
    args.state_decoder_layers = [128, 64]  # larger: output is 52D vs 1D for reward decoder
    args.task_decoder_layers = [64, 32]
    args.encoder_max_grad_norm = 1.0
    args.decoder_max_grad_norm = 1.0
    args.lr_vae = 3e-4

    # VAE buffer
    args.size_vae_buffer = 500       # max trajectories in buffer (each = 480 steps)
    args.vae_buffer_add_thresh = 1.0  # always add to buffer
    args.num_vae_updates = 3          # VAE updates per PPO update
    args.vae_batch_num_trajs = 16     # trajectories per VAE update batch
    args.pretrain_len = 0             # pretrain iterations (VAE only, no PPO)
    args.num_vae_updates_per_pretrain = 5
    args.precollect_len = 0           # frames to collect before any updates
    args.tbptt_stepsize = None        # TBPTT chunk size (None = full sequence)

    # ── PPO ──────────────────────────────────────────────────────────────────
    args.policy = 'ppo'
    args.policy_num_steps = 480      # rollout length = 1 full day per update (matches episode)
    args.num_processes = 4           # parallel environments
    args.num_frames = 5_000_000      # total env frames
    args.policy_gamma = 0.99
    args.policy_tau = 0.95           # GAE lambda
    args.policy_use_gae = True
    args.use_proper_time_limits = False
    args.ppo_num_epochs = 5   # 8 caused excessive policy drift per rollout: std collapsed→NaN at iter 560
    args.ppo_num_minibatch = 4
    args.ppo_clip_param = 0.2   # standard PPO clip
    args.ppo_use_huberloss = False
    args.ppo_use_clipped_value_loss = False  # clipped VF with clip=0.2 can't track returns ~O(44); use plain MSE
    args.policy_value_loss_coef = 0.5
    args.policy_entropy_coef = 0.01  # 0.05 was too large: entropy term (0.075) dominated
                                      # a_loss (0.003~0.016), causing entropy to INCREASE
                                      # (policy becoming random). 0.01 matches run-2 which learned.
    args.policy_max_grad_norm = 0.5
    args.lr_policy = 3e-4     # standard Adam lr for PPO
    args.policy_eps = 1e-5
    args.policy_optimiser = 'adam'
    args.policy_anneal_lr = False
    args.rlloss_through_encoder = False
    args.norm_rew_for_policy = False  # disabled: std-only amplifies returns killing a_loss;
                                      # zero-mean causes instability; raw rewards work best here
    args.single_task_mode = False
    args.max_rollouts_per_task = 1  # episodes per task before switching

    # policy network
    args.policy_layers = [256, 256]
    args.policy_activation_function = 'tanh'
    args.policy_initialisation = 'normc'
    args.policy_init_std = 1.0
    args.pass_state_to_policy = True
    args.pass_latent_to_policy = True
    args.pass_belief_to_policy = False
    args.pass_task_to_policy = False
    args.norm_state_for_policy = False
    args.norm_latent_for_policy = False
    args.norm_belief_for_policy = False
    args.norm_task_for_policy = False
    args.policy_state_embedding_dim = None   # no extra embedding, raw state
    args.policy_latent_embedding_dim = None  # no extra embedding
    args.norm_actions_pre_sampling = False
    args.norm_actions_post_sampling = False  # don't squash (we handle in env)

    # unused dims (no belief/task oracle passed to policy)
    args.belief_dim = 0
    args.task_dim = 0
    args.num_states = 0

    # logging
    args.output_dir = 'outputs'
    args.exp_label = 'varibad_simglucose'
    args.log_interval = 10
    args.eval_interval = 50
    args.save_interval = 100
    args.eval_num_episodes = 5  # episodes per patient during eval

    return args
