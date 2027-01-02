# OG-PPO desktop experiment (C + cell refinement) preregistration

- Date: 2027-01-02 (committed before any OG-PPO closed-loop evaluation).
- Branch: `exp/ogppo-c`, based on `origin/exp/cell-refine` `2d575a0`
  (adaptive occlusion-boundary cell refinement plus the PPO entropy/sign-fix
  port).
- Desired initial policy: the desktop side of the three-party agreement,
  base C (per-seed additive post-bonus engage logit penalty) plus
  `adaptive_cell_refinement=true`. The MSI `run/cell_refine_c_s*.json`
  checkpoints were local untracked files and were not present in the git
  branch or on the desktop work tree. Per the assignment, the desktop
  reconstructs the documented Stage-2 method-A seed-1 recipe locally to obtain
  that fixed initial policy:
  - teacher: candidate A (`run/commander_weights2_candidate_a.json`, SHA256
    `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`,
    read-only) expanded to v7 with eight zero input rows, greedy 300 s rollout
    on the 33-arena tier1 row with `policy_data_log` recording winning-episode
    decisions;
  - Stage-2 BC: `train_stage2.py` seed 1, 12 epochs, lr 5e-4, batch 256,
    destination weight 5.0, starting from the expanded candidate A weights;
  - Arm C + refinement copy: `adaptive_cell_refinement=true`,
    `weapon_availability_mask=false`, `stall_break_engage.engage_logit_penalty
    = 3.25`, `engage_logit_scale` absent (= 1.0), schema v7 117 inputs.
  This reconstruction is recorded as a limitation; the control and all
  OG-PPO seeds use this exact same local checkpoint.
- Control: the constructed initial C+refinement checkpoint without OG-PPO
  learning, re-measured in the same evaluation window/session.

## OG-PPO specification implemented

- K = 4 option head selected at each NN2 decision (the NN2 sequence/order
  decision point). Option logits are `h @ W_option + b_option`.
- Low-rank (rank 2) option-conditioned corrections to the three existing
  output streams: role logits and the two destination-mean coordinates
  (role + destination x/z). Corrections are multiplied by a scalar gate
  initialized to exactly 0.0, so before training the option head leaves the
  existing checkpoint's numerical outputs unchanged. A unit test asserts
  bit-identical base vs option-corrected role logits and destination means at
  gate 0 (and reload parity).
- Rollout exploration: option policy is the 0.2-uniform mixture (epsilon
  0.2); role behavior is the temperature-1.0 masked softmax (role epsilon 0);
  destination is the clipped Gaussian mean with sigma 0.15 exploration noise.
  Every trajectory row logs the chosen option and option log-probability in
  addition to the conditional role log-probability and destination
  log-probability, and logs the full input feature vector. PPO uses the
  complete behavior log-probability (`option + role + destination`).
- Training: reward v1 unchanged, GAE gamma 0.99/lambda 0.95, clip 0.15,
  epochs 12, batch 256, actor lr 5e-4, option-gate lr 5e-3, value lr 3e-4,
  destination sigma 0.15, SAC-style entropy term beta = 0.05 on option and
  role distributions,
  KL anchor coefficient 0.01 toward the initial checkpoint (role,
  destination, and option distributions), option load-balancing penalty
  coefficient 0.1 (`KL(mean option probability || uniform)`), and stratified
  minibatching over 8 state clusters. State clusters use only observation
  summaries (health ratio, nearest-enemy distance, enemy count, current cover
  exposure, escape/movement availability proxy, recent damage taken); map/face
  IDs are never features or cluster inputs. Cluster labels, per-cluster option
  trials/usage, and option mutual information are reported.
- Seeds: 1, 2, 3 PPO seeds trained from one fresh stochastic rollout of the
  fixed initial checkpoint (180-300 s tier1, option exploration enabled).
  Same rollout for all seeds; no reward shaping, no mask/executor changes.
  Note (pre-evaluation amendment, no closed-loop evaluation data observed): an
  initial offline training pilot showed that lr 1e-4 / epochs 8 kept the zero
  gate at 0.007 with negligible head corrections. The training hyperparameters
  were therefore raised to epochs 12 / actor lr 5e-4 / gate lr 5e-3 for all
  three seeds before any closed-loop evaluation was started; all other
  pre-registered settings are unchanged.

## Evaluation protocol and gate

- Dedicated server(s) with the same source build and copied world state,
  `arena row tier1` (33 faces), fresh z regions, quota 15 completed episodes
  per face (495 per condition), first 15 per face analyzed, greedy NN2
  inference, 40-tick decisions, 2000-tick cap, stalemate/over-cap counted as
  losses, `commander_stall_breaker_enabled=true`, restored afterwards.
- Conditions: same-window control (C+refinement, no OG-PPO learning) and
  OG-PPO seeds 1, 2, 3 (all 495/495). Option coverage is computed from the
  evaluation decision logs using the checkpoint's saved state-cluster model.
- Gate (each OG-PPO seed vs same-window control; all seeds must pass):
  1. normal-29 macro win rate >= control - 1.0 pt;
  2. `ftake2` wins >= 1/15;
  3. `engage_melee` role-interval share <= control + 3.0 pt;
  4. 495/495 episodes completed.
- Mandatory diagnostics: per-map win rate, maid death rate, episode death
  rate, wipeout/surviving-loss/stalemate/timeout/win-with-death factors,
  average ticks/damage/kills especially for `t_s_fwada`, `t_s_f1`,
  `t_s_ftake2`; per-cluster option trials and usage rates; explicit note if
  one option dominates/collapses. Offline training metrics are kept separate
  from closed-loop performance.
- Constraints: do not modify candidate A weights (SHA256 verified before and
  after), do not overwrite v8 artifacts or existing result files, do not merge
  to main, experiment branch push allowed, no web search/fetch, restore config
  and leave no Java process, total budget 4 h, completion signal
  `tlmnn-ogppo-c`.
