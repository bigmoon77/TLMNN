# Hard-focus OG-PPO continuation preregistration

- Date: 2027-01-03
- Branch: `exp/hard-focus-c`, based on `exp/ogppo-c` commit `42c329b`.
- Purpose: continue the already-trained OG-PPO checkpoints with extra
  training weight on difficult faces, then measure whether the difficult-face
  win rate improves without losing general performance on the normal 29 faces.
- Committed before any continuation training or closed-loop evaluation data
  were observed.

## Fixed starting checkpoints and controls

The starting points are the three OG-PPO checkpoints produced by the previous
`exp/ogppo-c` experiment (each already includes the K=4 option head, zero-gated
low-rank corrections, adaptive cell refinement, Arm C engage penalty, and
reward v1):

| Seed | File | SHA256 |
|---|---|---|
| 1 | `run/ogppo_results/weights/ogppo_s1_trained.json` | `B2D12EAA30968A796A61A76A4C2D9A6AE7930D9C3803B5F2131C2FE1F8E06217` |
| 2 | `run/ogppo_results/weights/ogppo_s2_trained.json` | `25F25D14287D43D781CA1AD0228CF491E17EE28D612AAF6FC71F6670DD1590DC` |
| 3 | `run/ogppo_results/weights/ogppo_s3_trained.json` | `C06B55B60BE26F256E2FE01F1B3822DD20A44F0EB1142A461BCE0FFEC7F42EB4` |

The canonical clean trained weights are under `run/ogppo_results/weights/`;
the prior evaluation copy `run/ogppo_s1.json` adds only `policy_data_log` and
must not be used as a training input. These three checkpoints are also the
pre-continuation controls. Each seed is
continued independently from its own checkpoint; final artifacts are written
under new `hard_focus` names and never overwrite the starting files. Candidate
A (`run/commander_weights2_candidate_a.json`, SHA256
`F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`) is
read-only and must remain unchanged.

## Hard-focus training face allocation (only change besides round count)

All 0% faces (sky1-3, ftake3, ftank, fkinzhal, tank1, tank2) are excluded from
the focus training row; they are still measured in the full 33-face
evaluation. The hard-focus row contains 12 arenas (tier1 loadout, 2 enemies,
3 maids per arena), built from the `exp/ogppo-c` per-seed results:

- Primary faces (2 arenas each, 6 arenas total):
  `resurrecttf:t_s_fwada` (prior 3-seed mean 38.3% win, 77.2% maid deaths),
  `resurrecttf:t_s_f1` (56.7%, 62.8% deaths),
  `resurrecttf:t_s_ftake2` (75.0%, 30.0% deaths).
  `t_s_ftake2` is included despite sometimes having a high win rate because it
  is named in the brief and has high death/wipeout exposure.
- Secondary faces (1 arena each, 6 arenas total): the six non-primary,
  non-zero-win normal-29 faces with the highest prior 3-seed mean maid death
  rate: `resurrecttf:tm26a` (31.7% deaths, 95.0% wins),
  `resurrecttf:t_s_f2` (22.2%, 100%), `resurrecttf:tm26c` (13.3%, 100%),
  `resurrecttf:roflauncher` (11.1%, 98.3%), `resurrecttf:heli` (8.9%, 96.7%),
  `resurrecttf:t_s_ffloat` (7.8%, 100%).

Face/map IDs remain absent from model inputs and cluster features. The
training row is the only change to face allocation.

## Continuation procedure

Two rounds per seed (previous OG-PPO had one rollout/update round; this is 2x).
For seed `s` in {1,2,3}, round `r` in {1,2}:

1. Starting checkpoint is the pre-continuation seed checkpoint for round 1,
   and the round-1 output for round 2.
2. Collect a fresh 300 s stochastic rollout on the 12-arena hard-focus row with
   the checkpoint loaded as `<checkpoint>.json` and command
   `maidmind commander auto nn2 40 <weights> 0.0 1.0 <explorationSeed>`
   (role temperature 1.0, Gaussian destination sigma 0.15; checkpoint
   `option_epsilon=0.2`). Exploration seeds are 202 (round 1) and 203
   (round 2). Only the new append-only trajectory/episode line range from that
   rollout is used for its update.
3. PPO update with `tools/commander/train_ogppo_nn2.py` using the same
   settings as the previous OG-PPO run: reward v1 unchanged, adaptive cell
   refinement ON, availability-mask setting unchanged, epochs 12, batch 256,
   actor lr 5e-4, option-gate lr 5e-3, value lr 3e-4, clip 0.15, gamma 0.99,
   GAE lambda 0.95, dest_weight 1.0, dest_sigma 0.15, temperature 1.0,
   entropy beta 0.05, KL anchor coefficient 0.01 (destination/option weights
   1.0) toward the round's input checkpoint (same trainer reference semantics
   as the previous single-round run; pass `--bc-checkpoint` equal to that
   input), option load-balance coefficient 0.1, K=4 options, rank 2, 8 state
   clusters, option seed 0, cluster seed 0, PPO value-net seed `s`, and the
   metadata-derived stall engage bonus. No reward shaping, no mask/executor
   changes. The KL anchor target is the round-input checkpoint.

Final continued checkpoints are the round-2 outputs for each seed.

## Evaluation protocol and gate

- Same-session comparison of six conditions: pre-continuation controls
  `control_s1`, `control_s2`, `control_s3` (copies of the three starting
  checkpoints, only `policy_data_log` added) and continued checkpoints
  `after_s1`, `after_s2`, `after_s3`. Evaluation weight copies are new files.
- Two dedicated servers running the same source build and identical fresh
  copies of the clean desktop world, unrelated unified-policy worker disabled
  in both. Fresh z regions per condition. `arena row tier1` (all 33 faces),
  quota 15 completed episodes per face (495 per condition), first 15 per face
  analyzed, greedy NN2 inference, 40-tick decisions, 2000-tick cap,
  stalemate/over-cap counted as losses, `commander_stall_breaker_enabled=true`.
- Control reference for the gate is the mean of the three same-session
  pre-continuation control results. Matched-seed differences are also reported
  as diagnostics. Each continued seed must pass:
  1. normal-29 macro win rate >= control-mean normal-29 - 1.0 pt;
  2. `t_s_ftake2` wins >= 1/15;
  3. `engage_melee` role-interval share <= control-mean + 3.0 pt;
  4. 495/495 episodes completed and quota reached.
  All three seeds must pass every gate item.
- Mandatory reporting: hard-face win-rate changes and normal-face changes are
  reported separately; if hard faces improve while normal faces decline, the
  result is explicitly labelled overfitting. Per-face win rate, maid death
  rate, episode death rate, wipeout/surviving-loss/stalemate/timeout/win-with
  death factors, average duration/damage are recorded for all faces, with
  explicit before/after tables for `t_s_fwada`, `t_s_f1`, `t_s_ftake2` and the
  secondary hard-focus faces. The episode schema has no per-hit damage-source
  attribution, so death cause is recorded as the arena's responsible enemy
  type plus the outcome/attrition factor. The 0% faces are recorded only as
  secondary indicators, not as focus-training targets. Option coverage from
  evaluation decision logs is included as a diagnostic.
- Constraints: no `main` merge; experiment-branch push allowed over SSH; no
  web search/fetch; do not modify candidate A or overwrite existing artifacts;
  preserve prior worlds/checkpoints except newly created copies; restore
  runtime config and leave no Java processes; total budget 4 h. Completion
  signal: `tlmnn-hard-focus-c`.
