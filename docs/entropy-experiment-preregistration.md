# Entropy regularization experiment preregistration

- Date: 2027-01-02
- Branch: `experiment/entropy-regularization` (from `main` `79d57d8`)
- Purpose: add an SAC-style entropy-maximization bonus to NN2 commander PPO
  training and sweep the entropy coefficient (temperature) to measure the
  engage-rate versus win-rate tradeoff.
- Control: Candidate A (`commander_weights2_stall_break_a_s101.json`, copied as
  `run/commander_weights2_candidate_a.json`) plus a same-pipeline PPO control
  with `entropy_coef = 0`. Stage4 Arm C checkpoints/logs are not present in
  this workspace snapshot, so they cannot be directly re-evaluated here; all
  comparisons are against Candidate A measured under the identical harness and
  the `entropy_coef = 0` control.
- Training data: one 180 s stochastic rollout from Candidate A on the 33-arena
  tier1 row (`auto nn2 40 <weights> 0 1.0 101`), same behavior policy for all
  arms. PPO uses reward v1, GAE (0.99/0.95), clip 0.15, 4 epochs, batch 256,
  lr 1e-4, value lr 3e-4, BC KL constraint toward Candidate A.
- Sweep: entropy coefficient beta in {0, 0.01, 0.03, 0.1, 0.3}; 3 seeds
  (1, 2, 3) per beta, starting from the same Candidate A weights.
- Evaluation: greedy NN2 inference on the 33-arena tier1 row with the
  commander-layer stall breaker enabled; each arena contributes its first 15
  completed episodes (the Step 0 protocol). Normal-29 macro win rate, ftake2
  wins/15, and engage-rate share (`engage_melee + engage_ranged` intervals)
  are computed from the arena episode log and `commander_stats.json` deltas.
- Gate (as specified): normal-29 macro win rate within 1 pt of control, ftake2
  escapes 0 wins, engage rate at most control +3 pt for every seed, at least 3
  seeds.
- Constraints: do not overwrite Candidate A; do not merge to main; do not
  delete existing artifacts; experiment branch push allowed; no web search;
  total run budget 4 hours; send completion signal `tlmnn-entropy`.
