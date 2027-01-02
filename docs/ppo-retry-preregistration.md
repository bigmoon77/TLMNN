# PPO gradient-sign fix retry experiment preregistration

- Date: 2027-01-02
- Branch: `experiment/ppo-retry` (from `experiment/entropy-regularization` `abb05ab`, which contains `main` `79d57d8` plus the PPO gradient-sign fix and entropy term)
- Purpose: retry NN2 commander PPO fine-tuning after the entropy experiment
  discovered and fixed the inverted role log-probability gradient sign.
  The role log-probability gradient is now
  `d log p_a / d logit = (onehot(a) - p) / T`.
- Control: Candidate A (`commander_weights2_stall_break_a_s101.json`, hash
  verified identical to `run/commander_weights2_candidate_a.json`), re-measured
  under the identical harness in the same session. Candidate A is only read
  and copied, never overwritten.
- Training data: one fresh 180 s stochastic rollout from Candidate A on the
  33-arena tier1 row (`auto nn2 40 <weights> 0 1.0 202`). The same rollout is
  used by every arm.
- Training: PPO with reward v1, GAE (gamma 0.99, lambda 0.95), clip 0.15,
  4 epochs, batch 256, lr 1e-4, value lr 3e-4, dest weight 0.5, behavior
  temperature 1.0, BC KL coefficient 0.01 toward Candidate A (dest weight 1.0),
  starting from Candidate A weights. Entropy coefficient beta is 0 (pure PPO
  after the gradient-sign fix), 0.05, and 0.10.
- Seeds: 1, 2, 3 per beta (three seeds per condition, nine trained candidates).
- Evaluation: greedy NN2 inference on the 33-arena tier1 row with the
  commander-layer stall breaker enabled; each arena contributes its first 15
  completed episodes (the Step 0 protocol). Metrics: normal-29 macro win rate,
  ftake2 wins/15, engage-rate share (`engage_melee + engage_ranged` intervals)
  from `commander_episodes.jsonl` and `commander_stats.json` deltas.
- Death logging: per-map maid death rate (deaths / 3 maid-episodes), episodes
  with any death, wipeout losses (0 maids alive), surviving losses, stalemates,
  timeouts, wins with/without deaths, average duration, and average damage
  taken/dealt are recorded from the episode rows for every evaluated arm,
  including the control. The episode schema does not record per-death damage
  source attribution, so causes are reported as these outcome/attrition
  categories plus the responsible enemy type (map).
- Gate (as specified): normal-29 macro win rate within 1 pt of the re-measured
  control, ftake2 escapes 0 wins (at least 1 win), engage rate at most control
  +3 pt, for every seed of a beta condition.
- Constraints: do not overwrite Candidate A; do not merge to main; do not
  delete existing artifacts; experiment branch push allowed; no web search;
  total run budget 4 hours; send completion signal `tlmnn-ppo-retry`.
