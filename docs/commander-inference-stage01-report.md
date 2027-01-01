# Commander inference replacement Stage 0 + Stage 1 report

- Date: 2027-01-01
- Work tree: `C:\code\TLMNN-par-a` (dedicated branch `exp/stage01-inference-stall`)
- Baseline import: candidate A stall-break implementation from
  `C:\code\TLMNN-par-b` commit `9765d29` on the `exp/stage01-inference-stall`
  branch (commit `5cc2ff5`). No push/merge/delete was performed.

## Stage 0: startup verification (PASS)

### Result

Stage 0 passed on the par-a tree using the dedicated server in a fresh
`run/stage01_world` (the pre-existing `run/world` contains a 46 GB legacy
`combat_action_sequences_v8.jsonl` that blocks startup past the server
watchdog while `enable_unified_combat_policy=true`; the original world data
was not modified).

- Candidate A weights: `run/commander_weights2.json`, SHA256
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`,
  identical to `run/domain_tweak_a_s101.json` and to
  `tools/commander/commander_weights2_stall_break_a_s101.json`.
- `execute positioned 0 -60 200000 run maidmind commander arena row tier1`
  built all 33 arenas (`count=33`).
- `maidmind commander auto nn2 40 commander_weights2.json` enabled NN2 with
  interval 40 and returned `enabled=true`.
- Server log contained 33 `[NeuralCommander2] weights loaded` lines (one per
  arena) with
  `schema=commander_nn2_v5 ... stallBreakEngage=true stallMode=zero_damage_while_ranged stallStagnation=2 stallBurst=5 stallCooldown=6 stallEpisodeCap=15`.
- In the 25 s observation window candidate A logged 35
  `[NeuralCommander2] stallBreak burst start ... mode=zero_damage_while_ranged`
  events, together with normal `burst end` / `burst abort` transitions.
- No `weights load failed`, `weights not found` or `NoSuchFileException`
  occurred.
- After stopping the server, `commander_stall_breaker_enabled = false` and
  `level-name=world` were restored and verified.

### Operator procedure (updated in `docs/commander_commands.md`)

1. Verify candidate A weights are installed at `run/commander_weights2.json`
   (or explicitly pass `commander_weights2_stall_break_a_s101.json`).
2. Set `commander_stall_breaker_enabled = true` and
   `commander_arena_loadout = "tier1"` in the dedicated world's
   `serverconfig/maidmind-server.toml`. For a commander-only verification, a
   fresh small world is recommended (and the unified policy loader may be
   temporarily disabled only for that isolated check).
3. Start with `JAVA_HOME=C:\code\jdk17` and
   `gradlew.bat runServer --offline`, then over RCON:
   - `execute positioned <x> -60 <z> run maidmind commander arena row tier1`
   - `maidmind commander auto nn2 40 commander_weights2.json`
4. Verify the log line `[NeuralCommander2] weights loaded: ... stallBreakEngage=true ...`
   and absence of weights-missing errors; wait for `stallBreak burst start`
   transitions; stop with `maidmind commander arena stop`, `save-all`, `stop`.
5. Restore the original server config and `server.properties`.

## Stage 1: learned stall detection (pre-registered)

The following gate was fixed **before** any Stage 1 evaluation results were
collected or inspected.

### Scope / design

Only candidate A's stagnation detection is replaced. The following remain
unchanged in `NeuralCommander2`:

- safety conditions: melee mask available, maid HP ratio >= 0.35, target
  distance <= 28, no maid HP drop, per-episode engage-decision cap (15) and
  remaining burst budget;
- burst persistence, burst abort reasons, cooldown (6 decisions) and the
  engage logit bonus (30.0);
- the base policy and all existing weights when no learned detector object is
  present (rule path bit-identical when `detector.type != "learned"`).

Input features are a 37-value subset of the existing 109-value
`commander_nn2_v5` observation vector, taken before the candidate-A
`zero_history_inputs` ablation:

`health_ratio(0), mask_melee(1), mask_ranged(2), current_ranged_exposure(6),
current_melee_threat(7), best_min_exposure(8), enemy_count(11),
nearest_enemy_dist(12), team_mean_health(17), weapon_melee(25),
weapon_normal(26), weapon_beam(27), weapon_spread(28), weapon_bow(30),
shield_held(35), bandage_count(36), food_count(37), beam_ammo_count(38),
normal_ammo_count(39), sprinting(61), order_role_engage(63),
order_role_engage_ranged(64), order_remaining_ticks(70),
time_since_damage(71), enemy_count_alive(74), targeted_by_enemy(75),
targeted_by_enemy_count(76), target_dist(81), prev_role_engage_ranged(86),
ticks_since_role_change(93), hp_delta_since_last_decision(96),
damage_dealt_since_last_decision(97), damage_taken_since_last_decision(98),
enemy_count_delta(99), previous_target_distance(100),
enemy_melee_damage(101), any_reachable_safe_cell(108)`.

### Teacher data construction

- Source: candidate A run (`run/commander_weights2.json` plus a
  `stall_break_engage.training_log` path and `feature_indices`) on the fresh
  `run/stage01_world`, `arena row tier1` at z=300000, 40-tick greedy decisions,
  `commander_stall_breaker_enabled=true`, 600 s collection.
- One JSONL sample is emitted per **trigger-check decision** (no active burst,
  cooldown == 0, hostile target present). `label=1` means candidate A's rule
  actually fired a burst (`safety_eligible && previous_role == engage-ranged
  && zero_damage_decision_streak >= 2`); `label=0` means it did not fire.
- Each sample stores the 37 selected feature values, `safety_eligible`,
  `previous_ranged`, `stagnation`, `hp_fraction`, `distance`, `target_hp`,
  `episode`.
- Training keeps only rows with `safety_eligible == true`, because safety is
  still enforced by Java. No hand-labelled success labels or closed-loop
  outcomes are used: the teacher is exactly candidate A fired / did-not-fire.
- Model: standardized logistic regression (L2=1.0) with 3 seeds (1, 2, 3);
  each seed uses a stratified bootstrap resample of positives and negatives.
  The decision threshold per seed is calibrated on the eligible teacher rows
  so the predicted positive rate equals the teacher positive rate, keeping
  the expected engage rate comparable to candidate A.

### Evaluation protocol

- Same fixed conditions as the Step 0 / domain-tweak evaluations: dedicated
  server, fresh `run/stage01_world` at new z regions, `arena row tier1`
  (33 enemy faces), 15 completed episodes per face (495 per policy, first 15
  used), greedy, 40-tick decisions, duration cap 2000 ticks; stalemate and
  over-cap episodes count as losses; `commander_stall_breaker_enabled=true`
  during evaluation and restored to false afterwards.
- Policies run sequentially in the same server session:
  - `control`: `commander_weights2.json` (candidate A re-evaluation);
  - `det_s1`, `det_s2`, `det_s3`: `stage01_stall_det_s1.json`,
    `stage01_stall_det_s2.json`, `stage01_stall_det_s3.json` (same base
    weights plus the seed's learned detector).
- Metrics: macro win rate over normal 29 faces (tank 4 excluded), all-33
  macro, ftake2 wins/15, `engage_melee` role-interval share from
  `commander_stats.json` deltas, total deaths, completions, stalemates/timeouts,
  and server-log stall burst start/end/abort counts. Note that the role
  share denominator is role-command intervals (not model decisions), matching
  the candidate-A figure of ~0.63-0.7%.

### Pre-registered gate

Each seed is compared against the paired `control` run from the same session:

1. **Normal-29**: learned normal-29 macro win rate >= control normal-29
   macro win rate - 1.0 pt.
2. **ftake2**: at least 1 win in 15 episodes.
3. **Engage rate**: `engage_melee` role share <= 5.0% and within 3.0 pt of
   the paired control engage share (candidate A ~0.7%).
4. **Deaths / completions**: total deaths <= control deaths + 50; all 495
   episodes completed (33 faces x 15).
5. **Adoption rule**: all three seeds must pass all criteria. If any seed
   fails, the learned detector is rejected as a whole; no repeated
   micro-tuning or replacement runs will be performed.

### Teacher dataset and offline fit

- Collection run: 600 s, 19092 trigger-check rows written to
  `C:\AIWorkspace\stage01_stall_teacher.jsonl`; the server log recorded 33
  `weights loaded` lines with `stallTrainingLog=...`, and config was
  restored to `commander_stall_breaker_enabled=false`.
- After filtering `safety_eligible == true`: 6468 rows (522 positive rule
  fires, 5946 negative decisions; positive rate 8.07%).
- Offline fit on all eligible teacher rows (threshold calibrated to the
  teacher positive rate; these are teacher-forced diagnostic numbers, not
  closed-loop performance):

| Seed | Predicted positive rate | Precision | Recall | TP / FP / FN | ROC AUC |
|---|---:|---:|---:|---:|---:|
| 1 | 8.07% | 76.25% | 76.25% | 398 / 124 / 124 | 0.9627 |
| 2 | 8.07% | 73.56% | 73.56% | 384 / 138 / 138 | 0.9613 |
| 3 | 8.07% | 75.29% | 75.29% | 393 / 129 / 129 | 0.9639 |

- Artifacts: `tools/commander/train_stall_detector.py`,
  `run/stage01_stall_det_s1.json`, `_s2.json`, `_s3.json`,
  `run/stage01_stall_det_summary.json`.

### Stage 1 results

Evaluation ran 2027-01-01 11:20–12:42 on the same dedicated server and world
(`run/stage01_world`, z=400000..403000). All four phases reached the full
quota: 495/495 episodes each (33 faces x 15), minimum per-face count 15,
no missing faces. Configs were restored afterwards (`commander_stall_breaker_enabled=false`,
`level-name=world`).

| Policy | normal-29 macro | all-33 macro | tank-4 macro | ftake2 | ftake3 | engage_melee% | retreat% | deaths | deaths/ep | stalemate | timeout | completions | burst starts | burst aborts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control (candidate A) | 80.00% ±0.69 | 70.30% | 0.00% | 1/15 | 0/15 | 0.70% | 29.5% | 469 | 0.947 | 13 | 0 | 495/495 | 1097 | 322 |
| det_s1 (seed 1) | 79.31% ±0.62 | 69.70% | 0.00% | 0/15 | 0/15 | 0.65% | 29.1% | 479 | 0.968 | 15 | 0 | 495/495 | 1030 | 327 |
| det_s2 (seed 2) | 79.77% ±0.62 | 70.10% | 0.00% | 0/15 | 0/15 | 0.63% | 28.6% | 483 | 0.976 | 15 | 0 | 495/495 | 1006 | 329 |
| det_s3 (seed 3) | 79.77% ±0.70 | 70.10% | 0.00% | **1/15** | 0/15 | 0.69% | 29.6% | 482 | 0.974 | 14 | 0 | 495/495 | 1157 | 379 |

Paired comparisons against the same-session control:

| Seed | normal-29 diff (pt) | SE (pt) | z | p (two-sided) | 95% CI (pt) | ftake2 | engage diff | deaths diff | completions | Gate result |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| det_s1 | -0.69 | 0.92 | -0.75 | 0.455 | [-2.50, +1.12] | 0/15 | -0.05 pt | +10 | 495/495 | **FAIL (ftake2)** |
| det_s2 | -0.23 | 0.93 | -0.25 | 0.804 | [-2.05, +1.59] | 0/15 | -0.07 pt | +14 | 495/495 | **FAIL (ftake2)** |
| det_s3 | -0.23 | 0.98 | -0.23 | 0.814 | [-2.15, +1.69] | 1/15 | -0.01 pt | +13 | 495/495 | PASS |

- `det_s1`: normal29 within -1 pt, engage 0.65% (within 3 pt of control),
  deaths 479 <= 519, completions 495/495 — but ftake2 0/15 fails.
- `det_s2`: normal29 within -1 pt, engage 0.63% (within 3 pt), deaths
  483 <= 519, completions 495/495 — but ftake2 0/15 fails.
- `det_s3`: normal29 within -1 pt, ftake2 1/15, engage 0.69% (within 3 pt),
  deaths 482 <= 519, completions 495/495 — passes all criteria.

### Verdict

**REJECT (overall gate fail).** The pre-registered adoption rule required all
three seeds to pass every criterion. Seeds 1 and 2 passed the normal-29,
engage-rate, death and completion criteria but failed ftake2 with 0/15 wins;
therefore the learned stall detector is not adopted. Seed 3 alone passed.
Candidate A's rule path remains the default and is unchanged when no learned
detector is configured.

### Diagnosis (no micro-tuning performed)

- The learned detector reproduced candidate A's closed-loop scale closely:
  normal-29 macro within 0.7 pt, engage rate 0.63–0.69% vs 0.70%, deaths +10
  to +14 out of 495 episodes, all quotas complete, and similar numbers of
  burst starts/aborts. The failure is not a general policy collapse or an
  engage-rate blow-up.
- The failure is concentrated in `t_s_ftake2`, a rare-event arena where only
  1/15 candidate-A episodes ends with the second enemy killed. In control and
  `det_s3`, the single winning episode had `kills=2`, damage ~1240 and
  duration ~1550–1965 ticks. In `det_s1`/`det_s2` no ftake2 episode reached
  two kills (several stalled at 1 kill, others at 0), so the melee bursts did
  not convert the remaining enemy within the arena's stall/timeout limit.
- Offline, each seed matched the teacher positive rate but had only
  ~74–76% precision/recall on candidate A's trigger at the calibrated
  threshold (i.e., roughly a quarter of true bursts missed and a comparable
  number of false triggers). Because the teacher is a single-step decision
  log and the 109-feature subset does not expose the explicit consecutive
  stagnation counter, timing differences of one decision or a missed/extra
  burst can change the rare ftake2 finish. Seed variation in this rare event
  (0/15, 0/15, 1/15) is consistent with that sensitivity rather than a
  reliable improvement.
- Per the pre-registration, no threshold re-tuning, extra seeds, or repeat
  evaluations were run after seeing this result.

### Unverified scope

- Only the tier-1 arena protocol was evaluated (33 fixed faces, 15 episodes
  per face, 40-tick greedy decisions, 2000-tick cap, arena stall-breaker
  config true). Other loadouts, maps, arena modes, difficulty settings, or
  real survival play were not tested.
- The teacher was collected from one 600 s candidate-A session in one world;
  longer or more diverse teacher collection was not tested.
- The learned detector is a linear logistic model on a fixed 37-feature
  subset; nonlinear models, additional existing features, or sequential
  history of stagnation were not tested.
- The `engage_melee` percentage is a role-interval share from
  `commander_stats.json`, matching the historical candidate-A report metric;
  per-decision force-engage rates were not separately instrumented.
- No independent held-out teacher session was used; offline precision/recall
  are on the teacher session itself (teacher-forced diagnostics, not
  closed-loop evidence).

### Next steps

1. Keep candidate A's rule-based stall detector in production; do not deploy
   the learned variants from this stage.
2. If the learned-detector line is continued, give the classifier an
   explicit bounded stagnation-age input (or use the previous two decision
   deltas) so it can reproduce candidate A's two-decision timing without
   learning it indirectly from ticks/damage history; pre-register a new
   evaluation before collecting results.
3. Consider evaluating on a larger set of independently collected teacher
   sessions and reporting rare-face wins with confidence intervals before
   making an adoption decision.

### Artifacts

- Code: `src/main/java/com/bigmoon77/maidmind/commander/NeuralCommander2.java`
  (optional learned detector parsing/path; rule default unchanged),
  `tools/commander/train_stall_detector.py`,
  `tools/commander/test_train_stall_detector.py`.
- Teacher data: `C:\AIWorkspace\stage01_stall_teacher.jsonl` (19092 rows).
- Trained detector weights: `run/stage01_stall_det_s1.json`, `_s2.json`,
  `_s3.json`, `run/stage01_stall_det_summary.json`.
- Evaluation scripts/logs/results:
  `C:\AIWorkspace\stage01_eval.py`, `stage01_eval_driver.log`,
  `stage01_eval_commands.log`, `stage01_eval_server.log`,
  `stage01_eval_phases.json`, `stage01_eval_arena_result.json`,
  `stage01_analyze.py`; Stage 0/collection logs under
  `C:\AIWorkspace\stage01_*`.
- Operator procedure documented in `docs/commander_commands.md`.

