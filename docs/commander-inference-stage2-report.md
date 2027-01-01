# Commander inference replacement Stage 2 report (pre-registration)

- Date: 2027-01-01
- Work tree: `C:\code\TLMNN-par-a`, branch `exp/stage01-inference-stall`
- Baseline: candidate A (`run/commander_weights2.json`, SHA256
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`),
  kept untouched as the paired control.

## Pre-registered design (fixed before collecting Stage 2 results)

### 1. Inventory of the existing 109-feature `commander_nn2_v5` vector

Weapon-availability-related inputs already present:

- `mask_melee(1)`, `mask_ranged(2)`: role-level action masks. `mask_ranged`
  requires a usable bow/firearm with ammo plus at least one visible enemy; it
  does not say which weapon kind is usable nor whether a specific held weapon
  is in range / off cooldown.
- `weapon_melee(25)`, `weapon_normal(26)`, `weapon_beam(27)`,
  `weapon_spread(28)`, `weapon_area(29)`, `weapon_bow(30)`: only the held
  main-hand weapon category (one-hot), not inventory/arm-weapon availability.
- `beam_ammo_count(38)`, `normal_ammo_count(39)`: coarse ammo counts /128, no
  per-weapon-kind matching and no range/cooldown gate.
- `shield_held(35)`, `bandage_count(36)`, `food_count(37)`: consumable/equipment
  availability; `mask_heal(4)` combines missing HP and edible inventory.
- `target_dist(81)`, `nearest_enemy_dist(12)`, `enemy_count_alive(74)` and
  `targeted_by_enemy(75/76)`: range/visibility context but not combined into
  per-weapon usability.
- `damage_dealt_since_last_decision(97)`: raw per-decision damage, but there is
  no explicit consecutive zero-damage decision counter.

Missing: per-weapon-kind "usable right now" 0/1 flags covering equipment,
matching ammo, range and attack/fire cooldown, and the consecutive zero-damage
stagnation counter.

### 2. New schema `commander_nn2_v7` (117 features = v5 109 + 8 appended)

Appended feature names:

1. `avail_melee`
2. `avail_normal`
3. `avail_beam`
4. `avail_spread`
5. `avail_area`
6. `avail_bow`
7. `avail_ranged_any` (= OR of 2-6)
8. `stagnation_decisions_norm` (= min(consecutive zero-damage decisions, 10) / 10)

Flag definition (computed in `CommanderNn2Features.buildAvailabilityFeatures`):

- Weapon possession: scans main hand, off hand, arena arm weapon and maid
  inventory. Categories match the existing `heldWeaponCategory` mapping:
  melee (sword/axe/trident or ResurrectTF sword/edge/lance/blade), normal/beam/
  spread/area ResurrectTF firearms (`TfGunSupport.hasUsableAmmo` must be true),
  bow/crossbow (requires an arrow item in hands/inventory).
- Range gate: melee <= 4.5 blocks, normal firearm <= 24, beam <= 32,
  spread <= 16, area <= 24, bow <= 24 to the nearest living enemy.
- Cooldown gate: if the current active order is `engage`/`engage-ranged`,
  elapsed ticks since its issue tick must be >= the weapon's fire/attack
  interval (melee 12, bow 25, firearm `TfGunSupport.fireIntervalTicks`, e.g.
  railgun 780). Non-attack previous roles count as ready.
- `stagnation_decisions_norm`: per maid, reset on arena episode change, when no
  living enemy is present, or when damage dealt since the previous decision
  is positive; increments on each consecutive completed decision with zero
  damage dealt while a hostile is present.

### 3. Teacher data and training

- Teacher: candidate A's own successful episodes collected in one dedicated
  server session on `run/stage01_world`, `arena row tier1`, 40-tick greedy
  decisions, `commander_stall_breaker_enabled=true`.
- Candidate A behavior is unchanged during collection: the collection weights
  are candidate A's v5 weights expanded to v7 with zero weights on the 8
  appended rows (identical logits/actions); a `policy_data_log` path only adds
  a per-decision JSONL record (features, chosen role, destination offset).
- Only decisions belonging to episodes whose `result == "win"` in
  `run/commander_episodes.jsonl` are used for BC.
- Training starts from the expanded candidate A weights and fine-tunes the MLP
  on successful-episode decisions with three bootstrap seeds (1, 2, 3).
- Method A: input flags + stagnation only (no additional action mask).
- Method B: identical weights with `weapon_availability_mask=true`, which
  additionally prohibits `engage-ranged` when `avail_ranged_any == 0` and
  `engage` when `avail_melee == 0`.
- Method C (negative reward): pre-registered design only if time is short:
  subtract fixed penalty P from sequence reward for every decision whose chosen
  role required an unavailable weapon (`engage-ranged` with
  `avail_ranged_any == 0`, or `engage` with `avail_melee == 0`), only within
  the active sequence window and capped per sequence (P=0.25 per invalid
  decision, cap -1.0 per sequence). Small-scale offline confirmation counts
  such selections in candidate-A decision logs; no closed-loop RL tuning is
  performed in Stage 2.

### 4. Evaluation protocol and pre-registered gate

Identical to Stage 1: dedicated server, fresh z regions in `run/stage01_world`,
`arena row tier1` (33 faces), quota 15 completed episodes per face (495 per
policy), greedy, 40-tick decisions, 2000-tick duration cap, stalemate/over-cap
count as losses, `commander_stall_breaker_enabled=true` during evaluation.
Candidate A control is re-evaluated in the same server session.

Each seed is compared against the paired same-session control:

1. Normal-29 macro win rate >= control - 1.0 pt.
2. ftake2 wins >= 1/15 (de-zero).
3. `engage_melee` role-interval share <= 5.0% and within 3.0 pt of control.
4. Deaths <= control + 50 and 495/495 episode quota (all 33 faces x 15).
5. Adoption requires all three seeds of a method to pass all criteria.
   Method A is the primary comparison (a -> b priority); method B is evaluated
   only if the 3-hour budget allows. Otherwise it is reported as not run
   closed-loop, and no post-hoc micro-tuning/replacement seeds are performed.


## Feature implementation and teacher collection (results)

- Java implementation:
  `CommanderNn2Features.SCHEMA_V7` (`commander_nn2_v7`), 117 values,
  `buildAvailabilityFeatures`, `appendV7`, `NeuralCommander2` v7 schema
  dispatch, per-slot bounded zero-damage decision counter, optional
  `weapon_availability_mask`, and optional `policy_data_log`.
- Collection weights: `run/stage2_collect.json` (candidate A v5 weights with 8
  zero feature rows, identical logits/actions; `policy_data_log` only). Server
  log confirmed 66 `weights loaded ... schema=commander_nn2_v7 inputs=117`
  lines and no load failures.
- Teacher collection ran on a fresh `run/stage2_world` (server run heap raised
  from 1400m to 3072m in `build.gradle` because the fresh world spawn
  generation OOMed at 1400m; gameplay decisions unchanged), 300 s, 40-tick
  greedy decisions, arena row tier1, stall breaker enabled:
  - 563 completed arena episodes (459 win / 104 loss);
  - 12,769 total decision records, 10,673 joined to collected episodes;
  - 458/459 winning episodes had decision records; 8,727 decisions from winning
    episodes were used as BC teacher rows.
- Feature activity in the collected candidate-A log (10,673 joined decisions):
  - `avail_melee` mean 0.0456, `avail_normal` 0.3676,
    `avail_ranged_any` 0.3676;
  - `avail_beam`, `avail_spread`, `avail_area`, `avail_bow` were always 0
    because the tier-1 arena loadout only fields normal-class firearms
    (m16a1/m1911); these four flags are implemented but unverified as active
    inputs in this evaluation;
  - `stagnation_decisions_norm`: 606/10673 nonzero decisions, values 1-10 with
    205 decisions saturated at the 10+ bucket.
- Offline fine-tune (`tools/commander/train_stage2.py`, start from expanded
  candidate A weights, 12 epochs, lr 0.0005, batch 256, episode bootstrap per
  seed; success filtered):

| Seed | Teacher train rows | Held-out rows | Candidate-A base heldout role acc | Fine-tuned heldout role acc | Heldout destination mean/p95 blocks |
|---|---:|---:|---:|---:|---:|
| 1 | 8,719 | 3,113 | 85.19% | 97.59% | 3.06 / 9.26 |
| 2 | 8,573 | 3,162 | 83.40% | 97.44% | 3.15 / 8.78 |
| 3 | 8,784 | 3,201 | 84.94% | 97.53% | 3.08 / 9.93 |

  These are teacher-forced diagnostics on sampled successful-episode rows, not
  closed-loop performance. Base heldout role accuracy is below 100% because
  candidate A's role choice also uses masks and the stall-breaker engage
  bonus outside the bare network argmax; heldout `engage` samples (14-16 per
  seed) were all misclassified while the candidate-A rule path remains active
  in Java inference. Destination error includes the change in predicted role
  head.

### Method C offline small-scale confirmation

Pre-registered penalty P=0.25 per decision selecting `engage-ranged` while
`avail_ranged_any == 0` or `engage` while `avail_melee == 0`, capped -1.0 per
episode, applied only within the episode's active decisions:

- invalid decisions: 2,302 / 10,673 (21.6%): 2,259 `engage-ranged`, 43
  `engage`;
- affected episodes: 525 / 563 (458 wins, 67 losses), 351 hit the -1.0 cap;
- total episode penalty 458.5 vs total `rewardV1` 9,873.66 (4.64% of reward).

The dominant cause is candidate A choosing `engage-ranged` at >24-block or
cooldown-gated states (our flag is stricter than the existing ranged mask).
Because such a large fraction of winning-episode decisions would be penalized,
method C risks reproducing the previous reward-shaping collapse; it is left at
design/offline-confirmation only.


## Stage 2 closed-loop evaluation (method A, same-session control)

Evaluation ran 2027-01-01 15:27-16:37 on the dedicated server, world
`run/stage01_world` at new z regions 410000-413000 (one region per phase),
33 faces x 15 completed episodes per policy (495 per policy), greedy 40-tick
decisions, 2000-tick cap, stall breaker enabled. All four phases reached the
full quota (minimum per-face count 15, total 2203-2373 episodes recorded
because fast faces kept running until the slowest face reached 15; first 15
per face analyzed). Config was restored afterwards
(`commander_stall_breaker_enabled=false`, `level-name=world`).

| Policy | normal-29 macro | all-33 macro | tank-4 | ftake2 | ftake3 | engage_melee% | retreat% | deaths | deaths/ep | stalemate | timeout | completions | burst starts | burst aborts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control (candidate A) | 79.08% ?0.74 | 69.49% | 0.00% | 1/15 | 0/15 | 0.69% | 28.6% | 476 | 0.962 | 14 | 0 | 495/495 | 1049 | 340 |
| avail_s1 | 82.76% ?0.67 | 72.73% | 0.00% | **12/15** | 0/15 | 4.27% | 22.7% | 475 | 0.960 | 2 | 0 | 495/495 | 807 | 310 |
| avail_s2 | 80.46% ?0.72 | 70.71% | 0.00% | **12/15** | 0/15 | 4.38% | 24.8% | 494 | 0.998 | 1 | 1 | 495/495 | 791 | 316 |
| avail_s3 | 81.38% ?0.70 | 71.52% | 0.00% | **11/15** | 0/15 | 4.50% | 25.5% | 495 | 1.000 | 1 | 1 | 495/495 | 886 | 314 |

Paired comparisons against the same-session control:

| Seed | normal-29 diff (pt) | SE (pt) | z | p (two-sided) | 95% CI (pt) | ftake2 | engage diff | deaths diff | completions | Gate result |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| avail_s1 | +3.68 | 0.99 | +3.70 | 0.0002 | [+1.74, +5.62] | 12/15 | +3.58 pt | -1 | 495/495 | **FAIL (engage rate)** |
| avail_s2 | +1.38 | 1.03 | +1.34 | 0.1797 | [-0.64, +3.40] | 12/15 | +3.69 pt | +18 | 495/495 | **FAIL (engage rate)** |
| avail_s3 | +2.30 | 1.01 | +2.27 | 0.0234 | [+0.32, +4.28] | 11/15 | +3.81 pt | +19 | 495/495 | **FAIL (engage rate)** |

Gate criterion detail per seed:

- normal-29 >= control -1 pt: **pass** all three (actually +1.38 to +3.68 pt).
- ftake2 >= 1 win/15: **pass** all three (11-12/15 vs 1/15 control).
- engage_melee share <= 5.0% and within 3.0 pt of control: absolute <= 5.0%
  passes (4.27-4.50%), but all three exceed the pre-registered paired +3.0 pt
  band (control 0.69%, difference +3.58 to +3.81 pt) -> **fail** all three.
- deaths <= control + 50 and 495/495 completions: **pass** all three
  (-1, +18, +19 deaths; stalemates dropped 14 -> 1-2).
- all-three-seeds adoption rule: fail because every seed fails the engage-rate
  criterion.

Method B (`weapon_availability_mask=true`, three seeds trained and written as
`run/stage2_avail_mask_s1..s3.json`) was **not** run closed-loop: the 3-hour
budget allowed the complete 4-policy method-A session (control + 3 seeds) but
not another 3-seed session. Method C was limited to the offline confirmation
above.

## Verdict

**REJECT / do not adopt (pre-registered gate fail).** The availability flags
plus explicit stagnation counter produced a strong closed-loop signal:
normal-29 macro rose by +1.38 to +3.68 pt, ftake2 went from 1/15 to 11-12/15
for every seed, stalemates fell from 14 to 1-2, and deaths/completions stayed
within the pre-registered bounds. However, all three seeds failed the fixed
engage-rate proximity criterion (`engage_melee` role share 4.27-4.50% vs
control 0.69%, exceeding the allowed +3.0 pt band). Per the pre-registration,
this experiment is rejected as a whole with no post-hoc threshold adjustment,
re-seeding, or replacement runs; candidate A remains the production baseline
and its weights are unchanged.

## Diagnosis (no micro-tuning performed)

- The new inputs made the policy far more willing to choose `engage` (role
  interval share up ~6x, though still <5% absolute), reducing stalemates and
  greatly improving the rare ftake2 face. The model likely learned to emit
  `engage` directly from availability/stagnation features rather than relying
  only on the bounded stall-breaker burst.
- The gate failure is isolated to the pre-registered engage-rate proximity
  band, not to win rate, rare-face conversion, deaths, or completions.
- In the collection log, 4 of the 8 appended flags (`avail_beam`,
  `avail_spread`, `avail_area`, `avail_bow`) were constant zero because the
  tier-1 loadout only provides normal-class firearms; their trained weights
  received no positive signal in this run.

## Unverified scope

- Only the tier-1 arena protocol was evaluated (33 faces, 15 episodes/face,
  40-tick greedy decisions, 2000-tick cap, stall breaker true). Other loadouts,
  maps, arena modes, difficulties, and real survival play were not tested.
- `avail_beam`, `avail_spread`, `avail_area`, `avail_bow` were inactive in
  tier-1; their flag definitions compile and are implemented but were not
  exercised by live weapon classes in training or closed-loop evaluation.
- Method B closed-loop behavior (masking unavailable weapon roles) was not
  measured; only the weights and code path are prepared. Method C was not run
  closed-loop; only the pre-registered penalty magnitude was applied offline
  to the teacher log (4.64% of total episode rewardV1, 525/563 episodes
  affected), suggesting it would heavily perturb candidate A.
- The closed-loop evaluator used a role-interval `engage_melee` share from
  `commander_stats.json`/server logs, matching Stage 1; per-decision engage
  probabilities were not separately instrumented.
- The first attempted evaluation at z=500000 on a fresh `stage2_world` hit an
  unrelated stuck tank1 episode and was aborted; the reported results are from
  the complete same-protocol rerun on `stage01_world` at z=410000-413000.
  Setup issues before the valid collection (v6->v7 row-expansion typo and
  fresh-world OOM at 1400m heap) were fixed; no data from those attempts were
  used.

## Next steps

1. Keep candidate A as the default policy; do not deploy the Stage 2 seed
   weights. Candidate A's weights are untouched.
2. If this direction is continued, pre-register a new experiment that either
   (a) separates the stall-breaker engage policy from the learned availability
   policy so engage-rate proximity is measured at the decision level as well
   as interval level, or (b) includes an explicit pre-registered engage-rate
   constraint/calibration before looking at closed-loop results. Do not tune
   against this already-seen evaluation.
3. Collect a multi-loadout teacher log so beam/spread/area/bow availability
   flags receive live examples, and evaluate method B only with a full 3-seed
   quota inside its own budget.

## Artifacts

- Code: `src/main/java/com/bigmoon77/maidmind/commander/CommanderNn2Features.java`
  (schema v7 + availability flags), `NeuralCommander2.java` (v7 dispatch,
  stagnation counter, availability mask, policy decision log),
  `tools/commander/train_stage2.py`, `tools/commander/analyze_stage2_log.py`,
  `tools/commander/test_train_stage2.py`; `build.gradle` dedicated server run
  heap 1400m -> 3072m.
- Collection: `C:\AIWorkspace\stage2_collect.py`, `stage2_policy_log.jsonl`,
  `stage2_collect_meta.json`, `stage2_collect_driver.log`,
  `stage2_collect_server.log`, `run/stage2_collect.json`.
- Training: `run/stage2_avail_s1..s3.json`, `run/stage2_avail_mask_s1..s3.json`,
  `run/stage2_train_summary.json`, `C:\AIWorkspace\stage2_train.log`,
  `C:\AIWorkspace\stage2_c_result.json`.
- Evaluation/analysis: `C:\AIWorkspace\stage2_eval2_phases.json`,
  `stage2_eval2_arena_result.json`, `stage2_eval2_driver.log`,
  `stage2_eval2_commands.log`, `stage2_eval2_server.log`,
  `stage2_analyze.py`, `stage2_analyze_out.json`; earlier aborted attempt under
  `stage2_eval_*` at z=500000.
- Docs: this report and `docs/architecture.md` v7 section.
