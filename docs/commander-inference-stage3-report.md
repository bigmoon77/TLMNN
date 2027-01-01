# Commander inference Stage 3 report (engage-rate suppression adjustment)

- Date: 2027-01-01
- Work tree: `C:\code\TLMNN-par-a`, branch `exp/stage01-inference-stall`
- Baseline: candidate A (`run/commander_weights2.json`, SHA256
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`),
  kept untouched as the paired control.
- Predecessor: `docs/commander-inference-stage2-report.md`. Stage 2 method A
  improved normal-29 by +1.38..+3.68 pt and ftake2 to 11-12/15, but all three
  seeds failed the engage-rate proximity gate (4.27-4.50% vs control 0.69%,
  allowed +3.0 pt band) and was rejected. Candidate A remains the default.

## Pre-registered design (fixed before any Stage 3 closed-loop result)

### Scope

Only suppression of `engage` firing is varied relative to the Stage 2 method A
weights (`run/stage2_avail_s1..s3.json`). Everything else (feature schema v7,
candidate A base, successful-episode BC teacher rows, greedy 40-tick inference,
tier-1 loadout, stall-break rule) stays fixed. Candidate A's weights are never
overwritten. No post-hoc strength tuning, replacement seeds, or re-evaluation
is performed after results are seen.

### Suppression methods (all three seeds per method use the same frozen setting)

Priority order fixed before evaluation:

1. **M1 availability mask** (`weapon_availability_mask=true`, the untried
   Stage 2 method B weights `run/stage2_avail_mask_s1..s3.json`): while
   retaining the v7 availability inputs, prohibit `engage-ranged` when
   `avail_ranged_any == 0` and `engage` when `avail_melee == 0`. This is the
   untried mask-ban branch from Stage 2; no retraining is performed.
2. **M2 engage logit weight halving** (`stall_break_engage.engage_logit_scale
   = 0.5`, Stage 2 method A weights `run/stage2_avail_s1..s3.json`): after the
   bounded stall-break engage logit bonus is added, the engage logit is scaled
   by 0.5 before mask/argmax selection. This implements the historical
   "halve the engage weight" hint at a fixed strength of exactly one half,
   without changing the other roles, the stall trigger, burst length,
   cooldown, episode cap, or safety aborts. Outside a stall-break burst engage
   remains banned as before.
3. **M3 distance-gated stall burst** (optional, only if the 3-hour budget
   remains after M1 and M2): Stage 2 method A weights with
   `stall_break_engage.max_target_distance = 12.0` instead of 28.0. This is a
   weaker engage mask that preserves melee use near the target.

Evaluation order is M1 first, then M2, then M3 only if time remains. A method
is adopted only if all three of its seeds pass every gate criterion. If more
than one method passes, the pre-registered priority order (M1 > M2 > M3)
selects the adopted one; the other passing arms are reported as secondary
findings.

### Fixed evaluation protocol and gate

Identical to Stage 1/2: dedicated server, world `run/stage01_world`, fresh z
regions starting at 420000 with stride 1000 per phase, `arena row tier1`
(33 faces), quota 15 completed episodes per face (495 per policy),
first 15 per face analyzed, greedy, 40-tick decisions, 2000-tick duration cap,
stalemate/over-cap count as losses, `commander_stall_breaker_enabled=true`
during evaluation (restored to false afterwards). Candidate A is re-evaluated
as the same-session control.

Each seed is compared against the paired same-session control:

1. Normal-29 macro win rate >= control normal-29 macro - 1.0 pt.
2. ftake2 wins >= 1/15 (stay off zero wins).
3. `engage_melee` role-interval share <= 5.0% AND <= control share + 3.0 pt.
4. Deaths <= control deaths + 50 and all 495 episodes completed
   (33 faces x 15).
5. Adoption requires all three seeds of the method to pass all criteria; a
   failing method is rejected as a whole without micro-tuning.

### Kitano hypothesis verification (pre-registered diagnostic scope)

The hypothesis to test is that the engage-rate problem comes from a loose
reward-availability / expected-return estimate: melee rewards look easier to
obtain and the expected value of choosing ranged is underestimated. This is
checked separately from the closed-loop gate, on decisions logged during the
same evaluation session (weights files include `policy_data_log` paths; the
logging flag does not change actions):

1. **Decision-level role and availability analysis**: join each logged
   decision `(scope, episode)` to the episode record; report decision counts,
   `engage` vs `engage-ranged` selection rates, `avail_melee`,
   `avail_ranged_any`, stagnation, target distance, and episode outcome/reward
   for decisions that select engage compared with matched ranged decisions.
   This tests whether engage is selected disproportionately where the observed
   episode reward/win proxy is not higher.
2. **Estimation-side split (value / advantage vs teacher-signal weighting)**:
   on candidate-A control decisions belonging to winning episodes in the same
   session, compute per-role decision counts and episode-reward-per-decision
   proxies; compare equal-weight teacher signal against (a) role-frequency
   normalized weighting and (b) episode advantage proxy weighting
   (rewardV1 minus session mean). Report whether the implied engage/ranged
   preference and predicted role distributions change under these weightings,
   separating value/advantage weighting from teacher class weighting. This is
   an offline diagnostic on sampled decisions, not held-out closed-loop
   evidence, and it is not used to tune the pre-registered arms after seeing
   results.

## Results

Evaluation ran 2027-01-01 19:37-22:15 on the dedicated server, world
`run/stage01_world` at new z regions 420000-426000 (one region per phase),
33 faces x 15 completed episodes per policy (495 per policy), greedy 40-tick
decisions, 2000-tick cap, stall breaker enabled. All seven phases reached the
full quota (minimum per-face count 15, 495/495 analyzed; extra fast-face
episodes were discarded as in Stage 1/2). Configs were restored afterwards
(`commander_stall_breaker_enabled=false`, `level-name=world`), no Java server
process remained, and candidate A (`run/commander_weights2.json`) still has
SHA256 `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`.
Total evaluation wall time was about 2h38m; adding preparation and reporting
kept the task within the 3-hour budget, so the optional M3 arm was not run.

### Closed-loop evaluation tables

| Policy | normal-29 macro | all-33 macro | tank-4 | ftake2 | ftake3 | engage_melee% | retreat% | deaths | deaths/ep | stalemate | timeout | completions | burst starts | burst aborts | elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control (candidate A) | 79.08% ±0.73 | 69.49% | 0.00% | 1/15 | 0/15 | 0.69% | 28.8% | 480 | 0.970 | 14 | 0 | 495/495 | 1078 | 378 | 1191s |
| mask_s1 | 74.71% ±0.96 | 65.66% | 0.00% | 0/15 | 0/15 | 0.24% | 69.9% | 514 | 1.038 | 26 | 3 | 495/495 | 268 | 112 | 1740s |
| mask_s2 | 73.79% ±1.05 | 64.85% | 0.00% | 0/15 | 0/15 | 0.23% | 70.2% | 539 | 1.089 | 22 | 5 | 495/495 | 254 | 101 | 1910s |
| mask_s3 | 75.40% ±1.03 | 66.26% | 0.00% | 2/15 | 0/15 | 0.31% | 69.7% | 511 | 1.032 | 22 | 5 | 495/495 | 268 | 110 | 1742s |
| halve_s1 | 82.53% ±0.71 | 72.53% | 0.00% | 12/15 | 0/15 | **2.76%** | 24.8% | 477 | 0.964 | 2 | 1 | 495/495 | 784 | 285 | 943s |
| halve_s2 | 81.38% ±0.70 | 71.52% | 0.00% | 13/15 | 0/15 | **4.71%** | 26.2% | 475 | 0.960 | 2 | 0 | 495/495 | 860 | 342 | 974s |
| halve_s3 | 81.38% ±0.74 | 71.52% | 0.00% | 12/15 | 0/15 | **4.67%** | 24.8% | 486 | 0.982 | 1 | 0 | 495/495 | 769 | 322 | 851s |

Paired comparisons against the same-session control (normal-29 SE uses the
same per-face binomial macro SE convention as Stage 1/2):

| Seed | normal-29 diff (pt) | SE (pt) | z | p (two-sided) | 95% CI (pt) | ftake2 | engage diff | deaths diff | completions | Gate result |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| mask_s1 | -4.37 | 1.20 | -3.63 | 0.0003 | [-6.73, -2.01] | 0/15 | -0.45 pt | +34 | 495/495 | **FAIL (normal-29, ftake2)** |
| mask_s2 | -5.29 | 1.28 | -4.14 | <0.0001 | [-7.79, -2.78] | 0/15 | -0.47 pt | +59 | 495/495 | **FAIL (normal-29, ftake2, deaths)** |
| mask_s3 | -3.68 | 1.26 | -2.91 | 0.0036 | [-6.15, -1.20] | 2/15 | -0.39 pt | +31 | 495/495 | **FAIL (normal-29)** |
| halve_s1 | +3.45 | 1.01 | +3.40 | 0.0007 | [+1.46, +5.44] | 12/15 | +2.06 pt | -3 | 495/495 | **PASS** |
| halve_s2 | +2.30 | 1.01 | +2.27 | 0.0229 | [+0.32, +4.28] | 13/15 | +4.02 pt | -5 | 495/495 | **FAIL (engage rate)** |
| halve_s3 | +2.30 | 1.04 | +2.21 | 0.0268 | [+0.26, +4.33] | 12/15 | +3.98 pt | +6 | 495/495 | **FAIL (engage rate)** |

Gate criterion detail per method:

- **M1 availability mask** (`mask_s1..s3`): engage share passed the rate band
  easily (0.23-0.31%, actually below control), and completions were 495/495.
  However all three seeds failed normal-29 (-3.68 to -5.29 pt) and seeds 1-2
  failed ftake2 (0/15; seed 3 had 2/15), seed 2 also exceeded the death bound
  (+59). Retreat interval share jumped from 28.8% to ~70%, with stalemates
  22-26 and timeouts 3-5, showing the mask over-suppressed useful committed
  actions instead of calibrating the engage rate.
- **M2 engage logit weight halving** (`halve_s1..s3`): seed 1 passed every
  criterion (normal-29 +3.45 pt, ftake2 12/15, engage 2.76% = +2.06 pt,
  deaths -3, 495/495). Seeds 2 and 3 kept the win-rate and ftake2 gains
  (+2.30 pt, 12-13/15, deaths within bounds) but failed only the engage-rate
  proximity criterion: 4.71% (+4.02 pt) and 4.67% (+3.98 pt), above the
  pre-registered control + 3.0 pt band (3.69%). Because adoption requires all
  three seeds, M2 is rejected as a whole.
- **M3 distance-gated burst** (12-block `max_target_distance`): not run due to
  the 3-hour budget after the complete 7-phase control + M1 + M2 session.

Per the pre-registration, no strength retuning, extra seeds, or replacement
evaluation was performed after these results were seen.

### Kitano reward-estimation hypothesis diagnostic (offline, same-session logs)

Decision logs were emitted for the v7 policies during the evaluation
(`policy_data_log`). Candidate-A control is schema v5, for which
`NeuralCommander2` does not emit the v7 decision log, so the teacher-weighting
fallback uses the unmasked Stage-2-derived v7 `halve_s1` winning-episode
decisions; this limitation is reported explicitly. All numbers below are
offline decision/teacher-forced diagnostics, not held-out closed-loop evidence.

1. **Decision-level reward proxy: melee did not look more rewarding.**
   - In `halve_s1..s3`, engage decisions were 2.76-4.72% of logged decisions.
     Their episode win rate was 75.0-76.5%, comparable to engage-ranged
     (74.6-77.4%), but their mean episode `rewardV1` was 13.24-14.01 versus
     14.43-15.43 for engage-ranged, and reward-per-decision proxy was
     0.351-0.392 versus 0.628-0.651. Engage was selected at closer target
     distance (mean normalized feature 0.34-0.37 vs 0.63) with
     `avail_melee` mean 0.37-0.40 versus 0.08 for engage-ranged.
   - In the masked arms, residual engage decisions occur at `avail_melee ~1.0`
     and show only 25-28% episode win rate with negative mean rewardV1
     (-4 to -5), while retreat dominates (~74% of decisions). This does not
     support the idea that melee reward is intrinsically easier to obtain;
     over-firing came from how often stall-break bursts let the learned hidden
     logit select engage, and per-seed hidden-column scale differed.
2. **Teacher-signal weighting vs value/advantage weighting** (on `halve_s1`
   winning-episode decisions: 31,694 rows / 1,606 episodes; 80/20
   episode-holdout split, 25,279 train / 6,415 test):
   - Equal-weight teacher role shares: engage-ranged 48.60%, retreat 24.97%,
     rally 23.89%, engage 2.54%. Episode-advantage-proxy weighting reduced
     engage slightly to 1.46% and engage-ranged to 46.47%; role-frequency
     normalization raised engage to 25% (class reweighting pushes engage up,
     not down); combined role-frequency x advantage gave engage 15.64%.
   - Linear softmax teacher-forced diagnostic: equal vs episode-advantage
     weighting produced nearly identical held-out predicted role
     distributions (engage 2.92% vs 3.03%, engage-ranged 48.73% vs 48.69%,
     accuracy 97.9% both). Role-frequency normalized weighting raised
     predicted engage to 8.27% and lowered engage-ranged to 43.90%. Thus the
     teacher signal / advantage proxy does not show a large built-in bias
     toward melee; the observed Stage 2/3 engage blow-up is instead tied to
     inference-time stall-break logit addition interacting with seed-dependent
     learned hidden weights (the scaling effect ranged 2.76-4.71% across the
     three seeds). This confirms the estimation-side diagnosis as a seed/
     inference-interface issue rather than a uniform "melee reward is easier"
     teacher bias, while noting the v5 control logging limitation.

## Verdict

**REJECT / do not adopt either evaluated suppression method (pre-registered
all-seeds gate fail).** M1 availability masking suppressed engage far too
strongly and lost normal-29 and rare-face performance. M2 engage-logit halving
worked on seed 1 and preserved win-rate gains on all three seeds, but its
fixed 0.5 setting was seed-sensitive and seeds 2-3 stayed outside the
pre-registered engage-rate band. Per the pre-registration, candidate A remains
the production baseline unchanged, and no post-hoc re-tuning was performed.

## Unverified scope and next steps

- Only the tier-1 arena protocol was evaluated (33 faces, 15 episodes/face,
  40-tick greedy decisions, 2000-tick cap, stall breaker true); other loadouts,
  maps, modes, difficulties, and real survival play were not tested.
- M3 was pre-registered but not run because the 3-hour budget was consumed by
  the 7-phase M1+M2 session; it remains unverified.
- Candidate A is v5 and does not emit `policy_data_log`; future teacher-
  weighting diagnostics should either enable logging for v5 or run a short
  expanded-v7 candidate-A copy to get a direct candidate-A teacher log.
- If this direction is continued, pre-register a seed-independent suppression
  applied after the stall-break bonus (for example a fixed additive penalty or
  bounded engage margin instead of multiplying the whole logit), and report
  decision-level engage-rate calibration alongside role-interval share. Do not
  tune the already-seen 0.5 setting or reuse these evaluation results.

## Artifacts

- Code: `src/main/java/com/bigmoon77/maidmind/commander/NeuralCommander2.java`
  (optional `stall_break_engage.engage_logit_scale`, validated finite
  non-negative, default 1.0), `docs/architecture.md`,
  `docs/commander_commands.md`, `tools/commander/analyze_stage3_estimation.py`.
- Weights/configs (copies only; candidate A untouched):
  `run/stage3_control.json`, `run/stage3_mask_s1..s3.json`,
  `run/stage3_halve_s1..s3.json`, plus prepared-but-not-run
  `run/stage3_dist12_s1..s3.json`.
- Evaluation/analysis: `C:\AIWorkspace\stage3_eval.py`,
  `stage3_analyze.py`, `stage3_eval_phases.json`,
  `stage3_eval_arena_result.json`, `stage3_eval_adoption.json`,
  `stage3_eval_driver.log`, `stage3_eval_commands.log`,
  `stage3_eval_server.log`, per-phase snapshots in `run/stage3_eval_*`,
  decision logs `C:\AIWorkspace\stage3_mask_s*_log.jsonl` and
  `stage3_halve_s*_log.jsonl` (control v5 log empty), and
  `C:\AIWorkspace\stage3_estimation_diag.json` /
  `stage3_estimation_out.txt`.
- Docs: this report and `docs/architecture.md` / `docs/commander_commands.md`
  updates.
