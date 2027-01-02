# Commander inference A/C combat-method comparison report

- Date: 2027-01-02
- Work tree: `C:\code\TLMNN-par-a`, branch `exp/ac-compare`
- Pre-registration: `docs/commander-inference-ac-compare-preregistration.md`
  (committed before any A/C comparison closed-loop data was collected).
- Baseline/control: candidate A (`run/commander_weights2.json`, SHA256
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`),
  untouched and re-evaluated as the paired same-session control.
- Arms compared (the two passing Stage 4 proposals):
  - **A**: engage logit halving + improved availability mask
    (`run/ac_a_s1..s3.json`, copies of `run/stage4ad_a_s1..s3.json`).
  - **C**: additive post-bonus engage logit penalty
    (`run/ac_c_s1..s3.json`, copies of `run/stage4_c_s1..s3.json`).
- Scope: descriptive A/C/control movement comparison, no new adoption gate.
  Candidate A was not overwritten, main was not merged, no existing artifact
  was deleted, no web search was used, and all work stayed inside the 4-hour
  limit.

## Evaluation protocol and execution

Main comparison session, 2027-01-02 15:57-18:22 on the dedicated server:
world `run/stage01_world`, fresh z regions 447000-453000 (one per phase),
`arena row tier1` (33 faces), quota 15 completed episodes per face (495 per
policy), first 15 per face analyzed, greedy, 40-tick decisions, 2000-tick
duration cap, stall breaker enabled during evaluation. Phase order:
`control`, `a_s1`, `a_s2`, `a_s3`, `c_s1`, `c_s2`, `c_s3`. All seven phases
reached full quota (minimum per-face count 15; 495/495 analyzed each).
Afterwards `commander_stall_breaker_enabled=false` and `level-name=world` were
restored, no server process remained, and candidate A still had SHA256
`F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`.

Motion-log note: the unchanged control weights file is schema v5 (`input_dim`
109), while `policy_data_log` is only emitted for v7 (`117` inputs). Therefore
control closed-loop metrics above come from the main paired session, and the
control decision log for the movement analysis was collected in an immediate
follow-up phase (18:24-18:45, z=454000, same protocol/quota) using
`run/ac_control_log_phase.json`: an exact behavioral wrapper of candidate A v5
with the same 109 weight rows plus 8 zero rows for the appended availability
features and schema v7 so the existing logger is active. Control movement-log
representative faces are therefore from that follow-up phase; the follow-up
control's own normal-29 macro was 79.08% (vs 81.15% in the main session),
consistent with the run-to-run variance visible across seeds. A and C movement
logs are from the same main session.

## Closed-loop summary (fixed-condition tier-1, first 15 per face)

| Policy | normal-29 macro | all-33 macro | ftake2 | engage_melee% | engage_ranged% | retreat% | deaths | deaths/ep | deathEp% | stalemate | timeout | mean ticks | win ticks | loss ticks | dmg dealt/ep | dmg taken/ep | kills/ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 81.15% ±0.64 | 71.31% | 2/15 | 0.63 | 50.91 | 30.27 | 469 | 0.947 | 40.8 | 13 | 0 | 325.4 | 251.9 | 508.1 | 369.7 | 96.9 | 1.45 |
| a_s1 | 79.77% ±0.71 | 70.10% | 2/15 | 0.18 | 54.71 | 24.25 | 471 | 0.952 | 38.6 | 12 | 1 | 286.9 | 230.4 | 419.3 | 381.2 | 106.3 | 1.44 |
| a_s2 | 80.23% ±0.69 | 70.51% | 2/15 | 0.55 | 52.43 | 24.89 | 472 | 0.954 | 38.8 | 11 | 0 | 309.6 | 252.4 | 446.3 | 383.2 | 108.7 | 1.45 |
| a_s3 | 80.00% ±0.77 | 70.30% | 5/15 | 0.59 | 52.93 | 24.39 | 478 | 0.966 | 38.4 | 9 | 1 | 304.4 | 255.4 | 420.3 | 380.5 | 102.2 | 1.45 |
| c_s1 | 82.07% ±0.75 | 72.12% | 8/15 | 2.13 | 53.25 | 24.46 | 479 | 0.968 | 39.0 | 4 | 1 | 304.0 | 273.7 | 382.3 | 376.6 | 107.6 | 1.46 |
| c_s2 | 80.00% ±0.69 | 70.30% | 2/15 | 0.34 | 54.12 | 26.78 | 471 | 0.952 | 38.4 | 13 | 0 | 304.5 | 235.7 | 467.5 | 385.5 | 103.6 | 1.46 |
| c_s3 | 80.23% ±0.73 | 70.51% | 5/15 | 0.60 | 53.52 | 24.69 | 469 | 0.947 | 38.2 | 9 | 0 | 305.5 | 246.0 | 447.8 | 381.8 | 103.2 | 1.44 |

Arm means (A = 3 seeds, C = 3 seeds):

| Metric | control | A | C | A - C |
|---|---:|---:|---:|---:|
| normal-29 macro | 81.15 | 80.00 | 80.77 | -0.77 |
| all-33 macro | 71.31 | 70.30 | 70.98 | -0.67 |
| ftake2 wins | 2.0 | 3.0 | 5.0 | -2.0 |
| engage_melee% | 0.63 | 0.44 | 1.03 | -0.59 |
| engage_ranged% | 50.91 | 53.36 | 53.63 | -0.27 |
| retreat% | 30.27 | 24.51 | 25.31 | -0.80 |
| deaths | 469.0 | 473.7 | 473.0 | +0.7 |
| deaths/ep | 0.947 | 0.957 | 0.956 | +0.001 |
| deathEp% | 40.81 | 38.59 | 38.52 | +0.07 |
| mean ticks | 325.40 | 300.28 | 304.69 | -4.42 |
| win ticks | 251.92 | 246.06 | 251.82 | -5.76 |
| loss ticks | 508.06 | 428.64 | 432.54 | -3.90 |
| dmg dealt/ep | 369.66 | 381.62 | 381.30 | +0.33 |
| dmg taken/ep | 96.90 | 105.73 | 104.80 | +0.93 |
| kills/ep | 1.45 | 1.45 | 1.45 | -0.01 |
| stalemate / timeout (sum) | 13 / 0 | 10.7 / 0.7 | 8.7 / 0.3 | — |

Paired per-seed comparison against the same-session control:

| Policy | normal-29 diff (pt) | SE | z | p | 95% CI (pt) | deaths diff | deathEp diff (pt) | retreat diff (pt) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| a_s1 | -1.38 | 0.96 | -1.44 | 0.150 | [-3.26, +0.50] | +2 | -2.22 | -6.01 |
| a_s2 | -0.92 | 0.94 | -0.98 | 0.327 | [-2.76, +0.92] | +3 | -2.02 | -5.38 |
| a_s3 | -1.15 | 1.00 | -1.15 | 0.251 | [-3.11, +0.81] | +9 | -2.42 | -5.88 |
| c_s1 | +0.92 | 0.99 | +0.93 | 0.351 | [-1.01, +2.85] | +10 | -1.82 | -5.80 |
| c_s2 | -1.15 | 0.94 | -1.22 | 0.223 | [-3.00, +0.70] | +2 | -2.42 | -3.49 |
| c_s3 | -0.92 | 0.97 | -0.95 | 0.344 | [-2.82, +0.98] | 0 | -2.63 | -5.57 |

Interpretation: in this session A and C cluster around control within about
1.4 pt and seed-to-seed spread, with all paired p > 0.15. Both suppress
retreat share (~24-26% vs control 30.3%), shorten combat time (mostly by
shortening lost episodes), and show slightly higher damage taken per episode
(about +8-12). C's seed 1 keeps the highest engage_melee share (2.13%) and
ftake2 wins (8/15); A keeps engage_melee lower (0.18-0.59%). Deaths per
episode and kill counts are essentially unchanged; loss episodes contain most
deaths (winDeaths vs lossDeaths in the per-face table).

Role statistics over all recorded phase episodes (not only the first-15
analyzed subset, from `commander_stats.json` before/after deltas):

| Policy | intervals engage_melee / engage_ranged / retreat / rally_hold (%) | role deaths engage_melee / engage_ranged / retreat / rally_hold |
|---|---|---|
| control | 0.63 / 50.91 / 30.27 / 18.19 | 23 / 1211 / 441 / 5 |
| A (seed mean) | 0.44 / 53.36 / 24.51 / 21.69 | 9.7 / 2053 / 212 / 3.3 |
| C (seed mean) | 1.03 / 53.63 / 25.31 / 20.03 | 32.7 / 2064 / 229 / 2.7 |

Deaths recorded in the stats keys are dominated by the `ranged` enemy-kind /
`seen` visibility bucket for every policy (melee-kind deaths 0, none-bucket
0-4 per phase); the direct episode-row death factors (stalemate/timeout,
win-vs-loss deaths, damage taken/dealt, kills) are in the full per-face table
below.

## Representative-face movement metrics (decision logs)

Representative faces were selected from the paired control as pre-declared
categories: `resurrecttf:t_s_ftake2` (rare hard face), `t_s_f_sky1` (highest
control death rate in normal-29), `t_s_f1` (common melee rusher), and
`t_s_f_sky3` (ranged sky face). Metrics are action-log proxies from the logged
normalized features (distances back to blocks; `targetDist`/`nearestDist` are
the logged target/nearest-enemy distance; `dot` is the mean cosine between the
issued destination vector and the normalized direction to the target; "melee"
maps logged role `engage` to `engage_melee`). Values for A and C are means over
the three seeds (episodes/decisions pooled for rate columns).

| Face | Arm | targetDist mean | nearestDist mean | retreat dec% | ranged dec% | melee dec% | episodes with melee% | melee trans/ep | ranged->melee/ep | first melee tick (mean) | retreat runs/ep | mean retreat run | dest-target dot |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ftake2 | control | 13.6 | 13.2 | 14.1 | 80.6 | 4.5 | 80.0 | 1.87 | 1.80 | 440 | 6.47 | 2.25 | +0.72 |
| ftake2 | A | 13.9 | 13.2 | 14.3 | 77.1 | 6.0 | 82.2 | 2.40 | 2.31 | 538 | 5.42 | 2.41 | +0.68 |
| ftake2 | C | 14.5 | 13.7 | 16.3 | 74.9 | 7.3 | 86.7 | 2.71 | 2.60 | 572 | 6.22 | 2.61 | +0.64 |
| sky1 | control | 23.0 | 22.6 | 26.2 | 73.0 | 0.6 | 5.2 | 0.09 | 0.09 | 117 | 2.31 | 2.27 | +0.54 |
| sky1 | A | 21.4 | 20.9 | 15.4 | 83.0 | 1.2 | 8.0 | 0.11 | 0.11 | 153 | 1.63 | 1.57 | +0.70 |
| sky1 | C | 21.9 | 21.4 | 17.1 | 81.6 | 1.3 | 10.0 | 0.11 | 0.11 | 191 | 1.73 | 1.67 | +0.68 |
| f1 | control | 19.2 | 15.7 | 12.2 | 77.9 | 1.0 | 14.6 | 0.15 | 0.12 | 204 | 2.42 | 1.41 | +0.72 |
| f1 | A | 19.2 | 15.2 | 11.0 | 77.7 | 0.2 | 4.1 | 0.05 | 0.04 | 122 | 2.25 | 1.35 | +0.75 |
| f1 | C | 19.2 | 15.3 | 12.5 | 75.3 | 2.1 | 20.6 | 0.24 | 0.24 | 263 | 2.37 | 1.48 | +0.73 |
| sky3 | control | 21.2 | 20.5 | 19.3 | 80.1 | 0.6 | 5.7 | 0.06 | 0.06 | 288 | 2.38 | 1.79 | +0.65 |
| sky3 | A | 20.8 | 20.2 | 16.2 | 82.6 | 0.4 | 6.0 | 0.07 | 0.05 | 148 | 2.34 | 1.67 | +0.69 |
| sky3 | C | 20.5 | 19.8 | 15.4 | 83.6 | 1.0 | 11.4 | 0.14 | 0.14 | 221 | 2.00 | 1.78 | +0.70 |

Movement observations:

- **Distance keeping**: all three policies orbit the hard `ftake2` at a
  similar mean target distance (13.6-14.5 blocks), while A/C hold slightly
  closer than control on `sky1`/`sky3` (about 1-2 blocks) and select
  destinations slightly more toward the target on `sky1`/`sky3`
  (dot +0.68-0.70 vs control +0.54-0.65). On `ftake2` control keeps the
  strongest toward-target destination alignment (+0.72 vs A +0.68, C +0.64).
- **Melee switching**: A switches to melee least often on the melee-rusher
  `f1` (4.1% of episodes, 0.05 transitions/ep) and `sky3` (6.0%); C switches
  more often on `f1` (20.6%, 0.24/ep) and `sky3` (11.4%, 0.14/ep); control is
  intermediate (14.6% / 5.7%). On `ftake2` all policies enter melee in most
  episodes (80-87%), with C earliest in transitions count but latest first
  melee offset (572 ticks) and A/control entering melee later than C's
  transition frequency would suggest.
- **Retreat frequency**: A/C reduce retreat decision share versus control on
  `sky1` (15.4/17.1% vs 26.2%) and `sky3` (16.2/15.4% vs 19.3%), consistent
  with the whole-session interval shares. On `f1` A retreats least (11.0%),
  C slightly above control (12.5%); retreat runs per episode are similar
  (roughly 2-2.5 on normal faces, 5.4-6.5 on `ftake2`) with slightly longer
  run length for C than A on `ftake2`.
- **`ftake2` trade-off**: C spends more decisions in melee (7.3% vs A 6.0%,
  control 4.5%) and retries melee transitions more (2.6 ranged->melee/ep), at
  slightly longer mean target distance and lower toward-target destination
  alignment; A stays more ranged but its mean decision-time target distance is
  closest to control.

These are action-log proxies (the log has no world coordinates), so they
describe policy intent/logged state rather than geometric paths.

## Full per-face results (first 15 episodes per face; A/C are 3-seed means)

Columns: win rate, episodes with ≥1 maid death (deathEp%), deaths per
episode, stalemates, timeouts, deaths in winning episodes, deaths in loss
episodes, mean episode ticks, damage dealt per episode, damage taken per
episode, kills per episode. Full per-policy/movement details and seed splits
are in `C:\AIWorkspace\ac_compare_out.txt` and
`C:\AIWorkspace\ac_eval_arena_result.json`.

| face | arm | win% | deathEp% | deaths/ep | stale | timeout | winDeaths | lossDeaths | ticks | dmgDealt/ep | dmgTaken/ep | kills/ep |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| resurrecttf:tm04 | control | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 188 | 83.8 | 1.6 | 2.00 |
| resurrecttf:tm04 | A | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 149 | 84.0 | 0.7 | 2.00 |
| resurrecttf:tm04 | C | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 133 | 84.0 | 1.1 | 2.00 |
| resurrecttf:tm05 | control | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 142 | 58.4 | 10.0 | 1.93 |
| resurrecttf:tm05 | A | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 129 | 56.5 | 11.9 | 1.87 |
| resurrecttf:tm05 | C | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 132 | 58.3 | 10.3 | 1.93 |
| resurrecttf:tm07 | control | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 132 | 108.0 | 2.6 | 2.00 |
| resurrecttf:tm07 | A | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 145 | 108.0 | 2.5 | 2.00 |
| resurrecttf:tm07 | C | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 139 | 107.9 | 2.4 | 2.00 |
| resurrecttf:tm11 | control | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 150 | 120.0 | 1.2 | 2.00 |
| resurrecttf:tm11 | A | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 151 | 120.0 | 1.2 | 2.00 |
| resurrecttf:tm11 | C | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 137 | 120.0 | 2.0 | 2.00 |
| resurrecttf:assalt_wolf | control | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 164 | 168.0 | 8.4 | 2.00 |
| resurrecttf:assalt_wolf | A | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 179 | 168.0 | 8.2 | 2.00 |
| resurrecttf:assalt_wolf | C | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 185 | 168.0 | 6.8 | 2.00 |
| resurrecttf:launcher_spider | control | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 183 | 222.3 | 14.4 | 1.93 |
| resurrecttf:launcher_spider | A | 100.0 | 4.4 | 0.04 | 0.0 | 0.0 | 0.7 | 0.0 | 189 | 225.3 | 14.3 | 1.98 |
| resurrecttf:launcher_spider | C | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 186 | 226.0 | 12.5 | 2.00 |
| resurrecttf:meca_cannon | control | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 156 | 132.0 | 1.9 | 2.00 |
| resurrecttf:meca_cannon | A | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 153 | 132.0 | 3.0 | 2.00 |
| resurrecttf:meca_cannon | C | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 155 | 132.0 | 1.6 | 2.00 |
| resurrecttf:meca_fencer | control | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 146 | 132.0 | 5.2 | 2.00 |
| resurrecttf:meca_fencer | A | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 154 | 132.0 | 7.6 | 2.00 |
| resurrecttf:meca_fencer | C | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 149 | 131.9 | 8.4 | 2.00 |
| resurrecttf:meca_sword | control | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 159 | 144.0 | 10.0 | 2.00 |
| resurrecttf:meca_sword | A | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 150 | 144.0 | 10.1 | 2.00 |
| resurrecttf:meca_sword | C | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 147 | 144.0 | 9.2 | 2.00 |
| resurrecttf:takao | control | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 191 | 132.0 | 3.5 | 2.00 |
| resurrecttf:takao | A | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 153 | 132.0 | 2.3 | 2.00 |
| resurrecttf:takao | C | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 142 | 131.9 | 2.2 | 2.00 |
| resurrecttf:tm26b | control | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 242 | 384.1 | 19.1 | 2.00 |
| resurrecttf:tm26b | A | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 230 | 383.8 | 21.2 | 2.00 |
| resurrecttf:tm26b | C | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 217 | 383.8 | 20.0 | 2.00 |
| resurrecttf:tm26c | control | 100.0 | 46.7 | 0.47 | 0.0 | 0.0 | 7.0 | 0.0 | 296 | 382.6 | 63.3 | 2.00 |
| resurrecttf:tm26c | A | 100.0 | 20.0 | 0.22 | 0.0 | 0.0 | 3.3 | 0.0 | 249 | 383.7 | 52.1 | 2.00 |
| resurrecttf:tm26c | C | 100.0 | 33.3 | 0.33 | 0.0 | 0.0 | 5.0 | 0.0 | 268 | 383.2 | 48.6 | 2.00 |
| resurrecttf:tm18 | control | 100.0 | 6.7 | 0.07 | 0.0 | 0.0 | 1.0 | 0.0 | 212 | 420.0 | 27.9 | 2.00 |
| resurrecttf:tm18 | A | 100.0 | 4.4 | 0.04 | 0.0 | 0.0 | 0.7 | 0.0 | 239 | 420.3 | 35.3 | 2.00 |
| resurrecttf:tm18 | C | 100.0 | 4.4 | 0.04 | 0.0 | 0.0 | 0.7 | 0.0 | 240 | 420.1 | 34.6 | 2.00 |
| resurrecttf:tm26a | control | 100.0 | 80.0 | 0.93 | 0.0 | 0.0 | 14.0 | 0.0 | 344 | 502.5 | 95.2 | 2.00 |
| resurrecttf:tm26a | A | 100.0 | 68.9 | 0.82 | 0.0 | 0.0 | 12.3 | 0.0 | 337 | 503.3 | 84.0 | 2.00 |
| resurrecttf:tm26a | C | 100.0 | 66.7 | 0.80 | 0.0 | 0.0 | 12.0 | 0.0 | 337 | 503.1 | 81.6 | 2.00 |
| resurrecttf:tm45a | control | 100.0 | 33.3 | 0.33 | 0.0 | 0.0 | 5.0 | 0.0 | 282 | 419.6 | 32.7 | 2.00 |
| resurrecttf:tm45a | A | 100.0 | 4.4 | 0.04 | 0.0 | 0.0 | 0.7 | 0.0 | 262 | 420.0 | 14.2 | 2.00 |
| resurrecttf:tm45a | C | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 269 | 420.1 | 10.4 | 2.00 |
| resurrecttf:cheingirl | control | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 278 | 323.8 | 12.1 | 2.00 |
| resurrecttf:cheingirl | A | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 304 | 323.5 | 14.2 | 2.00 |
| resurrecttf:cheingirl | C | 100.0 | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 | 249 | 326.7 | 14.3 | 2.00 |
| resurrecttf:roflauncher | control | 100.0 | 40.0 | 0.47 | 0.0 | 0.0 | 7.0 | 0.0 | 230 | 250.8 | 54.3 | 1.93 |
| resurrecttf:roflauncher | A | 100.0 | 37.8 | 0.49 | 0.0 | 0.0 | 7.3 | 0.0 | 217 | 251.3 | 49.8 | 2.00 |
| resurrecttf:roflauncher | C | 100.0 | 35.6 | 0.47 | 0.0 | 0.0 | 7.0 | 0.0 | 249 | 251.3 | 49.9 | 2.00 |
| resurrecttf:t_s_ffloat | control | 100.0 | 26.7 | 0.27 | 0.0 | 0.0 | 4.0 | 0.0 | 214 | 431.6 | 29.9 | 2.00 |
| resurrecttf:t_s_ffloat | A | 100.0 | 15.6 | 0.16 | 0.0 | 0.0 | 2.3 | 0.0 | 198 | 431.3 | 25.8 | 2.00 |
| resurrecttf:t_s_ffloat | C | 100.0 | 8.9 | 0.09 | 0.0 | 0.0 | 1.3 | 0.0 | 195 | 432.0 | 26.5 | 2.00 |
| resurrecttf:heli | control | 100.0 | 26.7 | 0.27 | 0.0 | 0.0 | 4.0 | 0.0 | 275 | 420.3 | 23.7 | 2.00 |
| resurrecttf:heli | A | 95.6 | 22.2 | 0.31 | 0.0 | 0.0 | 2.7 | 2.0 | 259 | 418.0 | 30.8 | 1.96 |
| resurrecttf:heli | C | 100.0 | 22.2 | 0.24 | 0.0 | 0.0 | 3.7 | 0.0 | 290 | 419.7 | 27.1 | 2.00 |
| resurrecttf:heli2 | control | 100.0 | 6.7 | 0.07 | 0.0 | 0.0 | 1.0 | 0.0 | 260 | 420.1 | 14.5 | 2.00 |
| resurrecttf:heli2 | A | 100.0 | 4.4 | 0.07 | 0.0 | 0.0 | 1.0 | 0.0 | 289 | 419.9 | 14.4 | 1.98 |
| resurrecttf:heli2 | C | 100.0 | 2.2 | 0.02 | 0.0 | 0.0 | 0.3 | 0.0 | 279 | 420.3 | 19.5 | 2.00 |
| resurrecttf:t_s_f1 | control | 60.0 | 80.0 | 1.80 | 0.0 | 0.0 | 9.0 | 18.0 | 475 | 776.5 | 105.5 | 1.40 |
| resurrecttf:t_s_f1 | A | 71.1 | 62.2 | 1.24 | 0.0 | 0.0 | 5.7 | 13.0 | 393 | 803.6 | 82.4 | 1.64 |
| resurrecttf:t_s_f1 | C | 66.7 | 75.6 | 1.62 | 0.0 | 0.0 | 9.3 | 15.0 | 506 | 788.4 | 99.8 | 1.58 |
| resurrecttf:t_s_f2 | control | 100.0 | 40.0 | 0.47 | 0.0 | 0.0 | 7.0 | 0.0 | 479 | 836.4 | 60.8 | 2.00 |
| resurrecttf:t_s_f2 | A | 95.6 | 42.2 | 0.56 | 0.3 | 0.0 | 6.7 | 1.7 | 502 | 829.4 | 69.0 | 1.93 |
| resurrecttf:t_s_f2 | C | 97.8 | 44.4 | 0.56 | 0.0 | 0.0 | 7.3 | 1.0 | 473 | 833.2 | 67.3 | 1.98 |
| resurrecttf:t_s_f3 | control | 100.0 | 13.3 | 0.13 | 0.0 | 0.0 | 2.0 | 0.0 | 467 | 835.7 | 48.7 | 2.00 |
| resurrecttf:t_s_f3 | A | 100.0 | 8.9 | 0.11 | 0.0 | 0.0 | 1.7 | 0.0 | 463 | 836.7 | 42.2 | 2.00 |
| resurrecttf:t_s_f3 | C | 100.0 | 15.6 | 0.16 | 0.0 | 0.0 | 2.3 | 0.0 | 467 | 836.0 | 41.7 | 2.00 |
| resurrecttf:t_s_fwada | control | 80.0 | 86.7 | 1.53 | 0.0 | 0.0 | 14.0 | 9.0 | 516 | 798.8 | 88.7 | 1.73 |
| resurrecttf:t_s_fwada | A | 37.8 | 93.3 | 2.29 | 0.3 | 0.0 | 6.7 | 27.7 | 512 | 705.1 | 105.4 | 1.09 |
| resurrecttf:t_s_fwada | C | 44.4 | 84.4 | 2.07 | 0.0 | 0.0 | 6.0 | 25.0 | 578 | 728.5 | 97.2 | 1.18 |
| resurrecttf:t_s_ftake2 | control | 13.3 | 66.7 | 0.87 | 13.0 | 0.0 | 1.0 | 12.0 | 1466 | 1127.1 | 120.5 | 1.00 |
| resurrecttf:t_s_ftake2 | A | 20.0 | 84.4 | 1.33 | 10.0 | 0.7 | 1.3 | 18.7 | 1576 | 1144.6 | 146.1 | 1.04 |
| resurrecttf:t_s_ftake2 | C | 33.3 | 77.8 | 1.20 | 8.7 | 0.3 | 2.0 | 16.0 | 1599 | 1168.2 | 134.4 | 1.20 |
| resurrecttf:t_s_ftake3 | control | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 435 | 382.9 | 138.8 | 0.00 |
| resurrecttf:t_s_ftake3 | A | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 398 | 467.0 | 137.5 | 0.07 |
| resurrecttf:t_s_ftake3 | C | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 403 | 402.1 | 137.0 | 0.00 |
| resurrecttf:t_s_f_sky1 | control | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 368 | 484.9 | 159.6 | 0.00 |
| resurrecttf:t_s_f_sky1 | A | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 310 | 532.3 | 168.3 | 0.04 |
| resurrecttf:t_s_f_sky1 | C | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 360 | 551.8 | 170.1 | 0.00 |
| resurrecttf:t_s_f_sky2 | control | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 360 | 484.8 | 140.1 | 0.00 |
| resurrecttf:t_s_f_sky2 | A | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 372 | 550.5 | 145.0 | 0.11 |
| resurrecttf:t_s_f_sky2 | C | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 362 | 542.3 | 140.9 | 0.07 |
| resurrecttf:t_s_f_sky3 | control | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 422 | 731.5 | 180.3 | 0.00 |
| resurrecttf:t_s_f_sky3 | A | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 451 | 771.5 | 178.8 | 0.00 |
| resurrecttf:t_s_f_sky3 | C | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 418 | 735.2 | 176.6 | 0.02 |
| resurrecttf:t_s_ftank | control | 0.0 | 93.3 | 2.80 | 0.0 | 0.0 | 0.0 | 42.0 | 154 | 69.2 | 278.9 | 0.00 |
| resurrecttf:t_s_ftank | A | 0.0 | 100.0 | 2.84 | 0.0 | 0.0 | 0.0 | 42.7 | 123 | 96.7 | 415.6 | 0.00 |
| resurrecttf:t_s_ftank | C | 0.0 | 100.0 | 2.93 | 0.0 | 0.0 | 0.0 | 44.0 | 138 | 100.4 | 416.6 | 0.00 |
| resurrecttf:t_s_fkinzhal | control | 0.0 | 100.0 | 2.93 | 0.0 | 0.0 | 0.0 | 44.0 | 286 | 146.9 | 612.8 | 0.07 |
| resurrecttf:t_s_fkinzhal | A | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 219 | 206.2 | 612.3 | 0.02 |
| resurrecttf:t_s_fkinzhal | C | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 204 | 215.2 | 617.3 | 0.02 |
| resurrecttf:tank1 | control | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 576 | 183.2 | 486.7 | 0.00 |
| resurrecttf:tank1 | A | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 229 | 223.5 | 572.6 | 0.00 |
| resurrecttf:tank1 | C | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 210 | 224.0 | 576.4 | 0.00 |
| resurrecttf:tank2 | control | 0.0 | 100.0 | 2.87 | 0.0 | 0.0 | 0.0 | 43.0 | 486 | 85.2 | 345.2 | 0.00 |
| resurrecttf:tank2 | A | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 226 | 169.4 | 410.1 | 0.00 |
| resurrecttf:tank2 | C | 0.0 | 100.0 | 3.00 | 0.0 | 0.0 | 0.0 | 45.0 | 235 | 193.0 | 394.2 | 0.00 |


## Verdict

- **A vs C**: C has the higher mean normal-29 (80.77% vs 80.00%), higher
  ftake2 wins (5.0 vs 3.0), and more melee switching / melee share; A keeps
  retreat and engage_melee lower and tends to stay more ranged. Closed-loop
  differences between A and C are small and within seed/run variance (about
  0.8 pt normal-29; paired p > 0.15 for every seed vs control).
- **Versus control**: both reduce retreat share (~5-6 pt) and shorten episodes
  (loss ticks down ~40-126), with near-identical deaths/episode, kill count,
  and damage dealt; wariness about damage taken is slightly higher for A/C.
  Neither arm shows a clear closed-loop win-rate advantage over this session's
  control, unlike the earlier separate Stage 4 sessions; this is reported as
  observed without post-hoc adoption or tuning.
- Candidate A remains the unchanged production baseline; no promotion or main
  merge was performed.

## Artifacts

- Code/configs: no Java changes; config copies `run/ac_control.json`,
  `run/ac_a_s1..s3.json`, `run/ac_c_s1..s3.json`,
  `run/ac_control_log_phase.json` (v7 log-only wrapper of candidate A).
- Evaluation/analysis: `C:\AIWorkspace\ac_eval.py`,
  `ac_eval_phases.json`, `ac_eval_driver.log`, `ac_eval_commands.log`,
  `ac_eval_server.log`, `ac_eval_arena_result.json`,
  `ac_compare_analysis.py`, `ac_compare_out.txt`, `ac_controllog_eval_phases.json`,
  `ac_controllog_eval_driver.log`, per-phase stats snapshots in
  `run/ac_eval_*` and `run/ac_controllog_eval_*`, decision logs
  `C:\AIWorkspace\ac_{a_s1..s3,c_s1..s3,control}_log.jsonl`.
- Partial outputs from the first aborted launch (wrong z default before any
  phase finished) were moved to `C:\AIWorkspace\ac_aborted_run1\`, not deleted.
