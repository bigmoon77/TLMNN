# Hard-focus OG-PPO continuation report

- Date: 2027-01-03 (training 01:03-01:42, evaluation completed 02:43 JST)
- Branch: `exp/hard-focus-c` from `exp/ogppo-c` `42c329b`.
- Pre-registration: `docs/hard-focus-preregistration.md` (committed as
  `ac8aadf` before continuation training or evaluation).
- Results JSON: `docs/hard-focus-results.json`.
- Starting/control checkpoints: the three previous OG-PPO trained weights under
  `run/ogppo_results/weights/ogppo_s{1,2,3}_trained.json` (SHA256 recorded in
  the pre-registration and results JSON).
- Candidate A `run/commander_weights2_candidate_a.json` was read-only and is
  unchanged, SHA256
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`.

## 1. Training executed

The pre-registered hard-focus row had 12 arenas (tier1 loadout, 2 enemies,
3 maids): two each of `t_s_fwada`, `t_s_f1`, `t_s_ftake2`, plus one each of
`tm26a`, `t_s_f2`, `tm26c`, `roflauncher`, `heli`, `t_s_ffloat`. The six
secondary faces were selected by the highest prior 3-seed mean maid death rate
among non-primary, non-zero-win normal-29 faces. All 0% faces (sky1-3,
ftake3, ftank, fkinzhal, tank1, tank2) were excluded from focus training and
recorded only as secondary evaluation indicators.

Two rounds per seed were run (2x the previous single rollout/update round),
using the same exploration, PPO, KL-anchor, beta=0.05, refinement, mask, and
reward settings as the previous OG-PPO run. Reward v1 was unchanged and no Java
or trainer policy/mask code was modified.

| Seed | Round | Rollout episodes | PPO transitions | Option gate | KL role/dest/option vs round input | Role entropy | Option entropy | Load-balance KL |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | 1 | 159 | 4641 | 0.0833 -> 0.0731 | 0.00115 / 0.03164 / 0.00158 | 0.1598 | 1.3747 | 0.0058 |
| 1 | 2 | 154 | 4313 | 0.0731 -> 0.1280 | 0.00173 / 0.02540 / 0.00133 | 0.1935 | 1.3738 | 0.0050 |
| 2 | 1 | 149 | 4341 | 0.0926 -> 0.1817 | 0.00284 / 0.02910 / 0.00114 | 0.1566 | 1.3783 | 0.0040 |
| 2 | 2 | 148 | 4337 | 0.1817 -> 0.2222 | 0.00325 / 0.02640 / 0.00156 | 0.2072 | 1.3795 | 0.0026 |
| 3 | 1 | 158 | 4567 | -0.0921 -> -0.1115 | 0.00105 / 0.02716 / 0.00186 | 0.1483 | 1.3775 | 0.0043 |
| 3 | 2 | 156 | 4490 | -0.1115 -> -0.1298 | 0.00341 / 0.02275 / 0.00118 | 0.1907 | 1.3790 | 0.0023 |

Each rollout was 300 s on the 12-arena hard-focus row with stochastic
exploration (role temperature 1.0, destination sigma 0.15, option epsilon 0.2
from the checkpoint; exploration seeds 202/203). The KL anchor was 0.01 toward
the round-input checkpoint (same trainer reference semantics as the previous
single-round run). All update outputs were finite; no training or rollout
failure occurred. Raw training artifacts are under `run/hard_focus_results/`
and checkpoints `run/hf_s{1,2,3}_r{0,1,2}.json`.

## 2. Evaluation protocol executed

Same-session evaluation of six conditions in two dedicated servers running the
same source build and identical fresh copies of the clean desktop world;
unrelated unified-policy worker disabled; 33-arena tier1 row; 495 episodes
(33 faces x 15) per condition; greedy NN2; 40-tick decisions; 2000-tick cap;
stall breaker enabled; stalemates/timeouts counted as losses. Every condition
completed 495/495 episodes and reached quota.

- Controls: `control_s1`, `control_s2`, `control_s3` (the three pre-continuation
  seed checkpoints, re-measured in the same session).
- Continued: `after_s1`, `after_s2`, `after_s3` (the three round-2 outputs).

## 3. Gate results

Control reference for the gate is the mean of the three same-session
pre-continuation controls. Thresholds: normal-29 >= 81.452% (control mean
82.452% - 1.0 pt), `ftake2` >= 1/15, `engage_melee` <= 7.497% (control mean
4.497% + 3.0 pt), completions = 495.

| Condition | Normal-29 | Diff vs ctrl mean | Hard-3 macro | Hard-9 macro | Other normal-20 | ftake2 | engage_melee % | Engage total % | 495/495 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Control s1 | 83.22% | - | 75.56% | 91.11% | 79.67% | 12/15 | 4.68% | 58.45% | yes | - |
| Control s2 | 81.84% | - | 62.22% | 85.93% | 80.00% | 12/15 | 4.32% | 56.81% | yes | - |
| Control s3 | 82.30% | - | 66.67% | 87.41% | 80.00% | 13/15 | 4.49% | 58.25% | yes | - |
| **Control mean** | **82.45%** | - | **68.15%** | **88.15%** | **79.89%** | **12.33/15** | **4.50%** | **57.84%** | - | - |
| Continued s1 | 80.92% | **-1.53 pt** | 51.11% | 82.96% | 80.00% | 12/15 | 4.57% | 57.76% | yes | **FAIL** |
| Continued s2 | 82.30% | -0.15 pt | 64.44% | 87.41% | 80.00% | 13/15 | 4.45% | 58.29% | yes | PASS |
| Continued s3 | 82.53% | +0.08 pt | 64.44% | 88.15% | 80.00% | 13/15 | 4.81% | 61.41% | yes | PASS |
| **Continued mean** | **81.92%** | **-0.54 pt** | **60.00%** | **86.17%** | **80.00%** | **12.67/15** | **4.61%** | **59.15%** | - | - |

Gate verdict: **FAIL as a whole**, because continued seed 1's normal-29 win
rate is 1.53 pt below the control mean (and 2.30 pt below its matched control
seed 1), outside the -1.0 pt gate. Seeds 2 and 3 pass all four gate items.
Every seed passes `ftake2` (>=1 win), `engage_melee` (maximum +0.31 pt vs
control mean), and completions.

## 4. Hard faces versus normal faces (overfitting check)

Hard-focused faces did **not** improve on average: hard-3 macro fell from
68.15% to 60.00% (-8.15 pt), hard-9 macro fell from 88.15% to 86.17%
(-1.98 pt), while other normal-20 macro was 79.89% -> 80.00% (+0.11 pt) and
normal-29 mean was -0.54 pt. Therefore the specific pattern of "hard faces
improve while normal faces drop" was not observed; instead, both the hard
targets and the overall normal-29 mildly declined, with seed 1 clearly worse
and seeds 2/3 largely near control. Continued seed 2's matched hard-3 improved
(+2.22 pt vs its matched control), but this is not present across seeds. The
experiment shows no general hard-face gain; it should not be reported as
successful fine-tuning.

### 4.1 Primary hard-face changes (3-seed means)

| Face | Control mean win% | After mean win% | Win diff | Control mean maid death% | After mean maid death% | Death diff | Note |
|---|---:|---:|---:|---:|---:|---:|---|
| `t_s_fwada` | 48.9 | 40.0 | -8.9 pt | 73.3 | 77.8 | +4.4 pt | Worse; remaining deaths are wipeouts |
| `t_s_f1` | 73.3 | 55.6 | -17.8 pt | 52.6 | 66.7 | +14.1 pt | Markedly worse |
| `t_s_ftake2` | 82.2 | 84.4 | +2.2 pt | 26.7 | 25.2 | -1.5 pt | Slight win gain, deaths slightly lower |

Per-seed primary-face win/death and death factors (cause is the arena's
responsible enemy type; the episode schema has no per-hit damage-source field):

| Face | Tag | Win% | Maid deaths | Death rate | Death eps | Wipeout | Surviving loss | Stalemate | Timeout | Win w/death | Win no death | Avg ticks | Avg dmg taken |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t_s_fwada` | control_s1 | 60.0 | 31 | 68.9% | 15 | 6 | 0 | 0 | 0 | 9 | 0 | 496.5 | 96.9 |
| `t_s_fwada` | control_s2 | 46.7 | 36 | 80.0% | 14 | 8 | 0 | 0 | 0 | 6 | 1 | 531.8 | 106.6 |
| `t_s_fwada` | control_s3 | 40.0 | 32 | 71.1% | 14 | 9 | 0 | 0 | 0 | 5 | 1 | 466.5 | 99.9 |
| `t_s_fwada` | after_s1 | 33.3 | 37 | 82.2% | 14 | 10 | 0 | 0 | 0 | 4 | 1 | 551.5 | 107.9 |
| `t_s_fwada` | after_s2 | 40.0 | 36 | 80.0% | 15 | 9 | 0 | 0 | 0 | 6 | 0 | 522.3 | 107.6 |
| `t_s_fwada` | after_s3 | 46.7 | 32 | 71.1% | 14 | 8 | 0 | 0 | 0 | 6 | 1 | 477.3 | 96.1 |
| `t_s_f1` | control_s1 | 86.7 | 22 | 48.9% | 12 | 2 | 0 | 0 | 0 | 10 | 3 | 440.5 | 102.9 |
| `t_s_f1` | control_s2 | 60.0 | 27 | 60.0% | 13 | 6 | 0 | 0 | 0 | 7 | 2 | 414.5 | 107.0 |
| `t_s_f1` | control_s3 | 73.3 | 22 | 48.9% | 11 | 4 | 0 | 0 | 0 | 7 | 4 | 513.2 | 99.2 |
| `t_s_f1` | after_s1 | 40.0 | 34 | 75.6% | 13 | 9 | 0 | 0 | 0 | 4 | 2 | 470.1 | 120.0 |
| `t_s_f1` | after_s2 | 66.7 | 28 | 62.2% | 14 | 5 | 0 | 0 | 0 | 9 | 1 | 458.3 | 111.5 |
| `t_s_f1` | after_s3 | 60.0 | 28 | 62.2% | 13 | 6 | 0 | 0 | 0 | 7 | 2 | 485.3 | 112.6 |
| `t_s_ftake2` | control_s1 | 80.0 | 15 | 33.3% | 9 | 2 | 0 | 0 | 1 | 6 | 6 | 1183.2 | 110.7 |
| `t_s_ftake2` | control_s2 | 80.0 | 12 | 26.7% | 9 | 1 | 0 | 2 | 2 | 6 | 6 | 1249.1 | 135.5 |
| `t_s_ftake2` | control_s3 | 86.7 | 9 | 20.0% | 5 | 1 | 0 | 1 | 1 | 3 | 10 | 953.2 | 97.5 |
| `t_s_ftake2` | after_s1 | 80.0 | 11 | 24.4% | 7 | 2 | 0 | 1 | 1 | 4 | 8 | 1058.1 | 109.9 |
| `t_s_ftake2` | after_s2 | 86.7 | 14 | 31.1% | 8 | 1 | 0 | 0 | 1 | 6 | 7 | 1118.3 | 109.3 |
| `t_s_ftake2` | after_s3 | 86.7 | 9 | 20.0% | 5 | 2 | 0 | 0 | 0 | 3 | 10 | 953.3 | 85.0 |

### 4.2 Secondary hard-focus faces and 0% faces

| Face | Control mean win% | After mean win% | Win diff | Control death% | After death% | Death diff |
|---|---:|---:|---:|---:|---:|---:|
| `tm26a` | 91.1 | 95.6 | +4.4 | 33.3 | 24.4 | -8.9 |
| `t_s_f2` | 100.0 | 100.0 | 0.0 | 23.7 | 17.0 | -6.7 |
| `tm26c` | 100.0 | 100.0 | 0.0 | 8.1 | 4.4 | -3.7 |
| `roflauncher` | 100.0 | 100.0 | 0.0 | 11.9 | 16.3 | +4.4 |
| `heli` | 97.8 | 100.0 | +2.2 | 14.8 | 6.7 | -8.1 |
| `t_s_ffloat` | 100.0 | 100.0 | 0.0 | 8.9 | 10.4 | +1.5 |
| `t_s_ftake3` | 0.0 | 0.0 | 0.0 | 100.0 | 99.3 | -0.7 |
| `t_s_f_sky1` | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 | 0.0 |
| `t_s_f_sky2` | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 | 0.0 |
| `t_s_f_sky3` | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 | 0.0 |
| `t_s_ftank` | 0.0 | 0.0 | 0.0 | 100.0 | 97.8 | -2.2 |
| `t_s_fkinzhal` | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 | 0.0 |
| `tank1` | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 | 0.0 |
| `tank2` | 0.0 | 0.0 | 0.0 | 98.5 | 100.0 | +1.5 |

The 0% faces remained 0% (secondary indicators only; not focus-training
targets). Full per-map win/death/factor tables for all 33 faces are in
`docs/hard-focus-results.json` under `per_map_death_stats`.

### 4.3 Normal-29 death aggregate

| Condition | Maid deaths | Maid death rate | Death episodes | Wipeout losses | Surviving losses | Stalemates | Timeouts | Win w/death | Win no death | Avg ticks | Avg dmg taken |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Control s1 | 291 | 22.30% | 134 | 71 | 0 | 1 | 2 | 62 | 300 | 288.9 | 52.7 |
| Control s2 | 325 | 24.90% | 152 | 77 | 0 | 2 | 2 | 73 | 283 | 309.5 | 56.0 |
| Control s3 | 298 | 22.84% | 135 | 76 | 0 | 1 | 1 | 58 | 300 | 290.7 | 53.0 |
| Continued s1 | 308 | 23.60% | 134 | 81 | 0 | 2 | 2 | 51 | 301 | 290.5 | 52.6 |
| Continued s2 | 299 | 22.91% | 130 | 75 | 0 | 1 | 2 | 53 | 305 | 293.3 | 51.8 |
| Continued s3 | 286 | 21.92% | 123 | 76 | 0 | 0 | 0 | 47 | 312 | 281.3 | 51.1 |

Death factors are dominated by wipeout losses; `surviving_losses` is 0
everywhere. There is no per-hit damage-source attribution in the episode
schema, so death cause is recorded by responsible enemy/arena type and the
outcome/attrition factor above.

## 5. Option coverage (evaluation decision logs)

Greedy selected share of the K=4 options and mean policy probabilities; no
condition collapsed to a single option (threshold >=90% share).

| Tag | Decisions | Selected share (o0/o1/o2/o3) | Mean prob (o0/o1/o2/o3) | Collapsed? |
|---|---:|---|---|---|
| control_s1 | 39083 | 55.3 / 4.1 / 38.6 / 1.9% | 28.3 / 23.7 / 26.2 / 21.8% | No |
| control_s2 | 40642 | 35.1 / 22.8 / 40.8 / 1.2% | 26.8 / 26.0 / 25.6 / 21.5% | No |
| control_s3 | 32205 | 50.5 / 9.5 / 36.8 / 3.2% | 28.0 / 25.3 / 25.6 / 21.1% | No |
| after_s1 | 35158 | 33.0 / 14.1 / 49.5 / 3.3% | 26.4 / 24.2 / 27.0 / 22.4% | No |
| after_s2 | 37108 | 38.9 / 18.2 / 37.9 / 5.1% | 26.2 / 25.3 / 25.2 / 23.3% | No |
| after_s3 | 32267 | 9.4 / 34.9 / 39.2 / 16.5% | 24.1 / 25.7 / 25.9 / 24.4% | No |

Continued training shifted greedy option usage on some seeds (notably seed 3
toward options 1/3) but did not collapse any option. Option usage remains
skewed by state cluster as in the previous report; per-cluster tables are in
`docs/hard-focus-results.json` under `option_coverage`.

## 6. Verification and constraints

- Candidate A SHA256 before and after:
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720` (unchanged).
- No Java or policy source changes were made; the starting checkpoints and
  pre-existing v8 / OG-PPO evaluation artifacts were not overwritten. New
  training/evaluation worlds `run/hard_focus_world`,
  `run/hard_focus_eval_world` and their `E:\code\TLMNN-exp2` copies were
  created; previous worlds were left untouched.
- After evaluation both servers were stopped, no Java processes were left,
  and `run/server.properties` plus the `TLMNN-exp2` `server.properties` were
  restored to `level-name=entropy_world` from backups under
  `run/hard_focus_results/`.
- `main` was not merged. Branch `exp/hard-focus-c` push is over SSH. No web
  search/fetch was used. Total experiment wall time from the pre-registration
  commit to evaluation completion was about 1 h 45 min, within the 4 h budget.
- Runtime scripts: `run/hard_focus_train.py`, `run/hard_focus_phase.py`,
  `run/hard_focus_eval_prep.py`, `run/hard_focus_eval_A.ps1`,
  `run/hard_focus_eval_B.ps1`, `run/hard_focus_finalize.py`.
