# OG-PPO desktop experiment report (C + adaptive cell refinement)

- Date: 2027-01-02 (evaluation completed 2027-01-03 00:20 JST)
- Branch: `exp/ogppo-c` from `origin/exp/cell-refine` `2d575a0`
- Pre-registration: `docs/ogppo-preregistration.md` (committed before any
  OG-PPO closed-loop evaluation; pre-evaluation learning-rate amendment
  committed as `000099a` with no evaluation data observed)
- Results JSON: `docs/ogppo-results.json`
- Control weights: reconstructed C+refinement checkpoint
  `run/ogppo_results/ogppo_c_s1.json` (no OG-PPO learning); candidate A
  `run/commander_weights2_candidate_a.json` unchanged, SHA256
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`

## 1. Initial policy note

The MSI `run/cell_refine_c_s*.json` files were local untracked files and were
not present in the fetched `exp/cell-refine` branch or the desktop work tree.
Following the assignment to use C+refinement as the desktop initial policy, I
reconstructed it locally from the documented Stage-2 method-A recipe before any
OG-PPO evaluation:

- Teacher: candidate A expanded to v7 with eight zero input rows, greedy
  300 s rollout on the 33-arena tier1 row with a decision log. 571 episodes
  (446 wins), 8,636 winning-episode decisions.
- Stage-2 BC: `tools/commander/train_stage2.py`, seed 1, 12 epochs, lr
  5e-4, batch 256, destination weight 5.0; held-out role accuracy 97.20%
  (similar to the original report's 97.59%).
- Arm C + refinement copy: `adaptive_cell_refinement=true`,
  `weapon_availability_mask=false`, `stall_break_engage.engage_logit_penalty
  = 3.25`, schema v7 (117 inputs), 4 roles, 128 hidden units.

This is a documented reconstruction, not the exact MSI checkpoint; the
control and all three OG-PPO seeds use this same initial checkpoint.

## 2. Implemented OG-PPO

### 2.1 Option head and zero-gated low-rank corrections

- `NeuralCommander2` loads an optional `ogppo` JSON block: K=4 options, rank 2,
  option weights/bias, scalar option gate, and low-rank factors for the role
  head and destination head (role + destination-x/z outputs).
- Option logits are computed from the last hidden layer. The selected option's
  correction (`gate * (h @ U_h @ V_h[option])`) is added to role logits and
  destination means before the existing stall-breaker, availability mask,
  fallback, and destination clipping logic.
- The option gate is initialized to exactly 0.0. A Python unit test confirms
  base and option-corrected role logits/destination means are bit-identical at
  gate 0 and after reload. Java loads legacy weights without an `ogppo` block
  unchanged.
- Greedy inference chooses the argmax option and applies its gated correction;
  training rollouts sample the option from a 0.2 uniform mixture.
- Trajectory and policy-data logs now record the selected option, option
  log-probability, and the complete input feature vector (`inputFeatures`).
  Existing reward, mask, and sequence/order safety validation are untouched.

### 2.2 Trainer (`tools/commander/train_ogppo_nn2.py`)

- Full behavior log-probability is the sum of option + conditional role +
  destination Gaussian log-probabilities; PPO clipping uses that complete
  ratio.
- Reward v1 unchanged; GAE gamma 0.99/lambda 0.95; clip 0.15; epochs 12;
  batch 256; actor lr 5e-4; gate lr 5e-3; value lr 3e-4; entropy beta 0.05
  on option and role distributions; KL anchor coefficient 0.01 toward the
  initial checkpoint (role, destination, option); option load-balancing
  penalty coefficient 0.1 (`KL(mean option probability || uniform)`).
- State clusters: 8 k-means clusters from observation-only summaries (health
  ratio, nearest-enemy distance, enemy count, current cover exposure,
  escape/movement viability proxy, recent damage taken). Map/face IDs are not
  used in clusters or model inputs. Minibatches are stratified round-robin
  across clusters. Per-cluster trials/usage and option-cluster mutual
  information are recorded.

### 2.3 Training run

One fresh 300 s stochastic rollout from the gate-0 initial checkpoint on the
tier1 row (option epsilon 0.2, role temperature 1.0, destination sigma 0.15,
seed 202): 629 episodes, 4,661 trajectory rows, 12,577 transitions (1,884
maid trajectories), all with option log-probability. All three PPO seeds used
this same rollout and initial checkpoint.

| Seed | Gate initial -> final | Role KL vs ref | Dest KL vs ref | Option KL vs ref | Role entropy | Option entropy | Load-balance KL | Clip frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.000 -> +0.0833 | 0.00080 | 0.0255 | 0.00137 | 0.1581 | 1.3752 | 0.0054 | 0.370 |
| 2 | 0.000 -> +0.0926 | 0.00076 | 0.0257 | 0.00149 | 0.1575 | 1.3753 | 0.0053 | 0.365 |
| 3 | 0.000 -> -0.0921 | 0.00080 | 0.0256 | 0.00173 | 0.1595 | 1.3749 | 0.0054 | 0.375 |

(Training summary files store `option_gate_initial` as the first post-step
value; the saved initial checkpoint and saved weights have gate 0.0 before
training. Final gates are from the saved trained checkpoints.) Policy ratios
were near 1 (0.996-0.997) and all parameters stayed finite.

## 3. Closed-loop evaluation

Protocol: 33-arena tier1 row, quota 15 completed episodes per face (495 per
condition), first 15 per face, greedy NN2, 40-tick decisions, 2000-tick cap,
stall breaker enabled. Control and seed 1 ran on the desktop server world;
seeds 2 and 3 ran in the same evaluation window on an identical copy of the
fresh world/server on port 25580. The unrelated unified-policy worker was
disabled in both fresh evaluation worlds so commander performance was not
perturbed by background unified-policy training. All 495 episodes completed
for every condition.

### 3.1 Gate results

| Condition | Normal-29 macro | Diff vs control | ftake2 | engage_melee % | Diff vs control | Engage total % | Retreat % | 495/495 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Control (C + refinement, no OG-PPO) | 81.38% | - | 12/15 | 4.65% | - | 58.80% | 23.14% | yes | - |
| OG-PPO seed 1 | 80.46% | -0.92 pt | 10/15 | 4.68% | +0.03 pt | 57.97% | 20.68% | yes | **PASS** |
| OG-PPO seed 2 | 82.07% | +0.69 pt | 10/15 | 4.48% | -0.17 pt | 57.68% | 22.60% | yes | **PASS** |
| OG-PPO seed 3 | 81.61% | +0.23 pt | 13/15 | 4.39% | -0.26 pt | 57.35% | 20.04% | yes | **PASS** |
| OG-PPO mean | 81.38% | 0.00 pt | 11.0/15 | 4.52% | -0.13 pt | 57.66% | 21.11% | - | - |

Gate thresholds: normal-29 >= 80.38%, ftake2 >= 1/15, engage_melee <= 7.65%,
completions = 495. **All three OG-PPO seeds pass all gate items.** Seed 1 is
close to the -1 pt boundary (-0.92 pt). Mean normal-29 is unchanged relative
to control; all33 macro is 71.52% control vs 70.71/72.12/71.72% for seeds
1/2/3. Engage-melee and total engage shares stayed near or below control.
The OG-PPO edit is small (gate ~0.08-0.09 on a base checkpoint): closed-loop
differences are correspondingly modest and partly within run variance.

### 3.2 Per-map death rates and factors (normal-29 aggregate)

Death rate is maid deaths / (3 * episodes); factors are outcome/attrition
categories from episode rows (the episode schema has no per-hit damage source
attribution; map/enemy type supplies the responsible enemy category).

| Condition | maid deaths | maid death rate | death episodes | wipeout losses | surviving losses | stalemates | timeouts | win with deaths | win no deaths | avg ticks | avg dmg taken |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | 304 | 23.30% | 133 | 79 | 0 | 2 | 2 | 52 | 302 | 296.5 | 53.1 |
| Seed 1 | 312 | 23.91% | 136 | 83 | 0 | 2 | 2 | 51 | 299 | 293.5 | 53.8 |
| Seed 2 | 301 | 23.07% | 135 | 74 | 0 | 4 | 4 | 57 | 300 | 292.3 | 51.9 |
| Seed 3 | 305 | 23.37% | 138 | 78 | 0 | 2 | 2 | 58 | 297 | 299.8 | 54.2 |

Focus faces (full per-map table in `docs/ogppo-results.json`):

| Face | Condition | Win% | Maid deaths | Death rate | Death eps | Wipeout | Stalemate | Timeout | Win w/death | Win no death | Avg ticks | Avg dmg taken |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t_s_fwada` | Control | 26.7 | 37 | 82.2% | 13 | 11 | 0 | 0 | 2 | 2 | 494.7 | 108.8 |
| `t_s_fwada` | Seed 1 | 33.3 | 37 | 82.2% | 15 | 10 | 0 | 0 | 5 | 0 | 491.3 | 110.3 |
| `t_s_fwada` | Seed 2 | 53.3 | 31 | 68.9% | 13 | 7 | 0 | 0 | 6 | 2 | 505.3 | 99.5 |
| `t_s_fwada` | Seed 3 | 40.0 | 34 | 75.6% | 14 | 9 | 0 | 0 | 5 | 1 | 417.5 | 102.3 |
| `t_s_f1` | Control | 53.3 | 31 | 68.9% | 14 | 7 | 0 | 0 | 7 | 1 | 513.3 | 109.9 |
| `t_s_f1` | Seed 1 | 53.3 | 28 | 62.2% | 12 | 7 | 0 | 0 | 5 | 3 | 457.9 | 109.7 |
| `t_s_f1` | Seed 2 | 73.3 | 24 | 53.3% | 12 | 4 | 0 | 0 | 8 | 3 | 441.3 | 102.0 |
| `t_s_f1` | Seed 3 | 46.7 | 30 | 66.7% | 13 | 8 | 0 | 0 | 5 | 2 | 474.8 | 113.1 |
| `t_s_ftake2` | Control | 80.0 | 12 | 26.7% | 8 | 1 | 2 | 2 | 5 | 7 | 1134.7 | 121.1 |
| `t_s_ftake2` | Seed 1 | 66.7 | 16 | 35.6% | 8 | 3 | 2 | 2 | 3 | 7 | 1177.9 | 130.8 |
| `t_s_ftake2` | Seed 2 | 66.7 | 16 | 35.6% | 10 | 2 | 3 | 3 | 5 | 5 | 1225.3 | 135.4 |
| `t_s_ftake2` | Seed 3 | 86.7 | 10 | 22.2% | 9 | 0 | 2 | 2 | 7 | 6 | 1166.8 | 109.7 |

`t_s_fwada` improved on all three seeds (control 26.7%, seeds 33.3/53.3/40.0%)
with lower or equal wipeouts on seeds 1-3; `t_s_f1` improved strongly on seed
2 (73.3%) with lower death rate on all seeds; `t_s_ftake2` was mixed (seeds
1/2 lower win rate and higher deaths, seed 3 improved to 86.7% with 0
wipeouts). `surviving_losses` remained 0 everywhere; wipeout losses dominate
deaths, with stalemates/timeouts accounting for the remaining losses.

## 4. Option coverage (evaluation decision logs)

Cluster model comes from each trained checkpoint's `ogppo.state_clusters`
(8 observation-only clusters). Evaluation decision logs contain 38,564 /
40,321 / 38,426 greedy decisions for seeds 1/2/3.

Overall (greedy argmax selected share; mean policy probability in parentheses):

| Seed | Option 0 | Option 1 | Option 2 | Option 3 | Collapsed? |
|---|---:|---:|---:|---:|---|
| 1 | 55.5% (28.3%) | 4.3% (23.7%) | 38.5% (26.2%) | 1.8% (21.8%) | No |
| 2 | 36.3% (26.9%) | 23.3% (26.1%) | 39.3% (25.5%) | 1.2% (21.5%) | No |
| 3 | 49.3% (28.0%) | 9.1% (25.3%) | 38.3% (25.7%) | 3.3% (21.0%) | No |

Per-cluster trials (seed 1 / seed 2 / seed 3) and selected usage rates:

| Cluster | Trials (s1/s2/s3) | s1 rates o0/o1/o2/o3 | s2 rates o0/o1/o2/o3 | s3 rates o0/o1/o2/o3 |
|---|---:|---|---|---|
| 0 | 11188 / 12350 / 10978 | 87.8 / 6.4 / 4.8 / 1.1% | 73.0 / 21.8 / 4.6 / 0.6% | 83.8 / 9.4 / 4.0 / 2.9% |
| 1 | 564 / 603 / 564 | 25.4 / 0.0 / 74.5 / 0.2% | 20.7 / 4.1 / 74.6 / 0.5% | 24.3 / 0.0 / 75.2 / 0.5% |
| 2 | 596 / 597 / 654 | 43.6 / 0.8 / 55.2 / 0.3% | 16.1 / 22.9 / 60.5 / 0.5% | 34.6 / 8.4 / 55.7 / 1.4% |
| 3 | 13835 / 14472 / 13397 | 60.2 / 6.4 / 29.9 / 3.5% | 26.8 / 37.3 / 33.8 / 2.1% | 50.8 / 15.4 / 27.9 / 5.9% |
| 4 | 1420 / 1361 / 1582 | 9.5 / 0.0 / 90.5 / 0.0% | 6.8 / 2.8 / 90.4 / 0.0% | 8.7 / 0.4 / 90.9 / 0.0% |
| 5 | 6859 / 6690 / 7124 | 12.7 / 0.0 / 87.3 / 0.0% | 9.6 / 2.1 / 88.3 / 0.0% | 11.7 / 0.6 / 87.7 / 0.0% |
| 6 | 1817 / 1852 / 1666 | 50.6 / 1.0 / 48.2 / 0.2% | 22.4 / 25.1 / 51.6 / 0.9% | 41.5 / 10.3 / 47.2 / 1.0% |
| 7 | 2285 / 2396 / 2461 | 40.7 / 0.8 / 55.5 / 3.0% | 14.6 / 19.7 / 61.7 / 4.0% | 37.3 / 5.1 / 52.5 / 5.2% |

No option collapsed to a single choice (dominant greedy share 55.5% / 39.3% /
49.3%; policy probabilities remain roughly balanced at 21-28% per option).
However, greedy argmax usage is clearly skewed by state cluster: option 2
dominates clusters 4/5 (~87-91%) and option 0 dominates cluster 0 (~73-88%),
while option 1 and option 3 are rarely selected by argmax despite non-trivial
policy probabilities. This is recorded as option usage skew, not full
collapse.

## 5. Verification and constraints

- Java: `.\gradlew build --offline` succeeded (Java 17).
- Python tests: commander 44 OK; dataset 30 OK; training 105 OK. The new
  zero-gate equality/full-behavior-probability/coverage tests are in
  `tools/commander/test_ogppo_nn2.py`.
- Candidate A SHA256 before and after:
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720` (unchanged).
- Existing `run/entropy_world/maidmind/unified_combat_policy_v8.pt` was not
  overwritten (size/mtime unchanged at 14,328,527 bytes / 17:02:06); OG-PPO
  artifacts use separate `ogppo` names. Evaluation ran in a fresh
  `run/ogppo_world` and a copied desktop server world; runtime commander files
  from the prior session were archived under
  `run/ogppo_results/pre_ogppo_runtime/`.
- After evaluation, both servers were stopped, no Java/Python processes were
  left, and `run/server.properties` was restored to `level-name=entropy_world`.
- `main` was not merged; experiment branch `exp/ogppo-c` push only; no web
  search/fetch was used.

## 6. Artifacts

- Pre-registration: `docs/ogppo-preregistration.md`
- Report: `docs/ogppo-report.md`
- Results JSON: `docs/ogppo-results.json`
- Code: `NeuralCommander2.java`, `tools/commander/train_ogppo_nn2.py`,
  `tools/commander/train_ppo_nn2.py`, `tools/commander/test_ogppo_nn2.py`,
  `docs/architecture.md`, `tools/README.md`
- Local raw data: `run/ogppo_results/` (teacher rollout/log, Stage-2 weights,
  OG-PPO checkpoints/summaries, eval logs, stats snapshots) and
  `E:\code\TLMNN-exp2\run\ogppo_results\` (seeds 2/3 eval results); scripts
  `run/ogppo_prepare.py`, `run/ogppo_phase.py`, `run/ogppo_eval_prep.py`,
  `run/ogppo_eval_A.ps1`, `run/ogppo_eval_B.ps1`, `run/ogppo_finalize.py`.
