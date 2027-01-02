# Commander inference Stage 4 report (MSI worker: Arms A and D)

- Date: 2027-01-02
- Work tree: `C:\code\TLMNN-par-a`, branch `exp/stage4ad-msi`
- Pre-registration: `docs/commander-inference-stage4ad-preregistration.md`
  (committed before any Stage 4 A/D closed-loop result was collected).
- Baseline/control: candidate A (`run/commander_weights2.json`, SHA256
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`), kept
  untouched and re-evaluated as the paired same-session control
  (`run/stage4ad_control.json`).
- Parallel split: MSI ran arms A and D here; MSI arms B/C were reported earlier
  in `docs/commander-inference-stage4-report.md`. No A/D result was observed
  before the pre-registration commit.

## Pre-registered designs

### Arm A: engage logit halving + improved availability mask

Base weights are the Stage 2 method-A v7 weights (`run/stage3_halve_s1..s3.json`
configuration, `stall_break_engage.engage_logit_scale = 0.5`) plus the improved
availability mask (`weapon_availability_mask=true`,
`weapon_availability_mask_mode="armed_no_retreat"`):

1. `engage-ranged` is masked only when no carried ranged weapon has usable
   ammo, ignoring target distance and attack cooldown
   (`CommanderNn2Features.buildCarriedWeaponPresence`). This removes the
   Stage 3 M1 over-suppression that masked ranged use during range/cooldown
   states and drove retreat share to ~70%.
2. `engage` keeps the legacy melee-ready availability requirement
   (`avail_melee`).
3. Anti-retreat-escape fallback: if this mask blocks the highest-logit role and
   that role is `engage` or `engage-ranged`, `retreat` is deferred while any
   non-retreat role remains allowed; if retreat is the only allowed role it is
   still used.

All other stall-break behavior, features, masks, and roles are unchanged.
Config copies are `run/stage4ad_a_s1..s3.json`.

### Arm D: engage logit halving strength sweep 0.35 / 0.65

Same Stage 2 method-A weights and stall-break configuration as Stage 3 M2,
with `engage_logit_scale = 0.35` (`run/stage4ad_d35_s1..s3.json`) or `0.65`
(`run/stage4ad_d65_s1..s3.json`) and no availability mask. Both strengths and
all seeds were fixed before evaluation; no post-hoc retuning was performed.

## Evaluation

Ran 2027-01-02 11:29-14:27 on the dedicated server in one session: world
`run/stage01_world`, fresh z regions 437000-446000 (one per phase),
`arena row tier1` (33 faces), quota 15 completed episodes per face (495 per
policy), first 15 per face analyzed, greedy 40-tick decisions, 2000-tick
duration cap, stall breaker enabled during evaluation, then configs restored.
All ten phases reached full quota (minimum per-face count 15; 495/495 analyzed
each) before the wall-clock cutoff. Afterwards
`commander_stall_breaker_enabled=false` and `level-name=world` were restored
in both config copies, no Java process remained, and candidate A still has
SHA256 `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`.
Phase order was control, A seeds 1-3, D 0.35 seeds 1-3, D 0.65 seeds 1-3.

### Closed-loop results (fixed-condition tier-1 evaluation)

| Policy | normal-29 macro | all-33 macro | tank-4 | ftake2 | ftake3 | engage_melee% | retreat% | deaths | deaths/ep | stalemate | timeout | completions | elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control (candidate A) | 80.23% ±0.72 | 70.51% | 0.00% | 3/15 | 0/15 | 0.77% | 29.73% | 482 | 0.974 | 12 | 0 | 495/495 | 1163s |
| a_s1 | 80.92% ±0.77 | 71.11% | 0.00% | 5/15 | 0/15 | 0.26% | 23.69% | 472 | 0.954 | 11 | 0 | 495/495 | 1123s |
| a_s2 | 81.84% ±0.69 | 71.92% | 0.00% | 6/15 | 0/15 | 0.54% | 25.83% | 461 | 0.931 | 8 | 0 | 495/495 | 1237s |
| a_s3 | 81.38% ±0.75 | 71.52% | 0.00% | 8/15 | 0/15 | 0.65% | 25.05% | 472 | 0.954 | 6 | 0 | 495/495 | 1078s |
| d35_s1 | 80.92% ±0.71 | 71.11% | 0.00% | 3/15 | 0/15 | 1.00% | 23.42% | 460 | 0.929 | 12 | 0 | 495/495 | 1243s |
| d35_s2 | 82.76% ±0.72 | 72.73% | 0.00% | 13/15 | 0/15 | **4.07%** | 26.40% | 474 | 0.958 | 3 | 0 | 495/495 | 952s |
| d35_s3 | 82.07% ±0.67 | 72.12% | 0.00% | 13/15 | 0/15 | **4.79%** | 23.49% | 492 | 0.994 | 1 | 0 | 495/495 | 941s |
| d65_s1 | 81.15% ±0.76 | 71.31% | 0.00% | 11/15 | 0/15 | **4.24%** | 24.25% | 487 | 0.984 | 2 | 0 | 495/495 | 952s |
| d65_s2 | 80.69% ±0.83 | 70.91% | 0.00% | 10/15 | 0/15 | **4.63%** | 25.76% | 489 | 0.988 | 3 | 1 | 495/495 | 993s |
| d65_s3 | 81.15% ±0.78 | 71.31% | 0.00% | 13/15 | 0/15 | **4.38%** | 24.98% | 487 | 0.984 | 1 | 0 | 495/495 | 881s |

Paired comparisons against the same-session control:

| Policy | normal-29 diff (pt) | SE (pt) | z | p (two-sided) | 95% CI (pt) | ftake2 | engage diff | deaths diff | completions | Gate result |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| a_s1 | +0.69 | 1.06 | +0.65 | 0.5147 | [-1.39, +2.77] | 5/15 | -0.51 pt | -10 | 495/495 | **PASS** |
| a_s2 | +1.61 | 1.00 | +1.61 | 0.1077 | [-0.35, +3.57] | 6/15 | -0.23 pt | -21 | 495/495 | **PASS** |
| a_s3 | +1.15 | 1.04 | +1.10 | 0.2698 | [-0.89, +3.19] | 8/15 | -0.13 pt | -10 | 495/495 | **PASS** |
| d35_s1 | +0.69 | 1.01 | +0.68 | 0.4951 | [-1.29, +2.67] | 3/15 | +0.23 pt | -22 | 495/495 | **PASS** |
| d35_s2 | +2.53 | 1.02 | +2.48 | 0.0130 | [+0.53, +4.53] | 13/15 | +3.30 pt | -8 | 495/495 | **FAIL (engage rate)** |
| d35_s3 | +1.84 | 0.99 | +1.87 | 0.0622 | [-0.10, +3.78] | 13/15 | +4.02 pt | +10 | 495/495 | **FAIL (engage rate)** |
| d65_s1 | +0.92 | 1.05 | +0.88 | 0.3805 | [-1.14, +2.98] | 11/15 | +3.47 pt | +5 | 495/495 | **FAIL (engage rate)** |
| d65_s2 | +0.46 | 1.10 | +0.42 | 0.6762 | [-1.70, +2.62] | 10/15 | +3.85 pt | +7 | 495/495 | **FAIL (engage rate)** |
| d65_s3 | +0.92 | 1.07 | +0.86 | 0.3880 | [-1.18, +3.02] | 13/15 | +3.61 pt | +5 | 495/495 | **FAIL (engage rate)** |

Gate criteria: normal-29 >= control - 1.0 pt; ftake2 >= 1/15; engage_melee
share <= 5.0% and <= control + 3.0 pt (control 0.77%, band ceiling 3.77%);
deaths <= control + 50; all 495 episodes completed.

### Verdict

- **Arm A (halve + improved availability mask): PASS all gate criteria on all
  three seeds.** Normal-29 improved +0.69 to +1.61 pt, ftake2 rose to 5-8/15,
  engage stayed inside the band (0.26-0.65%, below control 0.77%), retreat
  stayed near control (~24-26%, not the ~70% of Stage 3 M1), deaths were lower
  than control on all seeds, and completions were 495/495. Per the
  pre-registration Arm A is an adoptable candidate; candidate A's weights and
  config remain untouched and actual promotion/merge is left to Kitano's
  decision. The normal-29 point estimates favor seed 2 (81.84%, +1.61 pt,
  ftake2 6/15) and seed 3 (81.38%, +1.15 pt, ftake2 8/15).
- **Arm D (0.35/0.65 sweep): REJECT.** Only `d35_s1` passed all criteria.
  `d35_s2`/`d35_s3` reached 4.07%/4.79% engage (+3.30/+4.02 pt) and `d65_s1..s3`
  4.24-4.63% (+3.47 to +3.85 pt); all failed the control + 3.0 pt engage-rate
  band (ceiling 3.77%) despite strong ftake2 (10-13/15) and normal-29 gains.
  The 0.35/0.65 sweep therefore still shows the seed-dependent engage-rate
  calibration seen in Stage 3 M2, unlike Arm A's selective availability mask.
- Candidate A remains the unchanged production baseline.

## Unverified scope and next steps

- Only the fixed-condition tier-1 arena protocol was evaluated on MSI; real
  gameplay, other loadouts/modes/difficulties, and desktop-side runs are not
  covered here.
- Arm A's improved mask was not separately ablated from the 0.5 halving in this
  session; the combined pre-registered configuration is what passed.

## Artifacts

- Code: `src/main/java/com/bigmoon77/maidmind/commander/NeuralCommander2.java`
  (`weapon_availability_mask_mode`), `CommanderNn2Features.java`
  (`buildCarriedWeaponPresence`), `docs/architecture.md`,
  `docs/commander_commands.md`.
- Weights/configs (copies only; candidate A untouched):
  `run/stage4ad_control.json`, `run/stage4ad_a_s1..s3.json`,
  `run/stage4ad_d35_s1..s3.json`, `run/stage4ad_d65_s1..s3.json`.
- Evaluation/analysis: `C:\AIWorkspace\stage4ad_eval.py`,
  `stage4ad_analyze.py`, `stage4ad_eval_phases.json`,
  `stage4ad_eval_driver.log`, `stage4ad_eval_commands.log`,
  `stage4ad_eval_server.log`, `stage4ad_eval_arena_result.json`,
  `stage4ad_eval_adoption.json`, `stage4ad_analyze_out.txt`, per-phase stats
  snapshots in `run/stage4ad_eval_*`, decision logs
  `C:\AIWorkspace\stage4ad_{a,d35,d65}_s{1,2,3}_log.jsonl`.
