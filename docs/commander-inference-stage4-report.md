# Commander inference Stage 4 report (MSI worker: arms B and C)

- Date: 2027-01-02
- Work tree: `C:\code\TLMNN-par-a`, branch `exp/stage4-msi-cb`
- Pre-registration: `docs/commander-inference-stage4-preregistration.md`
  (committed before any Stage 4 closed-loop result was collected).
- Baseline: candidate A (`run/commander_weights2.json`, SHA256
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`),
  kept untouched and re-evaluated as the paired same-session control.
- Parallel split: MSI executed arms **C** (own proposal: additive engage-logit
  penalty) and **B** (distillation of the passing Stage 3 seed-1 teacher).
  Desktop arms A/D are not part of this report. No Stage 4 result from any
  arm was observed before the pre-registration commit.

## Pre-registered designs

### Arm C: additive post-bonus engage logit penalty

Stage 3's `engage_logit_scale=0.5` failed seeds 2-3 because multiplying a
large learned hidden logit by 0.5 still left it large. Arm C keeps the same
externally trained Stage 2 method-A weights and replaces the multiplier with
an additive penalty after the stall-break bonus:
`logit_engage = (logit_engage + 30) - engage_logit_penalty` (scale absent =
1.0). Per-seed penalties were frozen once, using only the already-recorded
Stage 3 `halve_s1..s3` decision logs, to target ~2.5% replay-predicted engage
decision share: seed 1 `3.25`, seed 2 `7.5`, seed 3 `16.0`. The replay of the
old scale-0.5 rule reproduced logged roles on 99.8-100.0% of decisions and
logged engage shares within 0.1 pt. Stage 4 closed-loop data was not used for
calibration.

Implementation: optional `stall_break_engage.engage_logit_penalty` (finite
non-negative, default `0.0`) in `NeuralCommander2`, applied after the bonus
and before the optional scale; all other stall-break behavior, masks,
features, and roles are unchanged.

### Arm B: distillation of the Stage 3 seed-1 teacher

Teacher: `run/stage3_halve_s1.json` (passing Stage 3 policy, 2.76% engage,
normal-29 82.53%, ftake2 12/15). Teacher behavior data:
`C:\AIWorkspace\stage3_halve_s1_log.jsonl` (39,151 decisions, 2,191 logged
episode keys; all rows used). Three student seeds initialized from candidate
A's v5 weights expanded to v7 with zero appended rows, trained with the
Stage 2 hyperparameters (12 epochs, lr 5e-4, batch 256, destination weight
5) and seed-specific episode bootstrap. Students were deployed with the
teacher's stall configuration (`engage_logit_scale=0.5`). Held-out
teacher-forced role accuracy was 97.7-98.0%; per-role engage accuracy was only
52.6-57.7% (405/463/377 held-out engage rows).

## Evaluation

Ran 2027-01-02 07:16-09:25 on the dedicated server in one session:
world `run/stage01_world`, fresh z regions 430000-436000 (one per phase),
`arena row tier1` (33 faces), quota 15 completed episodes per face (495 per
policy), first 15 per face analyzed, greedy 40-tick decisions, 2000-tick
duration cap, stall breaker enabled during evaluation, then configs restored.
All seven phases reached full quota (minimum per-face count 15; 495/495
analyzed each). Afterwards `commander_stall_breaker_enabled=false` and
`level-name=world` were restored in both config copies, no Java process
remained, and candidate A still has SHA256
`F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`.
Phases ran in pre-registered order: control, C seeds 1-3, B seeds 1-3, so the
wall-clock cutoff for optional B was not reached.

### Closed-loop results (fixed-condition tier-1 evaluation)

| Policy | normal-29 macro | all-33 macro | tank-4 | ftake2 | ftake3 | engage_melee% | retreat% | deaths | deaths/ep | stalemate | timeout | completions | elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control (candidate A) | 78.62% ±0.62 | 69.09% | 0.00% | 0/15 | 0/15 | 0.74% | 29.86% | 483 | 0.976 | 15 | 0 | 495/495 | 1323s |
| c_s1 (penalty 3.25) | 80.69% ±0.73 | 70.91% | 0.00% | 11/15 | 0/15 | 2.24% | 24.28% | 497 | 1.004 | 3 | 0 | 495/495 | 1058s |
| c_s2 (penalty 7.5) | 80.69% ±0.69 | 70.91% | 0.00% | 3/15 | 0/15 | 0.42% | 25.41% | 471 | 0.952 | 11 | 0 | 495/495 | 1264s |
| c_s3 (penalty 16.0) | 80.23% ±0.73 | 70.51% | 0.00% | 4/15 | 0/15 | 0.61% | 25.93% | 487 | 0.984 | 11 | 0 | 495/495 | 1294s |
| b_s1 (distilled) | 81.84% ±0.71 | 71.92% | 0.00% | 13/15 | 0/15 | **4.52%** | 23.71% | 497 | 1.004 | 1 | 0 | 495/495 | 778s |
| b_s2 (distilled) | 82.99% ±0.70 | 72.93% | 0.00% | 11/15 | 0/15 | **4.35%** | 22.82% | 468 | 0.945 | 3 | 0 | 495/495 | 978s |
| b_s3 (distilled) | 81.15% ±0.71 | 71.31% | 0.00% | 13/15 | 0/15 | **4.24%** | 22.85% | 503 | 1.016 | 1 | 0 | 495/495 | 891s |

Paired comparisons against the same-session control:

| Policy | normal-29 diff (pt) | SE (pt) | z | p (two-sided) | 95% CI (pt) | ftake2 | engage diff | deaths diff | completions | Gate result |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| c_s1 | +2.07 | 0.95 | +2.17 | 0.0300 | [+0.20, +3.94] | 11/15 | +1.50 pt | +14 | 495/495 | **PASS** |
| c_s2 | +2.07 | 0.93 | +2.23 | 0.0256 | [+0.25, +3.89] | 3/15 | -0.31 pt | -12 | 495/495 | **PASS** |
| c_s3 | +1.61 | 0.96 | +1.68 | 0.0927 | [-0.27, +3.49] | 4/15 | -0.13 pt | +4 | 495/495 | **PASS** |
| b_s1 | +3.22 | 0.94 | +3.42 | 0.0006 | [+1.37, +5.07] | 13/15 | +3.78 pt | +14 | 495/495 | **FAIL (engage rate)** |
| b_s2 | +4.37 | 0.93 | +4.67 | <0.0001 | [+2.54, +6.20] | 11/15 | +3.62 pt | -15 | 495/495 | **FAIL (engage rate)** |
| b_s3 | +2.53 | 0.94 | +2.68 | 0.0073 | [+0.68, +4.38] | 13/15 | +3.50 pt | +20 | 495/495 | **FAIL (engage rate)** |

Gate criteria: normal-29 >= control - 1.0 pt; ftake2 >= 1/15; engage_melee
share <= 5.0% and <= control + 3.0 pt (control 0.74%, band ceiling 3.74%);
deaths <= control + 50; all 495 episodes completed.

### Verdict

- **Arm C (additive engage-logit penalty): PASS all gate criteria on all three
  seeds.** Normal-29 improved +1.61 to +2.07 pt, ftake2 left zero wins on all
  seeds (3-11/15), engage stayed inside the band (0.42-2.24%, all below the
  3.74% ceiling), deaths and completions were preserved. Closed-loop engage
  shares were lower than the 2.5% replay target on seeds 2-3 because the
  trajectory distribution changed, but every seed passed. Per the
  pre-registration Arm C is an adoptable candidate; candidate A's weights and
  config remain untouched, and actual promotion/merge is left to Kitano's
  decision. The passing configuration uses seed-1 weights for the strongest
  rare-face result (ftake2 11/15, engage 2.24%, normal-29 +2.07 pt).
- **Arm B (distillation of Stage 3 seed-1 teacher): REJECT.**
  Teacher-forced distillation produced the largest normal-29 gains
  (+2.53 to +4.37 pt) and ftake2 11-13/15, with deaths/completions intact,
  but all three seeds exceeded the engage-rate band (+3.50 to +3.78 pt;
  engage 4.24-4.52%) and failed the gate. Per the pre-registration no
  post-hoc strength retuning or replacement seeds were run. The weak
  per-role engage accuracy (53-58%) and the higher closed-loop engage share
  than the teacher (2.76%) indicate distillation shifted the engage logit
  scale/calibration even with the teacher's scale-0.5 configuration, echoing
  the Stage 3 seed-sensitivity finding.
- Candidate A remains the unchanged production baseline.

## Unverified scope and next steps

- Only the fixed-condition tier-1 arena protocol was evaluated on MSI; real
  gameplay, other loadouts/modes/difficulties and desktop arms A/D are not
  covered here.
- Arm C required per-seed offline calibration of the penalty because the
  learned hidden logits differ in scale across seeds. A seed-independent
  bound would need a separate pre-registered experiment.
- Arm B's high win-rate gain suggests the distilled role distribution is
  useful, but its engage calibration must be addressed by a pre-registered
  suppression method rather than tuning this run's results.

## Artifacts

- Code: `src/main/java/com/bigmoon77/maidmind/commander/NeuralCommander2.java`
  (optional `stall_break_engage.engage_logit_penalty`), `docs/architecture.md`,
  `docs/commander_commands.md`,
  `tools/commander/train_stage4_distill.py`,
  `tools/commander/test_train_stage4_distill.py`,
  `C:\AIWorkspace\stage4_penalty_calib.py` (offline replay calibration).
- Weights/configs (copies only; candidate A untouched):
  `run/stage4_control.json`, `run/stage4_c_s1..s3.json`,
  `run/stage4_b_s1..s3.json`, `run/stage4_b_train_summary.json`.
- Evaluation/analysis: `C:\AIWorkspace\stage4_eval.py`,
  `stage4_eval_phases.json`, `stage4_eval_driver.log`,
  `stage4_eval_commands.log`, `stage4_eval_server.log`,
  `stage4_eval_arena_result.json`, `stage4_eval_adoption.json`,
  `stage4_analyze_out.txt`, per-phase stats snapshots in
  `run/stage4_eval_*`, decision logs
  `C:\AIWorkspace\stage4_{c,b}_s{1,2,3}_log.jsonl`.
