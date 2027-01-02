# Commander inference A/C combat-method comparison pre-registration

- Date: 2027-01-02 (written before any A/C comparison closed-loop data was collected)
- Work tree: `C:\code\TLMNN-par-a`, branch `exp/ac-compare`
- Predecessors: `docs/commander-inference-stage4-report.md` (Arm C) and
  `docs/commander-inference-stage4ad-report.md` (Arm A).
- Baseline/control: candidate A (`run/commander_weights2.json`, SHA256
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`), kept
  untouched and re-evaluated as the paired same-session control
  (`run/ac_control.json`).

## Question

Compare the movement behavior of the two passing Stage 4 proposals side by side
with the unchanged control in one server session:

- **A**: engage logit halving plus improved availability mask
  (`run/stage4ad_a_s1..s3.json` copied to `run/ac_a_s1..s3.json`):
  `engage_logit_scale=0.5`, `weapon_availability_mask=true`,
  `weapon_availability_mask_mode="armed_no_retreat"`.
- **C**: additive post-bonus engage logit penalty
  (`run/stage4_c_s1..s3.json` copied to `run/ac_c_s1..s3.json`):
  per-seed `engage_logit_penalty` 3.25 / 7.5 / 16.0, no availability mask,
  `engage_logit_scale` absent (= 1.0).

All three seeds of each arm are evaluated. Config copies only change the
`policy_data_log` path to `C:\AIWorkspace\ac_<arm>_s<seed>_log.jsonl`; every
other field is byte-equivalent to the corresponding Stage 4 config.

## Fixed evaluation protocol

Identical to Stage 3/4: dedicated server, world `run/stage01_world`, fresh z
regions starting at 447000 with stride 1000 per phase, `arena row tier1`
(33 faces), quota 15 completed episodes per face (495 per policy), first 15
per face analyzed, greedy, 40-tick decisions, 2000-tick duration cap,
stalemate/over-cap count as losses, `commander_stall_breaker_enabled=true`
during evaluation and restored afterwards. Phase order in the single session:
`control`, `a_s1`, `a_s2`, `a_s3`, `c_s1`, `c_s2`, `c_s3`. If the wall-clock
deadline is reached, remaining phases are reported as not evaluated; no partial
seed is compared.

## Recorded metrics (descriptive comparison, no new adoption gate)

Per policy and per face (from the fixed-condition episode rows):

- mortality: deaths total and per episode, death rate among episodes with
  maid deaths, win/loss/stalemate/timeout counts;
- death/tactical factors: loss breakdown (stalemate/timeout vs loss),
  damage taken / dealt, kills, bandages/apples used, final maids alive;
- role shares from `commander_stats.json` before/after snapshots:
  `engage_melee` interval share, retreat interval share, and other roles;
- combat time: mean episode `durationTicks` (win and loss separately);
- damage dealt and damage taken per episode.

Representative faces: selected from the `tier1` row using the paired-control
results and pre-declared representative categories (rare hard face `ftake2`,
a high-mortality face, a typical melee face, and a typical ranged/sky face),
with the final list reported explicitly. From the decision logs for those
faces, quantified movement behavior per policy (all seeds pooled and per seed):

- distance keeping: mean/median normalized `target_dist` and
  `nearest_enemy_dist`, distance-band occupancy;
- closing/opening: change in `target_dist` between consecutive decisions per
  maid slot, split by role;
- melee switch timing: tick of first `engage_melee` decision in an episode,
  number of ranged-to-melee transitions per episode, share of episodes with any
  melee decision;
- retreat frequency: retreat decision share, retreat runs per episode, mean
  retreat run length.

Decision-log movement metrics are action-log proxies (the log stores normalized
state features, role, destination vector and tick). They are reported as such
and not mixed with closed-loop win-rate claims. Offline teacher-forced metrics
are not used as closed-loop performance. Candidate A weights are not modified;
main is not merged; no existing artifacts are deleted.

## Artifacts

- Configs: `run/ac_control.json`, `run/ac_a_s1..s3.json`,
  `run/ac_c_s1..s3.json`.
- Evaluation/analysis: `C:\AIWorkspace\ac_eval.py`,
  `ac_eval_phases.json`, `ac_eval_driver.log`, `ac_eval_commands.log`,
  `ac_eval_server.log`, `ac_eval_arena_result.json`, `ac_compare_analysis.py`,
  `ac_compare_out.txt`, `ac_a_s1..s3_log.jsonl`, `ac_c_s1..s3_log.jsonl`,
  `ac_control_log.jsonl`, per-phase stats snapshots in `run/ac_eval_*`.
- Report: `docs/commander-inference-ac-compare-report.md`.
