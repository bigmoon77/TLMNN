# Commander inference Stage 4 pre-registration (MSI worker)

- Date: 2027-01-02 (written before any Stage 4 closed-loop evaluation)
- Work tree: `C:\code\TLMNN-par-a` (MSI; desktop uses `E:\code\TLMNN-eval`)
- Predecessor: `docs/commander-inference-stage3-report.md`. Candidate A remains the
  untouched paired control (`run/commander_weights2.json`, SHA256
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`).
- Parallel split: desktop and MSI divide arms A-D through git branches named
  `exp/stage4-*`. MSI claims **B (distillation)** and **C (new proposal)**.
  No arm result was observed before this document was committed.

## Arm C (own proposal): additive post-bonus engage logit penalty

### Rationale

Stage 3 showed the multiplicative `engage_logit_scale=0.5` result was
seed-dependent: seed 1 passed all gates (2.76% engage), while seeds 2-3 stayed
at 4.71%/4.67% because the learned hidden logits differ in scale, so
multiplying the post-bonus engage logit shrinks a large positive logit too
little. The existing per-Seed learned weights are reused unchanged; only the
post-bonus suppression rule is changed to an additive shift, which is the
pre-registered direction recommended by the Stage 3 report ("fixed additive
penalty instead of multiplying the whole logit"). To remove the remaining
seed-dependence, the penalty for each seed is calibrated once **offline from
the already-recorded Stage 3 `halve_s1..s3` decision logs** (no Stage 4
closed-loop data is used) to put the replay-predicted `engage` decision share
at about 2.5% for every seed.

The replay confirms its own validity: replaying the Stage 3 logs with the
recorded bonus + scale 0.5 rule reproduces the logged chosen role on
99.8-100.0% of decisions and reproduces the Stage 3 logged engage shares
(2.76/4.72/4.68% logged vs 2.72/4.56/4.57% replay). Additive penalties
(selected from the offline grid before any Stage 4 run):

| Seed | Weights (unchanged) | `engage_logit_penalty` | Replay predicted engage share |
|---|---|---:|---:|
| 1 | `run/stage2_avail_s1.json` | 3.25 | ~2.5% (p=3.0: 2.79%, p=3.5: 2.06%) |
| 2 | `run/stage2_avail_s2.json` | 7.5 | 2.58% |
| 3 | `run/stage2_avail_s3.json` | 16.0 | 2.55% |

Implementation: optional `stall_break_engage.engage_logit_penalty` (default
`0.0`, finite non-negative). During an allowed stall-break burst the engage
logit receives the existing `engage_logit_bonus`, then subtracts the penalty,
then the optional multiplicative `engage_logit_scale`. All other stall-break
requirements (trigger, burst length, cooldown, episode cap, safety aborts),
features, masks, and roles are unchanged. `engage_logit_scale` remains absent
(= 1.0). Config copies are `run/stage4_c_s1..s3.json`; decision logs are
`C:\AIWorkspace\stage4_c_s1..s3_log.jsonl`.

## Arm B (secondary, time permitting): distill Stage 3 seed-1 teacher

Teacher is the passing Stage 3 policy `run/stage3_halve_s1.json` (Stage 2
method-A weights with `engage_logit_scale=0.5`). Teacher behavior log:
`C:\AIWorkspace\stage3_halve_s1_log.jsonl` (39,151 decisions over the full
Stage 3 fixed-condition session, all outcomes; all rows are used because
distillation targets the complete teacher policy, not only wins).

- Student architecture: v7 (117 inputs), 128 hidden, same 4 roles and
  destination head as the Stage 2 pipeline; initialized from candidate A's v5
  weights expanded to v7 with zero appended rows.
- Training: `tools/commander/train_stage4_distill.py` reuses the Stage 2
  trainer hyperparameters (12 epochs, lr 5e-4, batch 256, destination weight
  5). Each student seed (1,2,3) uses a seed-specific episode bootstrap of the
  teacher rows (same 80/20 episode-holdout diagnostic convention as Stage 2);
  no closed-loop retuning.
- Deployed with the teacher's stall-break configuration
  (`engage_logit_scale=0.5`, no additive penalty) and its own decision log.
  Student weight copies: `run/stage4_b_s1..s3.json`.

## Fixed evaluation protocol and gates

Identical to Stage 3: dedicated server, world `run/stage01_world`, fresh z
regions starting at 430000 with stride 1000 per phase, `arena row tier1`
(33 faces), quota 15 completed episodes per face (495 per policy), first 15
per face analyzed, greedy, 40-tick decisions, 2000-tick duration cap,
stalemate/over-cap count as losses, `commander_stall_breaker_enabled=true`
during evaluation and restored afterwards. Candidate A is re-evaluated in the
same server session as the paired control (`stage4_control.json`, expanded v7
copy of candidate A identical to Stage 3's control).

Per-seed gate against the paired same-session control:

1. Normal-29 macro win rate >= control normal-29 macro - 1.0 pt.
2. ftake2 wins >= 1/15.
3. `engage_melee` role-interval share <= 5.0% AND <= control + 3.0 pt.
4. Deaths <= control deaths + 50 and all 495 episodes completed.
5. A method is adopted only if all 3 seeds pass every criterion; no post-hoc
   strength tuning or replacement seeds.

Phase order in the single evaluation session: `control`, `c_s1`, `c_s2`,
`c_s3`, then `b_s1`, `b_s2`, `b_s3`. Because the brief caps work at 4 hours,
if the driver reaches a pre-set wall-clock cutoff before B phases start, B is
reported as not evaluated; C remains fully evaluated. No partial seed is used
for adoption.
