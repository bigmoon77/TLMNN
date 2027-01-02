# Commander inference Stage 4 Arms A/D pre-registration (MSI worker)

- Date: 2027-01-02 (written before any Stage 4 A/D closed-loop evaluation)
- Work tree: `C:\code\TLMNN-par-a`, branch `exp/stage4ad-msi`
- Predecessor: `docs/commander-inference-stage3-report.md` and
  `docs/commander-inference-stage4-report.md` (MSI arms B/C).
- Paired control: candidate A (`run/commander_weights2.json`, SHA256
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`), kept
  untouched and re-evaluated as `stage4ad_control.json` in the same session.
- No Stage 4 A/D closed-loop result was observed before this document was
  written.

## Arm A: engage logit halving + improved availability mask

Base weights are the Stage 2 method-A weights (`run/stage2_avail_s1..s3.json`,
v7, `run/stage3_halve_s1..s3.json` copies) with the Stage 3 M2 configuration
`stall_break_engage.engage_logit_scale = 0.5`.

Stage 3 M1 (`weapon_availability_mask=true`, legacy) failed normal-29 and
ftake2 and pushed retreat interval share to ~70% because it banned
`engage-ranged` whenever the legacy `avail_ranged_any` flag was 0, which
includes target out of effective range and weapon fire-cooldown states (e.g.
the tier-1 normal firearm cooldown), leaving `retreat` as the dominant fallback.
The improved mask keeps the useful part of M1 and removes that over-suppression:

1. `engage-ranged` is masked only in true ammo-out/unarmed states: no carried
   ranged weapon has usable ammo (ignoring target distance and attack cooldown).
   Implemented by `CommanderNn2Features.buildCarriedWeaponPresence`.
2. `engage` keeps the legacy melee-ready availability flag (`avail_melee`), so
   melee is still restricted to genuine melee-ready states (the Stage 3 M2
   engage over-firing was concentrated there).
3. Anti-retreat-escape fallback: when this improved mask blocks the highest
   logit role and that role is `engage` or `engage-ranged`, `retreat` is not
   used as the immediate fallback while any non-retreat role remains allowed;
   the next highest allowed non-retreat role is selected. If `retreat` is the
   only allowed role it is still used.

Implementation: optional `weapon_availability_mask_mode` in the weights file
(`"legacy"` default = unchanged Stage 2 behavior; `"armed_no_retreat"` = Arm A
behavior, effective with `weapon_availability_mask=true`). No feature vector,
mask, stall-trigger, burst, cooldown, or role definition changes. Config copies
are `run/stage4ad_a_s1..s3.json`; decision logs are
`C:\AIWorkspace\stage4ad_a_s1..s3_log.jsonl`.

## Arm D: engage logit halving strength sweep 0.35 / 0.65

Same Stage 2 method-A weights (`run/stage2_avail_s1..s3.json`), same stall-break
configuration as Stage 3 M2 except the multiplier:

- `engage_logit_scale = 0.35` for `stage4ad_d35_s1..s3.json`
- `engage_logit_scale = 0.65` for `stage4ad_d65_s1..s3.json`

No availability mask (`weapon_availability_mask=false`). The two strengths and
all three seeds were fixed here before evaluation; no post-hoc strength tuning
or replacement seeds.

## Fixed evaluation protocol and gates

Identical to Stage 3/4: dedicated server, world `run/stage01_world`, fresh z
regions starting at 437000 with stride 1000 per phase, `arena row tier1`
(33 faces), quota 15 completed episodes per face (495 per policy), first 15 per
face analyzed, greedy, 40-tick decisions, 2000-tick duration cap,
`commander_stall_breaker_enabled=true` during evaluation and restored
afterwards.

Per-seed gate against the paired same-session control:

1. Normal-29 macro win rate >= control normal-29 macro - 1.0 pt.
2. ftake2 wins >= 1/15.
3. `engage_melee` role-interval share <= 5.0% AND <= control + 3.0 pt (all seeds).
4. Deaths <= control deaths + 50 and all 495 episodes completed.
5. Report win rate, deaths, and completions as a set for every seed; a method
   is adopted only if all 3 seeds pass every criterion.

Phase order in one session: `control`, `a_s1..s3`, `d35_s1..s3`, `d65_s1..s3`.
Because the brief caps work at 4 hours, phases not yet started before the
pre-set wall-clock deadline are reported as not evaluated; no partial seed is
used for adoption. Arm A is prioritized over Arm D; within Arm D the 0.35 sweep
is prioritized over 0.65.
