# Commander outcome statistics

`CommanderOutcomeStats` (package `com.bigmoon77.maidmind.commander`) records
what happened after each commander order in a bounded online table, so the
`commander_trajectory.jsonl` file is no longer the place where per-decision
outcomes pile up. It is observation-only: no commander decision, order,
reward, or policy input changes because of it.

## Aggregation key

`order role x kind of 敵 present x 見られ度 bucket` — at most 8 x 3 x 2 = 48
keys:

- **Order role** (from the issued `CommanderCommand.role()`):
  `engage_melee` (`engage`), `engage_ranged` (`engage-ranged`), `defend`,
  `heal`, `move` (`move`, `manual`), `guard`, `retreat`, `rally_hold`
  (`rally`, `hold`, anything else).
- **Kind of 敵 present** at decision time among the arena's registered 敵:
  `ranged` when at least one ranged-capable 敵 is alive (same heuristic as
  the observation grid: `resurrecttf` namespace or known vanilla shooters),
  else `melee` when any other 敵 is alive, else `none`.
- **見られ度 bucket** of the maid's position when the order is issued:
  `hidden` (物陰) when no ranged 敵 has 見通し to her eye position — the same
  rule the cell grid uses for `rangedExposure == 0` — else `seen`
  (見られ). This is evaluated directly from the maid's eye position with the
  same block-collision ray test as `CommanderFeatures.hasLineOfSight`, so no
  extra cell grid is built per decision. With no ranged 敵 alive every key
  falls in `hidden`.

## Aggregates kept per key

Tracked online (sum and sum-of-squares, so mean, sample standard deviation,
min and max are available without keeping samples):

- `damageDealt` — `LivingHurtEvent` amounts dealt by the maid to a registered
  arena 敵.
- `damageTaken` — `LivingHurtEvent` amounts received by the maid from any
  source (including 敵 that are not registered arena 敵 and environmental
  sources, because that is the maid's real experience).
- `shieldBlocked` — `ShieldBlockEvent` blocked damage.

Tracked as counters:

- `intervals` — order assignments (one per maid per commander decision; the
  40-tick decision cadence).
- `ticks` — maid-ticks: one per server tick for every registered arena maid
  whose current order is still in a non-terminal state.
- `kills` — `LivingDeathEvent` of a registered arena 敵 whose causing 敵/entity
  is this maid.
- `maidDeaths` — `LivingDeathEvent` of this maid.
- `shotsFired` — `CommanderController.shootArrow` calls.
- `shotsHit` — arrows spawned by `shootArrow` (tagged in persistent data)
  whose `ProjectileImpactEvent` ray trace is an entity hit on a registered
  arena 敵.
- `foodUsed` — `LivingEntityUseItemEvent.Finish` with an edible item in hand
  (the heal order's actual consumable use).

The snapshot also reports simple means: damage dealt/taken per interval and
ticks per interval.

## Outcome attribution

- When `RuleCommander` (arena teacher) or `NeuralCommander` issues an order it
  calls `CommanderOutcomeStats.onOrderIssued(maid, command)`. For a maid
  registered to a running arena the stats resolve her key and store the
  assignment (arena id + key index) until the next decision, until she dies,
  or until an episode ends. A non-arena (global) order clears any assignment
  and is not recorded.
- Gameplay events arrive on the Forge event bus (`MaidMindTlmEvents`) and are
  attributed to the maid's stored assignment, i.e. the order role current
  at the time of the event, which is the role in force during that 40-tick
  decision interval.
- Filtering: events only count when the maid is a registered arena combatant
  and, for damage dealt / kills / arrow hits, the other side is a registered
  arena 敵 of the same running arena. Global play is deliberately not
  aggregated; mixing it in would add unbounded noise and unknown 敵 sets.
- `RuleCommander`/`NeuralCommander` call `beginDecision`/`endDecision` around
  each decision so the stats know the decision scope, index, and tick.

## Weapon effectiveness table

`CommanderOutcomeStats` also keeps a bounded table keyed by weapon item id x
enemy entity type id, capped at 256 entries including one overflow bucket
(`weaponId=overflow`, `enemyType=overflow`) for additional distinct keys:

- `attacks` — landed hits observed as positive `LivingHurtEvent` damage dealt
  by a registered arena maid to a registered arena 敵.
- `actualDamage` — sum of the observed post-reduction `LivingHurtEvent`
  amounts.
- `kills` — registered arena 敵 defeated by that maid, attributed to the
  attacker's held item and the victim's entity type at the death event.
- `meanActualDamagePerHit` — `actualDamage / attacks` (0 when no hits).
- `damageClass`, `hasSpecialAction`, `costPerShot` — read from the
  `CommanderFeatures` weapon profile table for the weapon id.

Attribution uses the attacker's main-hand item and the target's entity type at
the event, restricted to registered arena combatants just like the order-key
table. `weaponSwitchesByMaid` records each maid's observed main-hand item
changes (first sighting is a baseline, not a switch) together with her last
held weapon id. Ranged commander execution automatically switches from the
primary arm weapon to the carried secondary once the primary's magazine is 0
and no matching ammo items remain; that main-hand change is recorded here as
a weapon switch.

`weaponClassDamageFor(enemyType)` derives historical mean actual damage per
hit for the `normal`, `beam` and `explosive` weapon classes by summing matching
table entries and their attacks; a class with no data reports `-1`. Enemy
features in `commander_trajectory.jsonl` include this lookup as
`weaponClassDamage` (`normal`/`beam`/`explosive`, `-1` when no data).

## Recent per-arena outcome context (NN2 v6)

`CommanderNn2Outcome` keeps bounded in-memory context for the NN2 schema v6
feature block, keyed by arena id plus configured enemy entity type and cleared
on `arena stop`. `CommanderOutcomeStats.recordEpisodeResult` records the latest
completed episode result and maid deaths plus the completed-episode count;
registered-enemy `LivingHurtEvent` damage updates a 1,200-tick single-hit
maximum window. The four normalized values are read at decision time and
written to trajectory rows as `nn2OutcomeFeatures` with a raw
`outcomeContext` companion object. They are observation-only and do not change
order selection or reward.

## Files

All paths are relative to the server working directory, which the Forge run
configuration pins to `run/`:

- `run/commander_episodes.jsonl` — appended, one JSON line per arena episode
  end: `arena`, `episode`, `enemyType`, `enemyCount`, `result` (`win` when
  all registered 敵 are gone and a maid is alive, `loss` when a maid side is
  gone with 敵 remaining, or `stalemate` when the commander-layer stall
  breaker ended the episode after two 400-tick no-damage windows; stalemate
  is not counted as a win or loss),
  `durationTicks`, `maidsAlive`, `totalMaidHealth` (sum of live registered
  maids' health), `damageDealt`, `damageTaken`, `kills`, `maidDeaths`, `tick`.
- `run/commander_stats.json` — overwritten in full (never appended) at every
  episode end, on arena stop, and on server stop: `generatedAtTick`,
  `episodesCompleted`, `episodeWins`, `episodeLosses`, `episodeStalemates`,
  `stallBreaks`, `weaponTableCap`,
  `weaponCostNote`, a bounded `weaponTable` array (weapon id, enemy type,
  damage class, special flag, configured cost per shot, attacks,
  actualDamage, kills, mean actual damage per hit), `weaponSwitchesByMaid`,
  and a `keys` array of all 48 keys with aggregates and means.
- `run/commander_samples.jsonl` — appended only for 1 in every 50 decision
  intervals (`SAMPLE_EVERY = 50`): the raw per-maid role / 敵 kind / 見られ度
  assignment and the bucket totals at that moment, for spot-checking the
  aggregates against individual decisions.

## Not reliably trackable

- **Arrows consumed**: `CommanderController.shootArrow` spawns an `Arrow`
  entity directly and never removes an inventory arrow, so there is no
  arrow-consumption event to count. `shotsFired` is the reliable substitute.
  For the same reason the weapon effectiveness table has no observed ammo
  counter: it records landed attacks/actual damage/kills only and reports the
  configured `costPerShot` metadata alongside each entry. The weapon profile
  table still stores known ammo type/count (`costPerShot`) plus the
  `damageClass` (`normal`/`beam`/`explosive`/`other`) and melee
  `hasSpecialAction`/short note for special melee weapons (plasma edge, heat
  edge, black lance, shot lancer).
- **Shots hit precision**: `ProjectileImpactEvent` gives the first entity the
  arrow's ray trace hits; an arrow that hits a block or a non-registered
  entity first is not counted, and a hit that is later cancelled by another
  handler is still counted. Treat `shotsHit` as a close approximation.
- **Blocks that are not shield blocks**: only `ShieldBlockEvent` is counted;
  cover from terrain is reflected in the `hidden`/`seen` 見られ度 bucket, not
  as a block count. `shieldBlocked` is damage blocked, not block count.
- **Per-event attribution inside an interval**: an event is attributed to the
  key active at that moment (which includes the 敵 kind and 見られ度 sampled
  at the interval's decision), not to the exact 敵 that dealt or received the
  damage, and damage from non-registered sources still counts as damage
  taken by the maid.
- **Overlapping/expired orders**: ticks only accrue while the stored order is
  non-terminal; an order that expires or completes mid-interval stops ticking
  for the rest of the interval, but events in that gap still use the last
  assignment until the next decision.
- **Non-arena maids**: deliberately excluded, so there are no global-scope
  aggregates.
- **Rewards**: the fixed order-key table does not derive reward values. RL
  collection uses the separate reward v0 (`CommanderRewardV0`): episode lines
  carry `grade` (S/A/B/C), `rewardComponents`, and `reward`, while RL
  trajectory decision rows carry interval `rewardComponents` (outcome,
  damage_dealt, damage_taken, maid_deaths, time, bandage, apple, role, total).
  Damage components are normalized by the episode's summed enemy/maid maximum
  health captured at spawn; role reward is always zero.

## Observed enemy hit damage (v5 risk features)

`CommanderOutcomeStats` also keeps a bounded per-enemy-type aggregate of damage received per landed hit by registered arena maids, attributed to the attacking enemy entity type. The snapshot exposes it as `enemyDamageTaken` entries with `enemyType`, `hits`, `mean`, and `max`. `CommanderFeatures` reads this via `enemyDamageStatsFor(enemyType)` to populate enemy `observedMeanDamage` / `observedMaxDamage` and the effective `meleeDamage` used for cell `approachRisk` and `lethalRisk`. This is observation-only and does not change orders or rewards.

## Destination spread telemetry

`commander_stats.json` also exposes cumulative `roleDestinationSpread` entries per role (`engage_melee`, `engage_ranged`, `defend`, `heal`, `move`, `guard`, `retreat`, `rally_hold`) counting issued orders with a destination and reporting `meanOffsetX/Z`, `stdOffsetX/Z`, and `rmsOffset` of the horizontal destination minus the maid position at issue time. It is diagnostic only and does not affect orders or rewards; per-run values are obtained by differencing snapshots before and after a measurement phase.
