# MaidMind Architecture

## Target

- Minecraft 1.20.1
- Forge 47.3.0
- Java 17
- Touhou Little Maid 1.20.1 (mod id: `touhou_little_maid`)

## AI structure

The first combat experiment uses one neural network policy for all combat decisions.

- A single policy observes the maid, nearby entities, terrain, and combat visibility.
- The policy will select movement, attack, dodge, and retreat actions from one action space.
- Per-maid memory stores individual experience and local context.
- World-scoped storage holds shared model parameters and training experience.
- Hierarchical strategic/tactical networks are postponed until a single-policy baseline is evaluated.

## Runtime boundaries

- Minecraft world/entity access is performed on the logical server thread.
- AI training runs on a background executor using immutable snapshots.
- The action controller validates every proposed action before applying it to the world.
- Model updates are applied at safe synchronization points.
- Existing Touhou Little Maid behavior remains active until an explicit, tested handoff is implemented.

## Touhou Little Maid integration

MaidMind is an addon mod. Its gameplay event integration is registered directly by the Forge mod entry point:

- `MaidMind` registers `MaidMindTlmEvents` directly on `MinecraftForge.EVENT_BUS` from the Forge `@Mod` constructor. Gameplay event registration does not depend on TLM's extension scanner.
- `EntityJoinLevelEvent` detects maid entities on the logical server.
- `EntityLeaveLevelEvent` removes observations when a maid leaves the loaded world and logs the maid's health/alive/removal-reason state for death-path diagnosis.
- `MaidObservationManager` tracks loaded maids by UUID and refreshes their observations every 20 server ticks.
- `MaidSnapshot` copies coordinates, health, task id, and inventory values into an immutable snapshot.
- `MaidObservationManager.INSTANCE.getSnapshots()` exposes a read-only copy of the latest observations.
- `captureTerrain(UUID)` captures a terrain grid on demand for a loaded maid.
- `captureCombatObservation(UUID)` captures a fresh, complete combat input on demand.
- `CombatRewardTracker` accumulates damage dealt/received, defeats, deaths, and survival time per maid.
- `LivingHurtEvent` records damage attributed to a maid and damage received by a maid.
- `LivingDeathEvent` records defeats and maid deaths.
- `MaidMind` logs INFO-level registration-start, registration-complete, and registration-failure messages around direct event-bus registration.
- Every server-side `LivingDeathEvent` emits an INFO-level `[CombatReward] LivingDeathEvent received` line with the entity UUID, type, and whether it is an `EntityMaid`. Maid deaths additionally emit an INFO-level `[CombatReward] Death` line after the tracker is updated.
- When a maid leaves the level, an INFO-level `[CombatReward] Maid entity leaving level` line records health, alive state, removed state, and removal reason. This determines whether TLM's death flow reaches `LivingDeathEvent` or only the entity-removal path.
- Damage and defeat attribution logs remain at DEBUG level. Event logs verify event delivery and attribution; they do not expose the accumulated reward total.
- The server tick manager adds one survival second per loaded, living maid every 20 server ticks.
- `CombatRewardTracker.snapshot()` exposes immutable accumulated rewards; `drain(UUID)` and `drainAll()` consume rewards at a training-step boundary.

The manager retains live entity references only while those entities are loaded, and all world/entity access occurs on the logical server thread. Reward state is currently in-memory and resets when the server process stops; world-scoped persistence and neural-network integration are later milestones.

## Terrain and combat perception

- `TerrainObservation` captures a square horizontal grid centered on a maid (default radius: 8 blocks).
- Each cell records ground height, block identifiers, water, lava, and body clearance.
- Passability is checked against the maid's full bounding-box width and height using block collision shapes. This detects walls and narrow openings that a feet/head point check can miss.
- `standable` is false when the candidate body volume intersects block collision shapes or contains lava.
- `LineOfSightObservation` performs a block-collision ray test between two points. The entity helper uses eye positions; the point-based `trace` method lets a weapon controller supply its projectile launch point and intended impact point.
- A blocked ray reports the blocking block identifier and hit position. This shared result can inform both melee and ranged decisions.
- Projectile arc, gravity, projectile size, and entity hits remain weapon/controller responsibilities. The point-to-point ray is the initial obstruction test; curved trajectories can be sampled as multiple segments later.
- Terrain capture is on-demand through `MaidObservationManager.captureTerrain(UUID)`, on the logical server thread. It is not scanned every server tick.
- `CombatObservation` combines a fresh `MaidSnapshot`, nearby living-entity values, `TerrainObservation`, and per-target line-of-sight results.
- Nearby entity observations use a default 16-block search radius (maximum 32), are sorted by distance, and contain UUID, entity type, relative position, velocity, health, alliance, grounded state, and line of sight.
- The `allied` flag uses Minecraft's entity alliance check. A non-allied entity is not automatically classified as hostile; target filtering and combat intent belong to the policy/controller layer.
- `captureCombatObservation(UUID)` runs on demand on the logical server thread. Its result contains only copied values and immutable records, so it can be passed to the background AI worker. It is not yet scheduled automatically.
- World/entity access remains on the game thread.

### Terrain debug rendering

- Press `K` to toggle the client-side terrain grid overlay.
- Press `L` to toggle line-of-sight state-change logging for living entities near loaded maids.
- The overlay refreshes every 10 client ticks and displays grids for loaded maids within 32 blocks of the player.
- Green: standable ground at roughly the maid's ground height.
- Purple: standable ground more than one block higher.
- Cyan: standable ground more than one block lower.
- Blue: water; red: lava; dark red: body volume blocked by a wall or other collision shape; light orange: other non-standable ground.
- The maid's own cell is white. Cells without detected ground are omitted.

## Combat reward baseline

The initial scalar reward is intentionally transparent and easy to tune:

- Damage dealt: +1.0 per damage point.
- Damage received: -1.0 per damage point.
- Defeat: +5.0.
- Maid death: -10.0.
- Survival: +0.01 per second while loaded and alive.

The tracker also retains the raw event totals so reward weights can be changed and experiments can be compared. This is a first instrumentation baseline, not a final reward function. Damage events are attributed using the event damage source; target hostility and friendly-fire filtering still need a policy-level rule. Survival reward currently applies to every loaded living maid, including one not actively fighting. The training loop should drain rewards at explicit episode/step boundaries rather than treating the accumulated total as a per-tick reward.

For death-event verification, INFO logging is sufficient. Start the game and filter `latest.log` for `[CombatReward]`:

- `Registering MaidMindTlmEvents` / `registration completed`: the main mod constructor entered and completed handler registration. A registration failure includes its exception.
- `LivingDeathEvent received`: the server-side handler received a living-entity death event. The `maid` field indicates whether the victim was recognized as `EntityMaid`.
- `Death`: the victim was recognized as a maid and its death reward was recorded.
- `Maid entity leaving level`: the maid entity was removed; inspect `health` and `removalReason` to identify the TLM death/removal path.

Damage and defeat verification still requires DEBUG logging:

- `DamageDealt`: a maid was the direct entity source of positive damage.
- `DamageReceived`: a maid received positive damage; the source may be another entity or the environment.
- `Defeat`: a maid was the direct entity source of a living entity's death.

A death event is attributed to the direct entity source only. Indirect kills (for example, damage-over-time or projectiles whose owner is not the direct source) may require additional attribution logic later.

## MVP

The first learning baseline is combat with a single policy:

1. Observe nearby allies, potential targets, terrain passability, and line-of-sight.
2. Select movement, attack, dodge, or retreat actions.
3. Validate and execute the selected action through the action controller.
4. Record damage dealt/received, defeats, survival, and time to defeat.
5. Update shared model parameters and per-maid memory.
6. Persist learned state per world.
