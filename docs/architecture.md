# MaidMind Architecture

## Target

- Minecraft 1.20.1
- Forge 47.3.0
- Java 17
- Touhou Little Maid 1.20.1 (mod id: `touhou_little_maid`)

## AI structure

The combat policy is one unified neural network for all combat decisions.

- One model observes the maid and environment and generates one ordered action sequence containing movement and attacks.
- The sequence executor validates model waypoints and targets against the live world, then actuates the accepted actions.
- Per-maid memory stores individual experience and local context.
- World-scoped storage holds shared model parameters and training experience.
- Hierarchical strategic/tactical networks are postponed; the single unified policy is an invariant.

## Runtime boundaries

- Minecraft world/entity access is performed on the logical server thread.
- AI training runs on a background executor using immutable snapshots.
- The unified sequence executor validates model waypoints and targets, then actuates each waypoint directly through MoveControl.
- Model updates are applied at safe synchronization points.

## Touhou Little Maid integration

MaidMind is an addon mod. Its gameplay event integration is registered directly by the Forge mod entry point.

- `MaidMind` registers `MaidMindTlmEvents` directly on `MinecraftForge.EVENT_BUS`.
- `EntityJoinLevelEvent` and `EntityLeaveLevelEvent` maintain the set of loaded maids.
- `MaidObservationManager` captures immutable maid, entity, and terrain observations on the logical server thread.
- Combat rewards are scoped to explicit sequence windows; idle rewards cannot leak into later sequences.
- Owner-distance penalties are sampled once per second during an active sequence, grow exponentially beyond the configured threshold, are capped, and pause while hostiles are nearby.
- The sequence executor cancels movement timeouts without teleporting the maid to its owner.

### Owner-follow teleport suppression

Touhou Little Maid has two owner-follow teleport call sites: its `MaidFollowOwnerTask` brain behavior and its `PersistentEntitySectionManagerMixin` chunk-unload safety path. Both call the shared public `EntityMaid.teleportToOwner(LivingEntity)` method.

MaidMind registers `maidmind.mixins.json` through the jar manifest and uses MixinGradle to generate `maidmind.refmap.json`. `EntityMaidTeleportMixin` injects at the head of `teleportToOwner`. When `UnifiedCombatSequenceExecutor.isExecuting(maid.getUUID())` is true on the logical server, it cancels the method with a false return value. This blocks both TLM call sites without editing TLM itself. Outside an active NN sequence, the original TLM method runs unchanged.

The interception is intentionally at the shared method boundary: restricting or changing the maid's follow radius alone does not prevent TLM from directly calling `teleportToOwner`.

## Noisy and randomized reinforcement tasks

The noisy and randomized reinforcement-combat tasks share the unified checkpoint, observation schema, sequence executor, reward tracker, and world-scoped experience store. They vary action selection during exploration while retaining policy masks and live-world validation. Neither task creates a separate policy or dataset.

## Terrain and combat perception

- Terrain observation captures a square horizontal grid centered on a maid.
- Each cell records ground height, block identifiers, water, lava, and body clearance.
- Passability is checked against the maid's full bounding-box dimensions.
- Nearby entity observations contain UUID, entity type, relative position, velocity, health, alliance, grounded state, hostility, and line of sight.
- The owner is always treated as allied and cannot be selected as an attack target.
- All `EntityMaid` instances are treated as allied for target masking.

## Combat reward baseline

- Damage dealt: configurable positive reward.
- Damage received and maid death: configurable negative reward.
- Defeat and successful shield blocks: configurable positive rewards.
- Survival and owner-distance rewards are accepted only inside an active sequence window.
- Explicit movement tokens incur a small configurable cost; internal enemy pursuit remains possible.

## Combat policy evaluation

Offline teacher-forced action-prediction metrics are reported separately from closed-loop Minecraft combat performance. Actual effectiveness requires controlled Minecraft trials with fixed conditions and outcome metrics such as win/loss, death, elapsed ticks, damage dealt, and damage received.
