# MaidMind Design

## Runtime architecture

- Minecraft 1.20.1 / Forge / Java 17.
- The unified combat policy observes the maid and environment and generates complete ordered movement-and-attack sequences.
- Minecraft entity and world access stays on the logical server thread.
- Combat-event, survival, and owner-distance rewards are accumulated only inside active sequence reward windows.
- Python inference, dataset conversion, and training run outside the server thread.
- Training consumes immutable snapshots of world-scoped sequence experience data.
- Candidate checkpoints are validated before activation at a safe synchronization point.

## Touhou Little Maid owner-follow teleport

Touhou Little Maid 1.20.1 performs owner-follow teleportation from both `MaidFollowOwnerTask` and `PersistentEntitySectionManagerMixin`. Both paths call `EntityMaid.teleportToOwner(LivingEntity)`.

MaidMind uses a Mixin at the head of this shared method. While the maid UUID exists in `UnifiedCombatSequenceExecutor`'s active execution map, the injection cancels the call and returns false. This suppresses both the ordinary owner-follow brain task and the chunk-unload safety teleport for the full NN sequence. The original TLM method is untouched whenever no NN sequence is active.

The Mixin config is loaded from the MaidMind jar manifest. MixinGradle generates the refmap used to remap the target method for the production runtime. This is an addon-side integration; Touhou Little Maid's jar and source are not modified.

The executor's existing restriction-radius handling remains supplementary. It cannot alone prevent direct calls to `teleportToOwner`, which is why the shared method interception is required.

## Owner-distance reward

- Owner-distance pressure is sampled once per second during an active sequence.
- The penalty starts beyond `reward_owner_distance_start`, grows exponentially, and is capped by `reward_owner_distance_max_per_second`.
- The penalty pauses while hostiles are nearby, and it ignores absent, dead, unloaded, or cross-dimension owners.
- Idle time is excluded from the sequence reward.

## Unified combat movement

- The policy emits movement destinations, not unrestricted velocity.
- `UnifiedCombatSequenceExecutor` caps the TLM `MoveControl` speed modifier at `1.0`.
- Swimming retains Touhou Little Maid's native movement behavior, including its 3x swimming speed.
- The cap applies only to NN-controlled combat movement.

## Reinforcement exploration

The standard, noisy, and randomized reinforcement combat tasks share one policy, checkpoint, observation schema, sequence executor, reward tracker, and world-scoped experience store. Gaussian logit noise and masked categorical sampling are exploration strategies only. Live-world sequence validation remains authoritative.

## Combat policy evaluation

Offline teacher-forced action-prediction metrics are kept separate from closed-loop Minecraft combat performance. Actual combat effectiveness requires controlled arena trials with repeated fixed-condition runs and outcome metrics such as win/loss, death, elapsed ticks, damage dealt, and damage received.
