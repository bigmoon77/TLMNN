# MaidMind Architecture

## Target

- Minecraft 1.20.1
- Forge 47.3.0
- Java 17
- Touhou Little Maid 1.20.1 (mod id: `touhou_little_maid`)

## AI structure

The combat policy is one unified neural network for all combat decisions.

- One model observes the maid, nearby entities, terrain, equipment, and combat visibility.
- The same model generates one ordered action sequence containing both movement waypoints and attacks.
- Movement planning and combat decisions must never be split into separate neural networks or independently trained policies.
- Per-maid memory stores individual experience and local context.
- World-scoped storage holds shared model parameters and training experience.
- Hierarchical strategic/tactical networks are postponed; the single unified policy is an invariant, not a temporary baseline.

## Noisy reinforcement-combat task

The noisy_reinforcement_combat TLM task shares the unified inference worker, checkpoint, observation schema, action sequence executor, reward tracking, and world-scoped experience store with reinforcement_combat. Its only policy difference is configurable Gaussian perturbation of valid logits during inference. Noise is applied independently to action type, movement cell, target selection, and wait duration. Existing action masks and live-world sequence validation remain authoritative, so invalid targets and unsafe movement are still rejected. The noisy_combat_logit_noise_scale server setting defaults to 1.0; zero disables noise. No separate model or dataset is maintained.

## Randomized reinforcement-combat task

The `randomized_reinforcement_combat` TLM task is intended for broad early action exploration. It uses the same unified policy checkpoint, observation encoder, sequence executor, reward tracker, and world-scoped experience dataset as the standard and noisy combat tasks. It samples action types and their arguments autoregressively from the policy's masked categorical distributions, while continuous or batch learning is selected. This retains an on-policy sampling distribution for the existing sequence-level REINFORCE trainer. The policy's validity masks are applied before sampling, and the Java executor revalidates targets and movement waypoints against the live world. Shield actions remain available only when a shield is held or raised; attacks require a valid observed target. When a valid non-allied living target is present, the first generated token cannot be `WAIT` or `END_SEQUENCE`; this prevents a collapsed policy from repeatedly waiting or returning an empty combat decision while ignoring a visible target. The policy must choose an available attack, movement, or valid shield action. REINFORCE replay filters legacy hostile-context samples beginning with either no-op token and applies the same first-token mask when calculating action probabilities and entropy. A completed sequence that observes an `Enemy` but contains no `ATTACK_TARGET` receives the configurable `reward_no_attack_with_hostile_penalty` (default `-0.25`). Sampling explores the current policy distribution over many sequences but does not guarantee every action type in each individual sequence.

## Reward-driven training safeguards

- REINFORCE normalizes completed-sequence rewards into advantages. When every reward in a training snapshot is equal (standard deviation below `1e-6`), the snapshot cannot rank actions and must not produce a policy gradient update.
- In that case, the trainer writes the already validated input checkpoint unchanged as a no-op candidate and exits successfully. This keeps the asynchronous candidate-validation pipeline intact while preserving the active policy; it must not apply entropy-only updates or fail the entire training cycle.
- The skip reason, sample count, mean reward, and reward standard deviation are logged. Once varied rewards are collected, normal REINFORCE updates resume.
- Legacy immediate-END samples are removed from REINFORCE replay when their observation contains a valid non-allied living target. If fewer than two usable samples remain, the trainer preserves the input checkpoint and reports the insufficient sample count.

## Runtime boundaries

- Minecraft world/entity access is performed on the logical server thread.
- AI training runs on a background executor using immutable snapshots.
- The unified sequence executor validates model waypoints and targets, then actuates each waypoint directly through MoveControl. Validation may reject a command but never replaces the model's route or combat choice.
- Model updates are applied at safe synchronization points.
- Existing Touhou Little Maid behavior remains active until an explicit, tested handoff is implemented.

## Touhou Little Maid integration

MaidMind is an addon mod. Its gameplay event integration is registered directly by the Forge mod entry point:

- `MaidMind` registers `MaidMindTlmEvents` directly on `MinecraftForge.EVENT_BUS` from the Forge `@Mod` constructor. Gameplay event registration does not depend on TLM's extension scanner.
- `EntityJoinLevelEvent` detects maid entities on the logical server.
- `EntityLeaveLevelEvent` removes observations when a maid leaves the loaded world and logs the maid's health/alive/removal-reason state for death-path diagnosis.
- `MaidObservationManager` tracks loaded maids by UUID and refreshes their observations every 20 server ticks.
- `MaidSnapshot` copies health, velocity, yaw/pitch, grounded state, task metadata, and inventory values into an immutable snapshot; it deliberately contains no absolute world coordinates. The observation manager keeps block positions separately for movement diagnostics. Task metadata is retained for diagnostics and excluded from the NN input.
- `MaidObservationManager.INSTANCE.getSnapshots()` exposes a read-only copy of the latest observations.
- `captureTerrain(UUID)` captures a terrain grid on demand for a loaded maid.
- `captureCombatObservation(UUID)` captures a fresh, complete combat input on demand.
- CombatRewardTracker opens a fresh reward accumulator when a unified-policy sequence is accepted. Damage dealt/received, successful shield blocks, shield durability use, defeats, deaths, survival time, and ammunition consumption are recorded only while that sequence is active. Completion drains the accumulator into that sequence; cancellation and unload discard it. Idle-time rewards are ignored, so rewards cannot leak into a later sequence.
- `LivingHurtEvent` records damage attributed to a maid and damage received by a maid.
- ShieldBlockEvent records successful maid shield blocks and whether the shield consumes durability.
- ShieldBlockEvent records successful maid shield blocks and whether the shield consumes durability.
- `LivingDeathEvent` records defeats and maid deaths.
- `MaidMind` logs INFO-level registration-start, registration-complete, and registration-failure messages around direct event-bus registration.
- Every server-side `LivingDeathEvent` emits an INFO-level `[CombatReward] LivingDeathEvent received` line with the entity UUID, type, and whether it is an `EntityMaid`. Maid deaths additionally emit an INFO-level `[CombatReward] Death` line after the tracker is updated.
- When a maid leaves the level, an INFO-level `[CombatReward] Maid entity leaving level` line records health, alive state, removed state, and removal reason. This determines whether TLM's death flow reaches `LivingDeathEvent` or only the entity-removal path.
- Damage and defeat attribution logs remain at DEBUG level. Event logs verify event delivery and attribution; they do not expose the accumulated reward total.
- The server tick manager offers one survival second per loaded, living maid every 20 server ticks; CombatRewardTracker accepts it only while that maid has an active policy sequence.
- `CombatRewardTracker.beginSequence(UUID)` opens a fresh reward window; `snapshot()` exposes active accumulators; `drain(UUID)` closes and consumes one sequence's rewards, while `drainAll()` closes all windows.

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
- Nearby entity observations use a default 64-block three-dimensional radius (maximum 128) and contain UUID, entity type, relative position, velocity, health, alliance, grounded state, and line of sight. Terrain observation remains an independent 17×17 grid.
- The maid owner is included whenever alive and in the same dimension, even when outside the entity search radius. The owner is always marked allied and cannot be selected as an attack target.
- All candidate living entities, including the owner, are sorted globally by three-dimensional distance and UUID as a deterministic tie-breaker. The nearest 32 are retained; entity category does not reorder or reserve slots.
- Every `EntityMaid` is treated as allied for NN target masking, including maids owned by different players. Their entity type, relative position, velocity, health, and distance are visible to the shared policy, enabling cross-owner team coordination.
- The `hostile` observation flag is derived from Minecraft's `Enemy` marker interface and is used to gate formation rewards. A non-allied entity is not automatically classified as hostile.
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

- When neither the starting nor ending observation contains a hostile entity, a completed sequence receives a small potential-based formation reward: progress toward the owner's 6-block comfort radius is weighted by 0.05 per block, and progress toward the nearest allied maid's 4-block spacing is weighted by 0.025 per block. Each component is clamped to avoid dominating combat feedback.
- Formation reward is disabled whenever a hostile entity is visible in either endpoint observation, preserving combat reward priority.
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


## Combat experience and replay storage

The first training-data boundary is represented by two value-oriented types:

- `CombatExperience` stores one state/action/reward/next-state transition: maid UUID, server game time, immutable current `CombatObservation`, action-space ID, scalar reward, optional next observation, and terminal flag.
- A non-terminal sample must include a next observation. Terminal samples may omit it, which supports death transitions where the maid can no longer be observed.
- Construction validates that both observations belong to the same maid, timestamps do not move backward, the action ID is non-negative, and the reward is finite.
- `CombatExperienceBuffer` is a synchronized replay queue keyed by maid UUID. It holds up to 2,048 transitions per maid and discards that maid's oldest sample when full. `drain(UUID, int)` removes the oldest batch; `snapshot()` copies queued samples without consuming them.
- `CombatExperienceStorage` persists every completed transition as one JSON object per line in `<world-save>/maidmind/combat_experience.jsonl`. The file is append-only; each line wraps the transition in a versioned record (`schemaVersion: 1`) and includes both observations, action ID, reward, game time, and terminal state. Unknown schema versions and malformed lines are skipped with a warning.
- On `ServerStartedEvent`, the storage loader clears the in-memory buffer and reads the world dataset in order. Adding records through the bounded buffer retains only the latest 2,048 samples per maid in memory. Invalid individual lines are skipped and logged, while valid later lines continue loading.
- On every completed step, the recorder adds the sample to the in-memory buffer and appends it to the world file. On `ServerStoppingEvent`, the active storage path is released. No live entity or world references are serialized.
- The file is world-scoped, so separate saves keep separate replay datasets. The JSONL format is directly consumable by offline training/export scripts. The current implementation does not compact old lines; disk usage grows with the total number of recorded transitions.

The first explicit action space and recorder are now implemented:

| ID | Action | Behavior |
|---:|---|---|
| 0 | `HOLD` | Clear the current walk and attack targets, then stop navigation |
| 1 | `APPROACH_TARGET` | Clear any previous attack target and set TLM's `WALK_TARGET` brain memory toward the selected valid combat target |
| 2 | `RETREAT_FROM_TARGET` | Clear any previous attack target, choose a nearby standable terrain cell away from the target, and set it as TLM's `WALK_TARGET` |
| 3 | `ATTACK_TARGET` | Set TLM's `ATTACK_TARGET` and `WALK_TARGET` brain memories; TLM's attack task performs the actual weapon behavior |

- IDs are explicit and must remain stable once experience data is persisted.
- Target-based actions require the maid to have an `IAttackTask`. The selected target is revalidated through that task's `canAttack(maid, target)` rule, so TLM's configured attack exclusions and target groups remain authoritative.
- `CombatActionController.execute(maid, action, targetUuid)` is the server-thread entry point. It validates the maid, target, task, and pending-step state before applying the action.
- The controller remains an explicit API. `InitialCombatPolicy` calls it every 20 server ticks only when `enable_initial_combat_policy` is enabled; with the default `false`, existing TLM behavior remains in control.
- After a successful action, `CombatExperienceRecorder` captures the pre-action observation and starts a 20-game-tick step. At the boundary it captures the next observation, drains that maid's accumulated reward, creates a `CombatExperience`, and appends it to the replay buffer.
- A maid death closes its pending step as terminal after the death penalty is recorded. An unload without death cancels the unfinished step, avoiding a false terminal transition.
- Reward values accumulated before a new action begins are drained and discarded. This keeps each sample's reward associated with the action window that follows it.
- INFO logs beginning with `[CombatExperience] Stored` report the action, reward, terminal state, duration, and per-maid buffer size.

The legacy single-action replay dataset is persisted per world and reloaded into the bounded in-memory replay buffer on server startup. Its deterministic controller and heuristic policy are retained only for compatibility/diagnostics; the target unified sequence model is implemented in Python and is not connected to live gameplay yet.

## MVP

The first learning baseline is one unified sequence policy:

1. Observe maid motion/health, nearby entities, categorical enemy types, terrain passability, line-of-sight, and categorical equipment.
2. Generate a complete ordered sequence of adjacent-cell waypoints, attacks, and optional waits from one neural network.
3. Validate and execute the exact generated sequence without delegating route selection or combat decisions to another AI.
4. Record reward for the complete sequence and the resulting next observation.
5. Train the same model jointly on movement and attack tokens.
6. Persist the unified model and per-maid context per world.

## Initial combat policy baseline

- `InitialCombatPolicy` is a deterministic heuristic policy used to validate the complete action-to-experience path before neural-network inference is connected.
- The legacy single-action policy is separate diagnostic code. The deployed unified policy considers only loaded, living maids assigned to `UnifiedCombatTask`; built-in TLM attack tasks remain on their original AI.
- It selects the nearest living, non-allied entity accepted by the maid's `IAttackTask.canAttack(maid, target)` rule.
- The baseline selects `APPROACH_TARGET` when the target is farther than 3.5 blocks or not visible, `RETREAT_FROM_TARGET` when maid health is at or below 35% and the target is within 5 blocks, and `ATTACK_TARGET` otherwise.
- No target means no action is submitted. The policy does not issue `HOLD`, so it does not clear TLM's existing movement when there is no eligible target.
- At most one action can be active per maid because the experience recorder rejects a second action while a step is pending.
- The policy is opt-in through the server config key `enable_initial_combat_policy` in `maidmind-server.toml`. Its default is `false`; existing TLM combat behavior remains in control until the server owner enables it.
- Accepted actions are logged with the `[InitialCombatPolicy]` prefix. The corresponding `[CombatExperience] Stored` line confirms that the action window produced a replay sample.
- This heuristic is a test baseline, not neural-network inference or learning. It provides a reproducible way to exercise action validation, TLM Brain handoff, reward collection, and replay-buffer insertion before replacing the decision function with an NN policy.


## Combat observation vectorization

- `CombatFeatureSchema` defines the ordered numeric input layout independently from the encoder. `CombatObservationEncoder` applies that schema to immutable `CombatObservation` values.
- The default numeric schema is version 3 and emits 2,994 inputs: 9 maid features, 32 entity slots with 12 values each (presence mask plus 11 features), and a 17×17 terrain grid with 9 values per cell (presence mask plus 8 features). Version 3 identifies the new globally distance-sorted entity-slot semantics and 64-block normalization; old checkpoints and datasets must not be reused without conversion and retraining.
- Maid numeric features include health ratio, velocity, yaw, pitch, grounded state, occupied inventory-slot ratio, and total inventory item count. Enemy entity types and inventory slot/item/count arrays are stored beside the numeric vector as categorical inputs.
- Entity slots follow the globally nearest-first observation order and include a presence mask, relative position, velocity, health ratio, distance, alliance, grounded state, and line of sight. Unused slots are zero-filled with a zero presence mask. Line of sight remains an ordinary NN input feature: invisible entities are retained in Transformer attention and remain eligible for target prediction.
- Terrain cells use a fixed radius of 8 around the maid, independent of the captured terrain radius. Each cell includes a presence mask, relative ground-height delta, ground existence, standability, collision flags, water, and lava. Cells outside the captured observation radius are zero-filled.
- Continuous values are scaled and clamped by each feature definition. Boolean values are encoded as 0 or 1. Non-finite extractor results use the feature's configured default value.
- `CombatFeatureSchema.Builder` supports `addMaid`, `addEntity`, and `addTerrain`. Adding a feature automatically adds its name and values to the fixed layout; the encoder loops do not need to be modified. The schema also configures maximum entity slots and terrain radius.
- `EncodedCombatObservation` returns schema version, categorical schema version, SHA-256 schema fingerprint, ordered feature names, a defensive copy of the numeric values, categorical enemy entity types, categorical terrain ground/feet/head block IDs, and categorical inventory slot/item/count arrays. Enemy, terrain-block, and item identifiers must be consumed through categorical vocabularies/embeddings.
- Feature order and meaning are part of the model input contract. Once a model or dataset depends on a schema, preserve its existing feature names/order/semantics. Increment the schema version when changing meaning or normalization; add new features at the end of the corresponding group where practical.
- Legacy single-action records use storage record version 2 and contain raw observations and encoded current/next observations. Unified sequence records use their own JSONL file and include numeric vectors plus categorical enemy/equipment identifiers. Terminal sequence records store a null next-observation vector.
- `combat_feature_schema.json` is written beside the JSONL file and describes the active input schema: version, fingerprint, input size, and ordered feature names. Training code should verify each record's fingerprint against this metadata before batching samples.
- Legacy record version 1 remains readable. Those records contain raw observations only and are counted as `legacy raw-only` during load; they can be re-encoded with the matching schema before training. New records use version 2 and are ready for vector-based training.
- The experience recorder encodes and validates current/next observations once before adding the transition to the buffer and storage. It rejects non-finite encoded values and includes schema version, input size, and fingerprint in the `[CombatExperience] Stored` log. The storage layer reuses those validated vectors instead of encoding the observations a second time.


## Offline dataset preparation

- `tools/dataset/prepare_dataset.py` converts the world-scoped JSONL replay into a NumPy `.npz` dataset for offline training code.
- The converter streams the source file line by line and accepts only record version 2. Legacy v1 raw-only records are counted and skipped; raw observations remain available for a future migration/re-encoding utility.
- Every accepted current/next vector must match the sidecar schema version, SHA-256 fingerprint, exact ordered feature-name list, and input dimension. Every numeric value and reward must be finite.
- Action IDs are validated against the stable combat action space (0–3). Maid UUID, game time, and terminal semantics are checked before a sample enters the output.
- Terminal samples have a zero-filled `next_states` row plus a true `terminals` mask. Consumers must use the mask to suppress bootstrapping from terminal transitions.
- Output arrays are `states`, `actions`, `rewards`, `next_states`, `terminals`, `maid_uuids`, and `game_times`; schema version, fingerprint, and feature names are embedded in the NPZ.
- Invalid records are skipped and reported by default. The `--strict` option rejects the conversion if any invalid record is encountered. The converter never rewrites the source JSONL.
- Install Python dependencies with `python -m pip install -r tools/requirements.txt`. The default output is `combat_dataset.npz` beside the input and is ignored by Git to keep generated training artifacts out of source control.
- This legacy single-action stage prepares validated data only. The unified sequence model, shared Transformer decoder, behavior-cloning loss, optimizer, and checkpointing are implemented separately under `tools/training/`.


## Unified end-to-end combat policy (required architecture)

The required policy output is a complete ordered sequence, not a single high-level action. A single neural network consumes the environment observation and autoregressively generates a mixed sequence of movement and combat tokens. Movement and attack tokens share the same model, decoder state, training sample, and reward.

### Input contract

- The numeric observation vector remains schema-versioned and includes the maid, up to 32 entity tokens, and the local 17×17 terrain grid.
- Entity slots are globally sorted by distance, with UUID as a deterministic tie-breaker. The maid owner is included when alive in the same dimension, but does not receive a reserved slot. An attack token refers to the entity slot in the observation that conditioned the sequence.
- Terrain waypoints are offsets in the observation's 17×17 grid (x/z offsets -8 through +8).
- Terrain block IDs (ground, feet, and head layers for every grid cell), enemy entity types, and equipment item IDs are categorical inputs. Encoded observations preserve these registry identifiers alongside the numeric vector. The offline sequence converter builds dataset-wide vocabularies; identifiers must be treated as categorical tokens/embeddings, never as continuous scalar values.
- The input is environmental/body state. The model must not depend on the current TLM task, the legacy heuristic's selected action, or hand-authored policy decisions as input features.

### Output contract

CombatActionSequence is the shared output contract. It contains 1–32 ordered steps:

| Token | ID | Arguments | Meaning |
|---|---:|---|---|
| MOVE_TO_CELL | 0 | gridX, gridZ | Visit the specified local terrain cell |
| ATTACK_TARGET | 1 | targetIndex | Attack the entity slot from the current observation |
| WAIT | 2 | durationTicks | Wait for a bounded number of ticks |
| END_SEQUENCE | 3 | none | Explicitly terminate generation; must be the final token |

- Movement coordinates are relative to the observation center and bounded to the 17×17 grid.
- Attack targets are indices 0–31 into the same nearest-first entity list.
- WAIT durations are bounded to 1–200 ticks.
- END_SEQUENCE is an explicit learned stop token. The 32-token limit includes this token, leaving up to 31 movement/attack/wait tokens. The sequence is the indivisible supervised label and reward unit.
- The model may generate movement, attack, and wait tokens in any valid order, including moving between attacks.

### Runtime boundary

- Minecraft captures immutable environment observations on the logical server thread.
- The unified model generates the complete mixed action sequence from that observation.
- The executor validates every waypoint and target against the current world before applying it. Validation may reject unsafe or stale commands, but it must not choose a replacement route or make a new combat decision.
- The executor follows the model's ordered waypoints. Minecraft navigation/pathfinding must not be used to choose a route on behalf of the model. Native movement and collision handling may still physically execute each waypoint.
- While a sequence is active, the executor temporarily raises the maid's TLM non-home follow radius so `MaidFollowOwnerTask` cannot trigger its automatic owner-follow teleport during model-directed movement. The original restriction center/radius is restored on completion, cancellation, unload, and runtime clear. Home-mode maids are left unchanged because the owner-follow task is inactive for them.
- If a model waypoint exceeds the movement timeout, the executor attempts TLM's `teleportToOwner` as an emergency recovery, then cancels the sequence and discards its reward. This is an explicit safety fallback; it is not part of the model's learned action sequence.
- When the environment changes enough to invalidate the remaining sequence, capture a new observation and ask the same unified model to regenerate the sequence.
- Existing CombatAction / InitialCombatPolicy single-action code is legacy instrumentation and a temporary test baseline. It is not the target NN policy and must not be connected as a second movement or combat policy.

### Sequence experience and dataset

- CombatSequenceExperience stores one initial observation, the complete ordered action list, the reward accumulated for that sequence, the next observation, and terminal state.
- CombatSequenceRecorder persists only the fields required for training plus the encoded initial/next observations to the separate world file `maidmind/combat_action_sequences.jsonl`. It omits the raw observation objects and repeated feature-name list because the encoded vectors, schema fingerprint, and shared schema file already preserve the training contract. This keeps new JSONL records substantially smaller without discarding training information.
- Encoded observations retain the fixed numeric vector plus categorical enemy types, per-cell ground/feet/head block IDs, and inventory slot/item/count arrays. New sequence record version 2 stores the numeric vector as little-endian float32 encoded with Base64, reducing the numeric payload to four bytes per feature while preserving the existing feature schema and fingerprint. The converter accepts both legacy version 1 JSON number arrays and version 2 float32 payloads; existing world data is not rewritten automatically.
- `tools/dataset/prepare_sequence_dataset.py` validates sequence records and exports padded sequence tensors, masks, reward/terminal arrays, and equipment vocabulary indices to NPZ.
- `CombatSequenceExperienceStorage.captureTrainingBoundary` captures the append-only source file's record count and byte length under the same monitor used by append. The converter reads exactly that fixed byte prefix in both passes, so records appended during training are deferred to the next run without creating a multi-gigabyte snapshot copy.
- The current change establishes the sequence contract, persistence boundary, offline dataset format, and a Python behavior-cloning model. Numeric observation schema version 2 captures maid velocity/orientation and health ratio; categorical schema version 2 preserves entity types, terrain block layers, and inventory item identities. Java runtime inference and direct waypoint execution consume this contract without splitting the policy.

### Non-negotiable design check

Any proposed implementation, optimization, or refactor must preserve one shared neural network that jointly learns route generation and attack decisions. Separate movement/attack networks, a movement planner that silently chooses a route, or a combat heuristic that overrides generated tokens violate this requirement.


### Unified model implementation

- `tools/training/unified_combat_policy.py` implements one shared neural network.
- The environment encoder creates tokens for maid state, 32 entity slots, 289 terrain cells, and inventory slots. Entity types, terrain block layers, and equipment item identifiers use learned categorical embeddings.
- One Transformer encoder fuses the environment tokens. One autoregressive Transformer decoder generates the mixed action sequence.
- Action-type, terrain-cell, attack-target, and wait-duration projections are heads over the same decoder representation. They are not separate networks or independent policies.
- The behavior-cloning objective trains action type for every valid token and trains the matching argument heads only for the corresponding token type. MOVE_TO_CELL uses one 289-class terrain-cell head, avoiding inconsistent independently predicted x/z coordinates. Inference masks non-standable cells, non-adjacent waypoints, missing/allied/dead attack targets, and END_SEQUENCE is supervised as the stop token.
- Action-type loss uses bounded inverse-frequency weights (square-root inverse frequency by default, maximum pre-normalization weight 5) so rare attack/wait tokens contribute to training without allowing an unbounded minority-class multiplier. Dataset action counts and the resulting weights are logged and stored in the checkpoint.
- Behavior-cloning validation groups all samples at the same world game time and separates combat episodes at configurable game-time gaps (1,200 ticks by default). If the dataset contains only one continuous episode, it falls back to a chronological timestamp holdout; if it contains only one timestamp, validation is unavailable.
- Reward and terminal values are retained in the dataset but are not yet used by the behavior-cloning objective. Reinforcement learning is a later stage.
- The checkpoint stores the numeric schema fingerprint and enemy, terrain-block, and equipment vocabularies. Any Java inference bridge must validate these before accepting a model.
- `tools/training/checkpoint_metadata.py` resolves policy checkpoint versions for inference, reinforcement training, memory fine-tuning, and evaluation. Legacy schema v1-v6 checkpoints have no explicit metadata and resolve from their existing top-level schema fields as legacy model format 0. Schema v7+ checkpoints require a `metadata` object with metadata version 1, model format version 1, architecture ID, feature-schema version, categorical-schema version, and schema fingerprint. The duplicated schema identity fields must match exactly; unknown metadata/model format versions and schema v7+ files without metadata are rejected.
- The behavior-cloning trainer writes the explicit metadata object only for schema v7 and later. Reinforcement and memory-conditioned fine-tuning preserve the source checkpoint metadata when writing candidates.


### Initial checkpoint bootstrap

- A fresh world may have no `unified_combat_policy.pt`. In this state the inference runtime stays idle while sequence collection continues.
- The first sequences must come from a teacher source because the neural policy cannot generate actions before its first checkpoint. Enable `enable_tlm_sequence_demonstrations=true` to record the existing TLM melee navigation and attack behavior without taking control away from TLM.
- Continuous learning waits for the configured number of new complete sequence experiences; batch mode waits for `/maidmind learning train`.
- When the checkpoint is absent or empty, the training manager uses the behavior-cloning trainer in `tools/training/unified_combat_policy.py` to create a first candidate from the converted sequence dataset. `learning_initialization_epochs` defaults to 10 to bound first-run bootstrap time and remains configurable (1–500). Increase it only after reviewing validation loss and measured training duration. The trainer stops after five consecutive epochs without validation-loss improvement and retains the best-validation checkpoint; early stopping is disabled when no validation split is available.
- When a valid checkpoint already exists, subsequent updates continue to use `reinforcement_trainer.py` and REINFORCE.
- Candidate activation starts a new inference worker even when no previous worker exists. The checkpoint is persisted only after the candidate worker reports ready; schema checks remain active when replacing an existing worker.
- The first policy is therefore seeded by recorded complete action sequences. It is not trained from an empty dataset: at least two valid sequences are required by the dataset/trainer pipeline, and the normal continuous threshold is 64 new sequences.

### Optional demonstration collection

- Set the server config key `enable_tlm_sequence_demonstrations=true` to record TLM's existing melee navigation path and attack target as ordered demonstration labels.
- Keep `enable_initial_combat_policy=false`. The demonstration recorder intentionally disables itself when the legacy heuristic baseline is enabled.
- This collector only observes TLM behavior; it does not issue movement or attack commands and does not become part of the deployed policy.
- It records every valid adjacent waypoint that remains inside the local 17×17 grid, even when the full TLM path extends beyond that grid. The observed attack target is appended whenever it is present in the observation and the active attack task permits the attack; recording no longer depends on the entire path fitting inside the grid. If a visible attack target is present but the task cannot currently attack and no movement waypoint was recorded, the teacher emits a short five-tick WAIT token. A sequence is closed after a 20-tick reward window.
- Dataset conversion reports per-action token counts, token ratios, and the number of sequences containing each action. Review this distribution before training so missing attack/wait supervision is visible.
- The resulting records are written to `maidmind/combat_action_sequences.jsonl` and can be converted with `tools/dataset/prepare_sequence_dataset.py`.

### Python inference worker boundary

- `tools/training/inference_worker.py` loads a unified-policy checkpoint once and exposes a persistent newline-delimited JSON protocol for an external runtime.
- Requests use the same numeric and categorical encoded-observation fields persisted by Java. The worker checks numeric schema version, categorical schema version, feature fingerprint, numeric vector length/finiteness, fixed terrain-grid dimensions, entity count, and inventory array consistency.
- Entity, terrain-block, and equipment identifiers are mapped through the exact vocabularies stored in the checkpoint. Unknown categorical identifiers use vocabulary index 0 (padding/unknown). Inventory slots outside the checkpoint's trained slot shape are rejected to avoid silently dropping equipment context.
- Each response contains the model-generated ordered `actions` array and an explicit final `END_SEQUENCE` token. The worker does not inspect the Minecraft world, issue game commands, select alternate routes, or override the model.
- Standard output is reserved for protocol JSON. Startup and request failures are represented as JSON objects; Python diagnostics remain on standard error.
- At worker startup, standard-error telemetry records the resolved checkpoint path, SHA-256 digest, schema fingerprint, and device so candidate-worker activation can be correlated with the exact weight file. Every ten inference batches, the worker reports the per-batch sampling flags and noise scales, action-type counts, and mean action-type/conditional-head entropy and confidence. These probabilities describe the unperturbed policy logits; configured Gaussian exploration noise is reported separately. The diagnostics do not change action selection.
- Java owns the worker lifecycle, schedules requests asynchronously, validates returned sequences against the live world, and hands them to the exact waypoint executor. Continuous mode may set the request's `stochastic` flag to enable masked categorical exploration.

### Java inference process bridge

- `UnifiedPolicyProcess` owns one persistent Python inference worker launched with `ProcessBuilder`, an explicit Python executable, worker script, checkpoint, and device selection.
- The worker protocol is newline-delimited JSON. Java sends the immutable `EncodedCombatObservation` record and parses the returned ordered action tokens into the existing `CombatActionSequence` value type.
- Process startup and request/response I/O run on a dedicated daemon thread. The Minecraft server thread only submits a request and receives a `CompletableFuture`; it never waits for Python inference.
- The startup response and every inference response are checked for schema version and fingerprint compatibility. Returned action tokens are validated by `CombatActionSequence`, including token bounds and the final `END_SEQUENCE`.
- A malformed individual response completes only that request exceptionally. A process-level failure closes the bridge and completes queued requests exceptionally. Closing the bridge terminates the child process and pending requests.
- The process bridge itself does not access Minecraft entities or execute actions. The server runtime owns inference scheduling and passes validated model output to the separate sequence executor. No vanilla pathfinding or secondary combat policy is introduced.



### Java server lifecycle and inference scheduling

- Server config adds `enable_unified_combat_policy` (default true), `unified_policy_python`, `unified_policy_worker_script`, `unified_policy_checkpoint`, `unified_policy_device`, and `unified_policy_inference_interval_ticks`. The inference interval defaults to 5 ticks (4 Hz) and is constrained to 1–20 ticks. The worker must resolve to an existing file; the checkpoint may be absent until first-run training completes. Blank worker/checkpoint values use automatic discovery and world-scoped resolution; the executable can be a PATH command such as `py` or `python`.
- When enabled and a checkpoint exists, `UnifiedCombatInferenceRuntime` starts one persistent `UnifiedPolicyProcess` at server startup and closes it at server shutdown. If the initial checkpoint is absent, worker startup is deferred until bootstrap training creates and validates the first candidate. Missing paths or startup failures are logged and do not prevent the Minecraft server from starting.
- MaidMind registers a dedicated `maidmind:reinforcement_combat` task through the TLM `@LittleMaidExtension` API. The task appears in the existing maid task-selection GUI alongside built-in tasks such as farming and melee combat. It is selectable only while `enable_unified_combat_policy=true`.
- The dedicated task implements `IAttackTask` for the executor's live target-validation rules, but contributes no TLM brain tasks and disables random walking and panic behavior. This leaves movement and combat decisions to the unified policy.
- Every configured number of server ticks, eligible loaded maids currently assigned `UnifiedCombatTask` submit a fresh immutable environment observation. Built-in TLM attack tasks continue to use their own AI and are excluded from NN inference. Maids in the owner-commanded sitting pose or sleeping state are excluded from inference; an active sequence is cancelled on the next server tick if the maid enters either standby state. At most one request per maid is in flight. The server thread captures and encodes the observation; Python process I/O and model inference run on the worker thread.
- The runtime measures observation capture/encoding time, Python model inference time, and end-to-end request round-trip time. A periodic `[UnifiedPolicy][Performance]` log reports averages over the preceding 100 server ticks. Per-inference details are emitted at DEBUG level to avoid flooding normal logs.
- The Python worker runs model generation inside `torch.inference_mode()`, reports its measured inference duration in the JSON response, and synchronizes CUDA around the timed region when CUDA is selected.
- Completion is marshalled back to the logical server thread. Failed requests are logged and can be retried on a later scheduling interval.
- Generated sequences are handed to `UnifiedCombatSequenceExecutor` on the logical server thread. Changing the maid's selected task away from `UnifiedCombatTask` cancels any active sequence and prevents pending inference results from starting. The executor validates the complete sequence before accepting it, revalidates each waypoint and attack target while executing, and drives movement through the maid's `MoveControl` directly. It does not submit model waypoints to Minecraft navigation/pathfinding and does not call the legacy `CombatActionController`. Attack tokens resolve the original observation's target UUID and use the maid's `IAttackTask.canAttack` rule before applying a direct melee hit. WAIT tokens consume their requested tick duration. A waypoint that becomes unsafe, a stale target, a task change, entering the sitting/sleeping standby state, or a movement timeout cancels the remaining sequence; the executor never invents a replacement route or combat decision. Active sequences advance every server tick, independently of the slower inference request interval. When a sequence completes, the runtime captures the next observation, drains the maid's accumulated combat reward, and stores one complete `CombatSequenceExperience` record. Cancelled or interrupted sequences are not stored as successful training samples. Their accumulated reward is explicitly drained and logged as discarded so it cannot leak into the next completed sequence's reward. Sequence ticking is independent of inference-worker readiness: once accepted, an action sequence continues to advance even if the Python worker becomes unavailable or new inference is disabled.


### Reward-driven reinforcement learning backend

- `tools/training/reinforcement_trainer.py` adds a first reward-driven trainer for the unified sequence policy using REINFORCE with a normalized batch-reward baseline.
- One completed movement-and-combat sequence is treated as one policy decision. Its sequence log-probability is the sum of the selected action-type and matching argument-head log-probabilities; the complete sequence reward weights that joint probability.
- The trainer initializes from an existing unified-policy checkpoint and validates the numeric schema, categorical schema, fingerprint, and all categorical vocabularies before updating weights.
- The trainer writes a separate candidate checkpoint. It never overwrites the active inference checkpoint. Promotion must happen only after validation and an inference-worker restart at a safe sequence boundary.
- This implementation is a reward-driven REINFORCE policy-gradient update over completed sequence experiences. It is not PPO: behavior-time action probabilities and a value network are not persisted yet. Continuous collection uses masked stochastic action sampling; inference-only and batch collection remain deterministic.
- Run manually after preparing the dataset with `tools/dataset/prepare_sequence_dataset.py`:
  `py tools/training/reinforcement_trainer.py --dataset <combat_sequence_dataset.npz> --checkpoint <unified_combat_policy.pt> --output <unique-run-id>.candidate.pt`.
- At least two samples with nonzero reward variance are required. If all observed sequence rewards are identical, the trainer stops instead of applying an uninformative policy update.

### In-game learning mode commands

- The server operator can inspect the selected mode with `/maidmind learning status`.
- The mode is selected with `/maidmind learning mode <inference_only|continuous|batch>`. The command requires permission level 2 and is registered through Forge's `RegisterCommandsEvent`.
- A newly created world defaults to `continuous` so it can collect bootstrap demonstrations and train its first policy. Existing worlds retain their persisted mode; an explicitly saved `inference_only` setting remains inference-only.
- `continuous` and `batch` are connected to the background training manager and candidate-model activation lifecycle described below.
- The selected mode is persisted in world SavedData and restored on server start. Continuous mode starts background training after the experience count grows by learning_continuous_sample_threshold (default 64). Batch mode accumulates experiences until /maidmind learning train is invoked.
- /maidmind learning train is available only in batch mode and starts one background training run. /maidmind learning status reports the current mode, experience count, training state, and latest result.
- The manager snapshots the append-only JSONL dataset under a storage lock, converts that snapshot to NPZ, then invokes reinforcement_trainer.py. Dataset conversion and model updates run outside the Minecraft server thread.
- INFO logs report each training phase, snapshot/dataset/checkpoint sizes, Python output, epoch loss/reward/throughput, stage duration, and final status. `/maidmind learning status` also reports the current phase and experience-file size.
- The temporary training snapshot is always removed. A successfully consumed NPZ dataset is deleted after training to avoid retaining a duplicate cache; failed runs preserve the NPZ for diagnosis.
- Stopping the Minecraft server intentionally terminates the child training process. This is logged as a cancellation, not a model-training failure.
- Each run writes a uniquely named candidate checkpoint, preventing a later training run from overwriting or deleting a candidate that is still waiting for activation. The training manager keeps its single-run lock until the activation callback completes. The runtime waits until all in-flight inference requests and active sequences have finished, starts a second inference worker with the candidate, checks its schema version and fingerprint, and swaps workers only after the candidate reports ready. The candidate file is then promoted over the configured checkpoint so learned weights survive a server restart.
- If candidate startup fails, its schema differs, or the runtime stops before activation, the existing inference worker remains active and the temporary candidate file is removed. The completion callback releases the training lock on every terminal path. Continuous training retries after another configured number of new experiences.
- This is an initial online training loop, not full PPO. The trainer currently replays accumulated sequence experiences and does not persist behavior-time action probabilities or value estimates. A later PPO stage should add on-policy rollout storage, a value head, advantage estimation, and clipped policy updates.

## Neural episodic memory prototype

A small auxiliary memory experiment is implemented independently of the deployed combat policy:

- `tools/training/episodic_memory.py` builds one episode descriptor from the current observation, next observation, ordered action sequence, reward, and terminal flag.
- A compact MLP autoencoder compresses each descriptor into a configurable latent vector (64 dimensions by default) and reconstructs the descriptor during self-supervised training.
- The exported latent bank stores float16 vectors plus maid UUID, game time, and reward metadata. Cosine-similarity retrieval returns related past episodes.
- The prototype is trained offline from the converted NPZ dataset. It does not run in Minecraft, alter policy inference, or replace the exact replay records used by REINFORCE.
- Lossy latent memory is an auxiliary retrieval/index layer only. Exact replay data must remain available until a separate retention policy proves that deleting it does not harm training or evaluation.

Train it with:

```powershell
py tools/training/train_episodic_memory.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --checkpoint "run/saves/New World/maidmind/episodic_memory.pt" --memory "run/saves/New World/maidmind/episodic_memory_bank.npz" --device auto
```

The default latent width is 64; use `--latent-size` to experiment. This is an experimental memory encoder, not a replacement for the unified combat policy. Compare reconstruction loss and retrieval usefulness before connecting retrieved memory to policy inputs.


### Episodic-memory representation regularization

- The improved episodic-memory trainer standardizes each descriptor feature using mean and standard deviation fitted only on the training split. Standard deviations are clamped by `--minimum-feature-std` to avoid amplifying rare categorical/action features without bound. The normalization parameters are stored in the checkpoint and reused by the evaluator.
- Training combines normalized reconstruction MSE with VICReg-style latent regularizers: a variance penalty encourages each latent dimension to retain spread, while a covariance penalty discourages redundant dimensions. Defaults are `--variance-weight 0.1` and `--covariance-weight 0.01`; both can be tuned independently.
- The default batch size must be at least 2 because variance regularization requires multiple samples. The encoder still stores a 64-dimensional vector by default.
- Keep the previous checkpoint and latent bank. Train the regularized model to separate output paths, then compare effective rank, random-pair cosine, reconstruction metrics, and retrieval performance before considering replacement. This remains an offline auxiliary memory and does not alter the deployed combat policy.

### Episodic-memory semantic retrieval objective

- The next experimental encoder adds a reward-prediction head and a batchwise semantic contrastive objective. The reward head predicts the tanh-scaled sequence reward from the latent vector.
- Contrastive targets combine cosine similarity of the current observation with similarity of tanh-scaled rewards. The latent cosine neighborhood is trained to match this soft target distribution; state and reward similarities both contribute, so reward-only grouping is avoided.
- The total loss adds weighted reward-prediction and contrastive terms to reconstruction and VICReg losses. Defaults: `--reward-weight 0.2`, `--contrastive-weight 0.05`, `--contrastive-temperature 0.1`, `--target-temperature 0.2`, `--reward-similarity-scale 0.25`, and `--state-similarity-weight 0.5`.
- Evaluation reports reward prediction MAE/RMSE/correlation against a mean-reward baseline. Legacy checkpoints without the reward head remain loadable and report reward prediction as unavailable.
- Train to separate `episodic_memory_semantic.pt` and `episodic_memory_bank_semantic.npz` files. Compare retrieval metrics against both the VICReg model and random baseline. This remains offline and does not feed the combat policy.


### Episodic-memory retrieval evaluation

- `EpisodicMemoryIndex.query` supports excluding one or more bank indices, allowing leave-one-out retrieval without returning the query episode itself.
- `tools/training/evaluate_episodic_memory.py` validates the dataset, autoencoder checkpoint, and latent-bank fingerprints and metadata ordering before evaluation. It re-encodes the dataset and checks that the saved latent bank matches the checkpoint.
- Evaluation uses leave-one-out cosine retrieval and reports nearest-neighbor similarity, retrieved reward statistics versus the dataset baseline, and action-type histogram cosine similarity. An optional query index prints its retrieved episodes with maid UUID, game time, reward, and similarity. It also measures per-dimension latent spread, active dimensions, covariance effective rank, and random-pair cosine distribution to detect representation collapse. Reconstruction MSE is split across current observation, next observation, action sequence, reward, and terminal flag. Retrieved reward/action metrics are compared with a deterministic uniform-random leave-one-out baseline.
- This evaluation compares complete past episodes. Its descriptor includes next observation, selected actions, and reward, so it is an offline diagnostic. Live retrieval uses the separate ObservationQueryEncoder described in the live-observation integration section.


### Episodic-memory chronological holdout validation

- The episodic-memory trainer splits each maid's episodes chronologically: the latest fraction (20% by default) becomes validation data, while earlier episodes remain in the training set. Maids with only one episode remain in training because they cannot provide a within-maid temporal holdout.
- Descriptor normalization is fitted exclusively on training episodes. The autoencoder, reward predictor, contrastive objective, and latent bank are also built from training episodes only. The checkpoint stores exact split indices and the split strategy; the bank stores original dataset indices for validation.
- Run `tools/training/evaluate_episodic_memory_holdout.py` after training. It encodes held-out episodes as queries and searches only the training latent bank. It reports held-out reward prediction, reconstruction, retrieved reward, action-histogram similarity, and a deterministic random-training-bank baseline.
- The query descriptor still contains the complete held-out episode, including next observation, actions, and reward. This validates the full episode encoder offline. The separate current-observation query encoder provides the live decision-time interface and is evaluated independently.


### Live-observation episodic memory query and runtime connection

- The first live query experiment distilled full-episode teacher latents. It achieved high teacher cosine but poor held-out retrieval because the teacher includes future observations, actions, and rewards that are unavailable to a decision-time query.
- The current `ObservationQueryEncoder` trains directly from current observations. A reward head predicts signed `tanh(log1p(abs(reward)) / scale)` targets; the scale is fitted from the training split's 90th percentile of log reward magnitude and stored in checkpoint format version 3. This preserves separation between ordinary near-zero rewards and rare high rewards that plain `tanh(reward)` saturated together. The semantic contrastive objective aligns latent neighborhoods with current-state and transformed-reward similarity.
- The memory bank is encoded by the same current-observation encoder using training episodes only. Query and bank therefore share one embedding space without requiring unavailable future information.
- The chronological holdout split, training-only normalization, and bank metadata are preserved. `tools/training/evaluate_observation_query_encoder.py` evaluates held-out queries and reward prediction against a deterministic random-bank baseline.
- The live-query evaluator also reports train/validation reward quantiles, top-decile memory retrieval precision@k (including the uniform-random expectation), separate retrieval results for top-decile versus ordinary validation queries, and sampled current-state cosine/reward-gap correlation. These diagnostics help distinguish reward-distribution imbalance from a representation that groups similar observations with dissimilar outcomes.
- Train with `tools/training/train_observation_query_encoder.py`, exporting both a query checkpoint and a matching memory bank. The checkpoint format version is 3; the evaluator and runtime retain compatibility with version 2 checkpoints.
- The persistent Python unified-policy worker accepts optional `--episodic-query-checkpoint` and `--episodic-memory` arguments. It validates schema fingerprints, input/latent dimensions, and exact training split indices, then retrieves the five nearest experiences from the current observation.
- Forge server config exposes matching optional paths: `unified_policy_episodic_query_checkpoint` and `unified_policy_episodic_memory`. Both must be configured together. Empty values preserve the existing inference behavior.
- The Java process protocol includes the observation game time. Retrieval excludes every bank entry with `game_time >= current_game_time`, preventing same-tick and future experience leakage.
- `tools/training/memory_conditioning.py` builds one 64-dimensional context by softmax-weighting the five nearest historical latent vectors (cosine similarity, temperature 0.1). An empty history produces a zero vector.
- A memory-conditioned policy checkpoint declares `model_config.memory_size=64`. The policy projects the retrieved context into one additional Transformer encoder token, so the decoder can attend to episodic context while generating the complete action sequence. Legacy checkpoints omit this field and retain their original behavior.
- `tools/training/train_memory_conditioned_policy.py` fine-tunes an existing policy checkpoint with chronological memory contexts. It reuses the query checkpoint's per-maid train/validation split and only exposes bank entries from strictly earlier game times for every sample.
- The inference worker passes the retrieved context into the policy only when the checkpoint is memory-conditioned. It still returns retrieved metadata for diagnostics. A memory-conditioned checkpoint requires both configured query-checkpoint and memory-bank paths.
- `reinforcement_trainer.py` also reconstructs the same historical contexts when updating a memory-conditioned checkpoint. The Forge training manager passes the configured query and bank paths to this stage.


### Independent state-retrieval and reward-prediction heads

The current-observation query encoder has a separate two-head experiment (checkpoint format version 4). The state encoder maps normalized observations into the 64-dimensional retrieval space. A second network reads the same normalized observation and predicts the transformed episode reward; it has independent parameters and receives no gradient from the retrieval objective. This prevents reward-prediction loss from directly reshaping the retrieval embedding. The original two-head checkpoint used state-only contrastive targets (`state_similarity_weight=1.0`) as the candidate-generation baseline.

Train into separate files so earlier experiments remain available:

```powershell
py tools/training/train_observation_query_encoder.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --output "run/saves/New World/maidmind/episodic_memory_query_two_head.pt" --memory-output "run/saves/New World/maidmind/episodic_memory_bank_query_two_head.npz" --device auto
```

Evaluate with the standard held-out evaluator:

```powershell
py tools/training/evaluate_observation_query_encoder.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --query-checkpoint "run/saves/New World/maidmind/episodic_memory_query_two_head.pt" --memory "run/saves/New World/maidmind/episodic_memory_bank_query_two_head.npz" --top-k 5 --device auto
```

The evaluator and inference worker select the query encoder architecture from checkpoint format versions 2, 3, and 4. The two-head format is the current live-query model.



The two-head checkpoint and bank can be connected to the combat policy with a separate fine-tuning step. Keep the original policy checkpoint unchanged and write the memory-conditioned candidate to a new path:

```powershell
py tools/training/train_memory_conditioned_policy.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --checkpoint "run/saves/New World/maidmind/unified_combat_policy.pt" --episodic-query-checkpoint "run/saves/New World/maidmind/episodic_memory_query_two_head.pt" --episodic-memory "run/saves/New World/maidmind/episodic_memory_bank_query_two_head.npz" --output "run/saves/New World/maidmind/unified_combat_policy_memory.pt" --device auto
```

After validating the candidate, configure `unified_policy_checkpoint` to the new policy and set `unified_policy_episodic_query_checkpoint` and `unified_policy_episodic_memory` to the exact query checkpoint and bank used for fine-tuning. Do not pair a memory-conditioned policy with a different query encoder or bank: the runtime validates schema, latent size, and split identity. The original non-memory checkpoint remains usable by setting `unified_policy_checkpoint` back to its original file.

### Reward-aware candidate-generation experiment

The two-head trainer now supports a mixed state/reward semantic contrastive target for the retrieval embedding. Its default `state_similarity_weight=0.75` gives current-state similarity the larger contribution while allowing transformed-reward similarity to shape the embedding neighborhood. `reward_similarity_scale` controls how quickly transformed rewards become dissimilar. The independent reward-prediction head remains isolated from retrieval gradients.

This experiment is intended to improve the first-stage candidate pool, not to replace reward reranking. Train separate checkpoints and banks, preserve the original state-only checkpoint, and compare held-out candidate top-decile recall/precision at pool sizes 100, 250, 500, and 1,000. Also monitor final Precision@5 and action-histogram cosine so gains in reward retrieval are not mistaken for behaviorally relevant retrieval. The experiment is offline and does not change runtime retrieval or action selection.


### Reward-based reranking diagnostics for live episodic retrieval

The live-observation evaluator additionally tests a two-stage retrieval experiment. It first forms candidate pools from state-encoder cosine similarity (20, 50, and 100 candidates), then reranks within each pool using historical reward percentile. The combined score is per-query standardized state similarity plus a configurable reward-percentile weight. This is an offline diagnostic only: it reports overall retrieved reward, positive-reward rate, top-decile Precision@K, action-histogram cosine, retained state similarity, candidate-pool top-decile recall, and separate metrics for high-reward versus ordinary validation queries. Every metric also has a delta against the zero-reward-weight state-only baseline for the same candidate size. The optional `--reranking-csv` argument exports the complete sweep as a UTF-8-BOM CSV for later analysis and graphing. A zero reward weight is the state-only candidate-pool baseline. The sweep does not change the trained encoder, exported bank, or Minecraft runtime.


#### Expanded episodic retrieval candidate diagnostics

The reward-reranking experiment now separates candidate-generation quality from final ranking quality. The default candidate pools are 100, 250, 500, and 1,000 nearest states, followed by a finer historical-reward weight sweep from 0.0 through 2.0. Evaluation records both candidate-pool top-decile recall and precision, compares candidate precision with the memory-bank random expectation, and reports precision lift. This reveals whether high-reward experiences are absent from the state-similarity candidate pool before reranking begins.

The CSV remains an offline diagnostic. Action-histogram cosine is measured against held-out actions for evaluation and must not be used as a live reranking feature because the action histogram of a live query is not known before the action is selected. No runtime policy or memory retrieval behavior is changed by this sweep.

### Periodic background training for live-observation episodic memory

- In `continuous` and `batch` learning modes, `LearningTrainingManager` also trains the current-observation `ObservationQueryTwoHeadEncoder` from the same immutable experience snapshot used by policy training.
- This is periodic retraining from the full accumulated dataset, not per-sample online gradient updates. Continuous mode starts a run after `learning_continuous_sample_threshold` new completed sequences; batch mode runs when `/maidmind learning train` is requested.
- The episodic query model is trained independently from the unified combat policy. The state-retrieval head uses state-only contrastive targets (`--state-similarity-weight 1.0`), while the separate reward head learns reward prediction. This deliberately preserves the state-only candidate-generation baseline after the mixed state/reward candidate-generation experiment reduced candidate recall and precision.
- Each run writes separate artifacts beside the world experience log: `episodic_memory_query_online.pt`, `episodic_memory_bank_query_online.npz`, and `episodic_memory_online_reranking.csv`. These are candidate/evaluation artifacts; the runtime-configured episodic-memory checkpoint and bank are not overwritten or activated automatically.
- The evaluator uses the latest-per-maid chronological holdout and exports candidate-pool recall/precision plus reward-reranking sweeps for candidate sizes 100, 250, 500, and 1,000, with reward weights 0.0, 0.5, 1.0, 1.5, and 2.0. Logs include the complete evaluator output.
- `learning_episodic_memory_epochs` controls the encoder training duration (40 epochs by default). Increase it only after measuring training time and validation quality.
- The manager reports the latest episodic-memory training/evaluation result through `/maidmind learning status`. A candidate is retained for inspection even when its metrics are weak; it is not connected to live retrieval until a later evaluation explicitly justifies activation.


## Unified policy runtime and training path configuration

The unified policy runtime and background trainer share two server-config paths with automatic defaults:

- `unified_policy_worker_script`: absolute path to the repository's `tools/training/inference_worker.py`. A blank value is discovered by walking upward from the process working directory; the generated Forge config stores the discovered absolute path when available.
- `unified_policy_checkpoint`: absolute path to the active policy checkpoint file. A blank value resolves to `<world-save>/maidmind/unified_combat_policy.pt`, keeping checkpoints world-scoped. The learning manager creates its parent directory and verifies that it is writable.

Explicit relative paths are rejected. The worker script must be an existing regular file. The checkpoint path must identify a file, not a directory. Empty worker/checkpoint values use automatic resolution; startup fails only when resolution or validation fails.

The trainer derives its companion scripts from the worker location:

- `../dataset/prepare_sequence_dataset.py`
- `reinforcement_trainer.py`
- `unified_combat_policy.py`
- `train_observation_query_encoder.py`
- `evaluate_observation_query_encoder.py`

The first three are required for policy training. The two episodic-memory scripts are optional; if either is missing, episodic-memory training is skipped while policy training can continue.

At server startup, both the inference runtime and learning manager resolve and validate their paths. Errors identify the missing or invalid setting and the resolved file paths. Worker discovery searches repository ancestors for the exact `tools/training/inference_worker.py` file, then derives companion training scripts and the dataset converter from that worker location.

For a development checkout, point `unified_policy_worker_script` at the absolute path ending in `TLMNN/tools/training/inference_worker.py`. Point `unified_policy_checkpoint` at a file under the active world's `maidmind/` data directory, for example `run/saves/<world>/maidmind/unified_combat_policy.pt` resolved to an absolute path on the server machine. Preserve the existing experience JSONL, schema, and checkpoint files when changing these settings.

## Live inference performance instrumentation

The unified-policy runtime reports interval averages and wall-clock `observedHz` in `[UnifiedPolicy][Performance]` and emits a per-request `[UnifiedPolicy][InferenceBreakdown]` DEBUG record. The reporting window closes every 100 server ticks, while its elapsed duration is measured with a monotonic clock so server lag does not masquerade as low worker throughput. Timings are intentionally split across execution boundaries:

- Minecraft server thread: observation capture, feature encoding, server-thread dispatch delay, and sequence activation.
- Java-to-worker transport: request serialization, worker queue wait, process input write/flush, response wait, and response JSON parsing.
- Python worker: request JSON parsing, input validation and tensor preparation, episodic-memory retrieval, and autoregressive policy generation.
- `endToEndMs` is the measured submit-to-server-thread completion time; worker compute and server-thread dispatch are separately visible.

Worker timing fields are diagnostic only and do not alter action selection, inference cadence, rewards, datasets, or checkpoint compatibility. Compare the largest stage averages before changing model size, device, inference interval, or server workload.

## Combat policy performance evaluation

- `tools/training/evaluate_combat_policy.py` evaluates a saved unified-policy checkpoint against a separately collected sequence dataset.
- It reports teacher-forced action-token accuracy, full-sequence exact match including action arguments, movement-cell accuracy, attack-target accuracy, wait-duration accuracy, sequence loss, action confusion, and the held-out dataset's recorded reward distribution.
- Evaluation datasets must remain separate from policy training data. Use a reserved world with the matching feature schema and do not train on its recorded sequences.
- This offline evaluator measures imitation/prediction quality only. It does not measure live combat win rate, survival, or damage efficiency. Those require a controlled in-game benchmark.
- See [combat policy evaluation](combat_policy_evaluation.md) for the repeatable workflow.



## Persistent command settings

- `/maidmind learning mode` and `/maidmind respawn mode` are independent world-level settings.
- Both values are stored in one `MaidMindWorldData` SavedData record in the overworld data storage (`data/maidmind_settings.dat`).
- On `ServerStartedEvent`, the controllers load the saved values before players can join. If the data file or learning-mode key is absent, learning defaults to `continuous` for first-run bootstrap; an invalid saved learning-mode ID falls back to `inference_only`. Respawn defaults to `disabled`.
- Changing either command updates the in-memory controller and marks the SavedData record dirty so Minecraft includes it in normal world saves and autosaves.
- On server shutdown, controller references are released. A later login/server start reloads the settings from the same world save.
- The settings are shared by all players in that world, matching the existing operator-only command permissions; they are not stored per-player.


## Automatic policy paths and first-run bootstrap

- The inference worker path is discovered by walking upward from the process working directory for `tools/training/inference_worker.py`; an explicit absolute server-config path overrides discovery.
- An empty checkpoint setting resolves to `<world-save>/maidmind/unified_combat_policy.pt`. Each world therefore owns its checkpoint alongside its sequence experience data.
- A new world starts in `continuous` learning mode. Existing worlds keep their persisted mode.
- Until the first non-empty checkpoint exists, TLM melee path/attack demonstrations are collected automatically so the initial behavior-cloning run has sequence data. Their reward window is opened only when no policy sequence is active. Generation tags prevent a demonstration from draining a policy reward window that starts later; optional demonstrations overlapping policy execution keep their action labels and use zero demonstration reward. After the first checkpoint is activated, automatic bootstrap demonstrations stop unless the optional demonstration setting is enabled.
- The trainer creates the checkpoint parent directory and performs initial behavior cloning after the configured sequence threshold is reached. The inference worker starts after the candidate checkpoint passes worker/schema validation and is safely activated.
- The first successful inference response in each server session is announced once in the in-game chat. The announcement waits until a response succeeds and at least one player is online, retrying on later successful responses when nobody is connected. This includes first-run activation after initial training. Each background policy-training run also announces its start and completion/failure; chat messages are scheduled onto the logical server thread.
- Initial behavior-cloning training flushes batch progress approximately five times per epoch and logs each epoch's duration, total elapsed time, and estimated remaining time. These lines are forwarded into the Minecraft background-training log so a long first run remains observable.

## Shield defense actions

The unified action sequence includes RAISE_SHIELD and LOWER_SHIELD. RAISE_SHIELD starts native LivingEntity shield use from the maid's held hand; Minecraft owns the raise delay, facing validation, damage blocking, knockback, and shield durability. WAIT and movement steps can preserve the raised shield. ATTACK_TARGET stops shield use before attacking. A sequence can leave the shield raised for the next policy decision; cancellation always releases item use.

The v6 observation adds holding_shield, shield_raised, shield_blocking, and shield_durability_ratio. Forge ShieldBlockEvent records only successful blocks and adds configurable block-count and blocked-damage rewards. The action vocabulary now has six output classes, with BEGIN_SEQUENCE moved outside the action ID range. Existing v5 datasets/checkpoints remain isolated from v6 artifacts.

## Ranged combat and ammunition accounting

The observation vector represents ranged equipment generically: `holding_ranged_weapon`, `ranged_weapon_range`, `ranged_weapon_cooldown`, and `ranged_ammo_count`. Arrow and firework counts remain separately available for reward accounting. The sequence executor resolves a generic ranged-weapon descriptor containing effective range, cooldown, projectile velocity, and Infinity eligibility; bow/crossbow differences are confined to descriptor creation. This lets additional ranged weapon types reuse the same policy features and execution path. The existing melee attack path remains the fallback when ranged firing cannot be performed.

Ammunition costs are accumulated from net inventory decreases between the initial and final observations of each completed policy or demonstration sequence. Arrow and firework penalties are independently configurable. Generic ranged-weapon features were introduced in schema v5; current shield-enabled schema v6 writes combat_action_sequences_v6.jsonl and uses unified_combat_policy_v6.pt. v5 datasets and checkpoints remain untouched and must not be mixed with v6 training.

Current limitations: crossbow firework rockets, multishot, and the native crossbow loading animation are not implemented.

## Unified combat movement speed limits

- The unified policy outputs waypoint coordinates and action tokens; it does not provide a free-form movement velocity.
- `UnifiedCombatSequenceExecutor` supplies a TLM `MoveControl` speed modifier capped at `1.0`. The maid's own `Attributes.MOVEMENT_SPEED` remains the base movement attribute.
- Touhou Little Maid's `MaidMoveControl` remains in control of movement physics. Its native swimming path applies the 3x speed behavior, which is intentionally preserved for NN-controlled combat.
- The speed cap is scoped to the unified combat executor. It does not modify normal maid tasks or globally change maid attributes.

## Movement efficiency reward

Each completed unified-policy sequence receives `reward_move_action_penalty` once per explicit `MOVE_TO_CELL` token (default `-0.005`). The value is configurable in the server TOML and is added to the sequence reward together with combat-event and formation rewards. The cost applies to policy-selected waypoint actions only; automatic movement used by `ATTACK_TARGET` to close distance is excluded so the policy can still pursue enemies. This reward-only change does not alter the observation schema, action vocabulary, or checkpoint compatibility. It affects newly recorded experiences and leaves existing world data untouched.

During each active `MOVE_TO_CELL` action, the executor samples horizontal distance to the waypoint every 20 server ticks. It subtracts the current distance from the previous sample distance to measure progress toward the requested cell. When progress is below `reward_move_min_progress_per_second` (default 0.25 blocks), `reward_move_no_progress_penalty_per_second` (default -0.05) is added to the active sequence reward. This catches blocked movement such as repeatedly jumping into a tall wall without penalizing vertical motion or sideways displacement as progress. A low-progress sample triggers up to three safe adjacent detour attempts from the captured 17×17 terrain grid. Candidates must be standable, within one block of the current floor height, free of live block collisions and lava, and not previously attempted for that waypoint. Reaching a detour grants `reward_move_recovery_bonus` (default 0.05) and the original waypoint is retried. If no safe detour is available or the recovery budget is exhausted, the waypoint is skipped so the sequence continues. The next inference captures the updated maid position and terrain, while existing recent-sequence working memory carries the completed action summary and bounded reward, including the no-progress penalty and recovery bonus. No teleport or vanilla pathfinder is used; no observation schema or checkpoint format change is required.


## Owner-follow distance reward and teleport policy

- During an active unified NN action sequence, the executor retains its owner-follow restriction handling and cancels movement timeouts without teleporting the maid to its owner.
- Touhou Little Maid 1.20.1 also directly calls `EntityMaid.teleportToOwner(LivingEntity)` from both `MaidFollowOwnerTask` and `PersistentEntitySectionManagerMixin`, and its `SchedulePos#tick` periodically teleports home-mode maids to the schedule/home restriction center through `SchedulePos#teleport` -> `TeleportHelper.teleportToRestrictCenter` -> `EntityMaid.randomTeleport`. Changing the maid's follow restriction alone cannot stop these calls.
- MaidMind registers `maidmind.mixins.json` through the jar manifest. MixinGradle generates `maidmind.refmap.json`. `EntityMaidTeleportMixin` injects at the head of `teleportToOwner`, and `SchedulePosTeleportMixin` injects at the head of `SchedulePos#teleport`.
- Both injections use `MaidTeleportGuard.suppressesAutoTeleport(maid)`: on the logical server, teleports are cancelled while either unified policy execution is active for that maid or commander control is active (RuleCommander/NeuralCommander enabled, the maid has an ACCEPTED/EXECUTING/INTERRUPTED commander order, or the maid is a registered member of an active arena episode). Arena commanders are scoped instances, so the global enabled flags do not report them; arena membership is checked by UUID registration (`ArenaController.maidIds`/`memberIds`), not by box/range containment, which keeps suppression active across episode respawns, the up-to-40-tick gap before the first order, HOLD/rally orders, and orders that became terminal (target lost/completed) between decisions without affecting unregistered wanderers. This blocks owner-follow, chunk-unloading, and schedule/home auto-warps without modifying Touhou Little Maid itself.
- Arena maids have home mode enabled but no configured schedule positions, so TLM's schedule restriction center resolves to `BlockPos.ZERO`; without this guard the periodic `SchedulePos#tick` teleport warps them to the world origin.
- Outside commander control and active NN sequences, the original TLM teleport methods run unchanged.
- Once per second, an active sequence receives an owner-distance penalty when the owner is alive and in the same dimension and no hostile entity is within the 64-block combat-perception radius.
- The penalty starts beyond `reward_owner_distance_start` and grows as `weight * (exp(exponent * excessDistance) - 1)`, capped by `reward_owner_distance_max_per_second`.
- The four distance parameters are server-configurable. This reward is accumulated by the existing active sequence window; idle time is ignored and no observation/action schema change is required.
- Pausing the penalty near hostiles allows the maid to leave formation to pursue enemies without being punished for useful combat movement.

## Training resource and server tick profiling

Background training keeps its existing per-stage wall-clock summaries (Python stage started/completed) and adds [Learning][Resource] samples every five seconds while a Python stage is running. Each sample includes the child process PID, CPU time converted to machine-wide CPU percentage, host CPU load, host physical-memory usage, and JVM heap usage. These samples are emitted independently of Python stdout so long GPU batches still produce resource telemetry.

CUDA training scripts append per-epoch GPU utilization and memory metrics: device name, device-wide memory use, PyTorch allocated/reserved memory, and peak allocated/reserved memory. CUDA utilization is reported as -1 when the installed PyTorch/driver cannot expose it. CPU-only runs report CUDA metrics as unavailable.

ServerTickPerformanceMonitor measures both start-to-start tick intervals and the duration from the mod's server-tick START handler to its END handler. [ServerPerformance] summarizes 100 ticks; [ServerPerformance][LongTickInterval] and [ServerPerformance][LongTickWork] immediately report intervals or handler work of at least one second. Each long-tick record indicates whether a training run overlapped the measured time range. The monitor uses monotonic time and does not change tick scheduling or training behavior.

The tick-work duration covers the server tick from Forge's START event through this mod's END-event handler, including the mod's registered END-event work. It is not a full profiler for every other mod's event listener. Start-to-start interval also includes time spent between ticks, making it useful for detecting scheduler stalls and long pauses.


## Inference-only owner chunk-range guard

In every learning mode, UnifiedCombatSequenceExecutor constrains every NN-issued waypoint and attack-approach destination to a horizontal circle around the maid's live owner. The radius is derived from the smaller of the server's configured view distance and simulation distance, minus the configurable `unified_policy_owner_range_safety_chunks` margin (default 3 chunks, 48 blocks). If a requested destination lies outside this radius, its X/Z coordinates are projected onto the circle. This prevents policy-directed movement from intentionally crossing the owner's loaded/entity-simulation range while still allowing tangential movement and movement back toward the owner.

The guard is evaluated on the logical server thread when each movement target is issued. It applies in inference_only, continuous, and batch modes, and only to unified NN combat movement; normal Touhou Little Maid tasks remain unchanged. If the owner is absent, dead, or in another dimension, the executor leaves the target unchanged because no valid owner-centered boundary can be calculated.

## Maid-to-maid combat coordination

Numeric observation schema v7 adds four values to every entity slot:

- `ally_proximity`: sum of `exp(-distance / 16)` from the observed entity to other loaded maids, scaled by 1/8 and clamped to [0, 1].
- `nearby_ally_count`: number of other loaded maids within 16 blocks of that entity, scaled by 1/8.
- `mean_ally_distance`: mean distance from the entity to other loaded maids in the observing maid's 64-block perception region, normalized by 128 blocks. An empty ally set uses the maximum normalized distance.
- `ally_targeting_count`: number of other active unified-policy sequences whose selected target is that entity, scaled by 1/8.

The executor retains each sequence's selected hostile target until the sequence ends, including after a ranged projectile is launched. Observation capture can therefore expose team target agreement even while another maid is finishing its attack sequence.

When at least two active sequences select the same hostile target, damage events add `reward_team_damage_weight` to each participant per damage point and `reward_team_assist_weight` to participants other than the direct attacker. A defeat adds `reward_team_defeat_bonus` to each participant. Defaults are 0.15, 0.10, and 1.0 respectively. These rewards are sequence-scoped and require a real hostile damage/defeat event; proximity alone is not rewarded.

Schema v7 changes each entity slot from 12 to 16 numeric values and therefore changes the model input size. Existing v1-v6 world data and checkpoints remain untouched. The Python model infers the entity-slot width from the input size and continues to load legacy 12-feature checkpoints; v7 training creates a new 16-feature checkpoint.

Sequence JSONL files, schema sidecars, converted datasets, and online episodic-memory artifacts all carry the schema version in their filenames. On the first v7 startup, an existing generic v6 schema sidecar is copied to `combat_feature_schema_v6.json` before the generic compatibility alias is updated. This keeps historical v6 sequence logs convertible without mixing them into v7 training. The dataset converter derives versioned default sidecar/output paths from `combat_action_sequences_vN.jsonl` and retains generic defaults for legacy unversioned input.

## Recent sequence working memory

- The unified combat policy receives a per-maid short-term history of up to thirty previously completed sequences. Each entry summarizes normalized counts for the six action types, the bounded sequence reward, terminal outcome, sequence length, and the first seven normalized maid-state features.
- Runtime history is maintained in memory on the logical server thread and updated only after a complete sequence has been recorded. It is reset when the inference runtime starts/stops; no world save, experience log, or checkpoint is rewritten to seed the live buffer.
- Dataset conversion reconstructs strictly earlier history entries per maid in game-time order from the existing append-only sequence log. Histories are left-padded with zeros and never include the sample being predicted.
- The policy projects thirty ordered 16-feature summaries and uses decoder-to-history multi-head cross-attention. A scalar gate controls the attention residual and starts at zero, so upgrading a legacy checkpoint preserves its original policy outputs exactly until REINFORCE learns to use history.
- Inference automatically expands legacy checkpoints in memory. To persist the migration, run `py tools/training/upgrade_checkpoint_recent_history.py --checkpoint <checkpoint-path> --in-place`; the script creates a `.pre_recent_history.bak` backup and verifies the converted checkpoint before replacing the original. The observation schema and existing model weights remain unchanged.
- This short-term context is separate from optional Episodic Memory retrieval. The two may be used together.

## Batched inference and player-distance priority

- The Java inference process collects up to eight pending maid observations into a microbatch. It waits at most 3 ms after the first request, so low-traffic batches do not wait for the full capacity.
- The Python worker accepts an array of observations and prepares their numeric, categorical, terrain, equipment, episodic-memory, and recent-sequence-history tensors together. The unified Transformer encodes and autoregressively generates the batch in shared model passes; each maid retains its own stochastic setting, exploration noise, history, retrieved memories, and action sequence.
- The runtime sorts eligible tracked maids by their minimum squared distance to any online player before submitting observations. This makes nearby maids enter the FIFO inference queue first. If no player is online, the tracked-maid order is retained.
- Batch size and collection delay are emitted in DEBUG logs. Existing per-maid queue, worker, round-trip, and server-dispatch timings remain available to distinguish batching delay from model compute and Minecraft scheduling.
- Single-observation callers remain supported. Batching changes transport and tensor execution only; it does not merge maid state, rewards, histories, or action execution.


## Cover-aware movement and break-contact (schema v8)

- The current `CombatFeatureSchema` is v8. The 17×17 terrain grid now has ten numeric values per cell: the existing presence mask and eight terrain features, followed by `hostile_exposure`.
- `CombatObservation.capture` selects up to four nearest nearby entities that implement Minecraft's `Enemy` marker, are not allied to the maid, and are within the configurable 32-block cover radius. `TerrainObservation.capture` tests each standable candidate cell using the existing block-collision ray helper from each selected hostile's eye position to the candidate maid eye position. Exposure is visible-hostile count divided by sampled-hostile count, in [0, 1]. Non-standable cells are skipped. Only immutable values and the sampled count are retained.
- The default sampling limits are `combat_cover_max_hostiles=4` and `combat_cover_hostile_radius=32`. Both are server-configurable. The existing observation-capture profiler includes this additional ray work; closed-loop performance must be checked before increasing either limit.
- At sequence completion, `CombatRewardTracker.calculateBreakContactReward` evaluates a potential difference only if a hostile is present in an endpoint observation and the maid is at or below 35% health at either endpoint or has received at least 2 damage during the active sequence. The potential combines center-cell exposure reduction (weight 0.25) and increase in nearest-hostile distance normalized by an 8-block cap (weight 0.25). The combined reward is clamped to ±0.5. The trigger, weights, distance cap, enable switch, and reward cap are configurable.
- If the maid is already beyond the existing owner-distance follow threshold and the sequence increases its distance from the owner, the break-contact reward is suppressed. No reward is granted for merely remaining hidden or alive; existing combat-event, survival, formation, team coordination, and movement rewards retain their own logic.
- Schema v8 changes the terrain token width from 9 to 10 and adds 289 numeric inputs. The Python policy supports both 9-value legacy and 10-value current terrain tokens. `upgrade_checkpoint_schema_v8.py` writes a separate v8 checkpoint, preserving the existing nine `terrain_projection.weight` columns and zero-initializing the new exposure column. Existing v7 checkpoints, JSONL logs, schemas, datasets, and episodic-memory artifacts remain untouched. The migrated model initially matches v7 behavior for zero exposure values and requires REINFORCE fine-tuning with v8 experience.
- Evaluation must compare v7 and v8 on open ranged terrain, cover-rich ranged terrain, low-health retreat with/without cover, and melee-only encounters. Track hostile exposure, ranged damage rate, low-health survival/disengagement, owner separation, return-to-combat rate, observation-capture time, and end-to-end inference latency. Offline teacher-forced metrics do not establish closed-loop Minecraft combat performance.

## Episodic background training control

- Automatic episodic query-encoder training and evaluation are disabled by default with `learning_episodic_background_enabled=false`. This gate affects only candidate generation; configured memory-conditioned policy training and inference continue to use their configured query checkpoint and bank unchanged.
- When enabled, the automatic stage is considered after policy dataset conversion and runs only after at least `learning_episodic_background_interval_samples` new sequences since the previous attempt (default 4096). The world-local `maidmind/episodic_background_state.properties` file stores the attempt sample count, last successful sample count, and status. Failed attempts also advance the interval; a restart does not reset it.
- On a world with no state file, startup records the current experience count as the baseline. This avoids immediately processing a large pre-existing dataset when automatic background training is first enabled.
- Normal `/maidmind learning train` requests do not override the disabled setting. `/maidmind learning train episodic` explicitly requests a one-shot episodic run in batch mode and bypasses the enable gate and interval once; the request is recorded in the same world-local state.
- Each completed candidate is written into a uniquely named directory under `maidmind/episodic_memory_candidates/`. The trainer and evaluator write only into a pending directory; it is promoted to a managed generation only after both complete successfully and all expected artifacts exist. Failed pending output is cleaned up without touching prior generations.
- Only directories carrying MaidMind's generation manifest are managed. After a successful new generation, the oldest managed generations are removed until at most five remain. A generation containing a configured query checkpoint or memory bank is protected. Existing fixed-name artifacts, configured files outside the managed directory, and unmanaged files are never selected for pruning.
- The candidate bank is not activated automatically. Runtime memory-conditioned paths remain controlled by the existing server configuration. When those paths are configured while automatic background refresh is disabled, the server log warns that the configured bank remains active without automatic refresh.
- Disabling this stage does not change the unified Transformer policy training or inference path. The stage remains a background child-process operation; Minecraft world/entity access stays on the logical server thread.

## Commander observation features (judgment materials)

- Arena combatants are registered by UUID at spawn (`ArenaController.maidIds`/`enemyIds`/`memberIds`, shared with `CommanderScope.memberIds`). Arena observation (`RuleCommander`/`NeuralCommander`), episode-end detection, feature extraction, commander target checks, and teleport suppression use only those registered UUIDs; the arena box is only used for the terrain cell grid and for cleaning up unregistered leftovers. On restore, episode reset, and every 20 ticks while active, unregistered maids/enemies inside the arena box are discarded (covering legacy entities surfaced by force-loaded chunks), while anything outside the box and combatants registered to another running arena are untouched. Global commanders (`scope == null`) keep their existing range scans.
- Arena-scoped destinations from `RuleCommander`, `NeuralCommander2`, and manual arena MOVE commands pass through the `CommanderFeatures` destination reachability filter: a destination inside a walkable non-edge cell reachable from the maid's cell graph is kept; a non-walkable, unreachable, out-of-box, or outermost-ring edge-cell destination snaps to the nearest reachable walkable non-edge cell center. When no reachable non-edge cell exists the original destination is kept and logged. Edge cells (cells touching the arena box border) remain in the terrain feature grid and client visualization, but are excluded as destination candidates; destination candidate features presented to the NN mark edge cells `reachable: false` consistently. Snapped, kept-unreachable, and edge-snapped counts are logged and included in `commander_stats.json` as `snappedDestinations`, `keptUnreachableDestinations`, and `edgeSnappedDestinations`. No line-of-sight condition is applied to ranged destinations by this filter.
- `CommanderFeatures` derives observation-only features during each 40-tick `RuleCommander` decision and never issues orders or changes existing commander decisions/rewards. Trajectory records carry top-level `"schemaVersion":2`.
- Every maid trajectory entry records `"mask"` with boolean validity preconditions: `heal` (edible item possessed and health below max), `defend` (shield possessed), `ranged` (bow and arrows possessed AND at least one enemy with 見通し from the maid's eye position), `melee` (at least one reachable enemy: in arena scope an enemy cell reachable on the cell graph, otherwise distance below 32 blocks), `guard` (in arena scope the post cell is walkable and reachable on the cell graph; otherwise true), and `move`/`hold` (always true: they need no item or target precondition and the executor always accepts them). Global commanders have no cell graph and keep `melee`/`guard` fallback behavior.
- Only arena scopes (non-null `CommanderScope`) compute the 3-block cell grid over the arena box (about 28x28 cells for the 81x81 arena box, centers at one block above the arena floor) and per-enemy capabilities; their enemy list is the registered enemy UUIDs only. Global commanders record masks only.
- Walkable cells require solid ground, two collision-free blocks above the floor, and no cover in the body space. Per-cell features are all-enemy visibility (`exposure`), ranged-only visibility (`rangedExposure`: visible ranged enemies divided by all ranged enemies, 0 when none), `meleeThreat` (nearest melee enemy distance in blocks, -1 when none), nearest-enemy distance, whether any enemy has line of sight to the cell, `approachRisk` (maximum over enemies of effective `meleeDamage / max(1, distance)`), and `lethalRisk` (true when any enemy has effective `meleeDamage >= 20` and `distance <= 6`). Non-walkable cells keep `approachRisk = 0` and `lethalRisk = false`. Cover only helps against ranged enemies, so ranged visibility is the metric for cover evaluation.
- For arena maids, `"candidates"` records the maid's current cell plus up to eight nearest-walkable cells around 9-block points in the eight compass directions. Existing candidate fields describe the shortest path: reachability, Dijkstra shortest path time at 0.25 blocks/tick, all-enemy visibility-weighted path time, the longest consecutive exposed run, destination `exposure`, `rangedExposure`, `meleeThreat`, nearest-enemy distance, and enemy visibility. Each candidate also reports a minimum-visibility path (Dijkstra with edge cost transit ticks * (0.05 + `rangedExposure` of the entered cell)): `hiddenPathTime`, `hiddenPathExposure` (ranged visibility weighted by transit ticks), and `hiddenMaxExposedRun`, plus `approachRisk` and `lethalRisk`. Arena records add a top-level `"enemyFeatures"` list with type, ranged-capability heuristic (`resurrecttf` namespace or known vanilla shooters), max health, current `health`, movement speed, `distSquadCentroid`, and `weaponClassDamage` (historical mean actual damage per hit against that enemy type for `normal`/`beam`/`explosive` weapon classes, looked up from the outcome stats table at decision time and `-1` when no data), `attackDamage` (entity `ATTACK_DAMAGE` attribute value, `-1` when absent), `meleeDamage` (effective damage: max of positive `attackDamage` and observed per-hit max), `observedMeanDamage`, `observedMaxDamage`, and `observedDamageHits` (damage received per hit from that enemy type recorded by `CommanderOutcomeStats` for arena maids; zero when unobserved), plus position. The observation-only stats snapshot also exposes `enemyDamageTaken`. Existing trajectory fields are preserved.
- Commander-layer stall breaker (all combat arenas with an enabled commander, gated by server config `commander_stall_breaker_enabled`, default `false`; kept OFF for the Transformer v1 measurement): when enabled, each arena tracks its episode start tick and last tick any registered maid dealt positive damage to a registered enemy. If 400 ticks pass with enemies and maids alive and no damage dealt, the arena forces one reposition for every living maid: an `engage-ranged` ATTACK (or `engage` when the maid has no usable ranged weapon) on her nearest live registered enemy, with the firing destination snapped to the nearest reachable walkable non-edge cell that has line of sight to that enemy when one exists, otherwise the normal reachable non-edge snap. Forced orders last 80 ticks and suppress commander decisions during that window. If another 400 ticks pass after the forced reposition without damage, the episode ends with the separate `stalemate` result label (not a win or loss), logs `STALEMATE`, and resets through the normal delayed episode reset. Any damage dealt ends the current stall window and re-arms the breaker for a future stall. `commander_stats.json` counts `stallBreaks` and `episodeStalemates`; episode lines use `"result":"stalemate"` for these endings.
- Per-candidate 逃げ道 (escape-route) features reuse the same cell graph and hidden-path cost. A single multi-source reverse Dijkstra per grid starts from every walkable cell with `rangedExposure == 0` (or, when no walkable cell is fully hidden, every walkable cell with the lowest available `rangedExposure`) and relaxes edges with cost transit ticks * (0.05 + `rangedExposure` of the entered cell), so a candidate cell's route is its minimum-見られ度 path to the nearest hidden/lowest-見られ度 destination. `escapeExists` is true when such a route is reachable; `escapeTime` is the route length in ticks and `escapeExposure` is the ranged 見られ度 integral along the entered cells (each entered cell's `rangedExposure` times transit ticks); both are 0 when no route exists. A candidate already at a zero-exposure source has `escapeExists=true`, `escapeTime=0`, `escapeExposure=0`. `exits` is the number of walkable orthogonal neighbour cells of the candidate (0-4; 0-1 indicates a dead end). No extra tick budget cutoff is applied beyond grid reachability; the minimum hidden-path cost itself keeps routes low-exposure. These fields are observation-only and do not alter commander decisions or rewards.
- Per-candidate 味方への誤射 features assume the maid shoots from the candidate cell at the current target (the active commander order's follow target when still known, otherwise the nearest registered/scanned enemy). `weaponKind` comes from a small ranged-weapon table (`single` default, `spread` for shotgun-like cones, `area` with an approximate blast radius in blocks; bow is `single`). ResurrectTF gun-workbench shotguns (`spas12`, `saiga12`, `m1014`, `vepr12`, `m870`, `aa12`) are `spread`; `baem_shotgun` remains a commented TODO candidate and `beamshotgun` is configured single pending shot-shape confirmation; other workbench guns default to `single`. Launcher/cannon entries (`mgl140`, `rocketlauncher`, `poisonlauncher`, `gravity_cannon`) use approximate area radii. The same table also configures `damageClass` (`normal`/`beam`/`explosive`/`other`: beam weapons are `beam_blaster`, `beam_magnum`, `beam_rifle`, `beamshotgun`, `railgun`, and `particle_cannon`; launcher/cannon area entries are `explosive`; melee special weapons default `normal`), `hasSpecialAction` plus a short note (ResurrectTF `plasmaedge`, `heatedge`, `blacklance`, `shot_lancer`), and `costPerShot` (ammo item id/count where known, `none`, or `unknown`). TF items not individually listed default to single/`normal`/unknown cost with a TODO comment. A maid with no recognized ranged weapon in the main hand is treated as holding a bow (`single`). `allyLineDistance` is the minimum 3D distance from any other registered maid to the finite segment from the candidate cell center to the target position (clamped to the segment, so an ally behind the shooter is safe), or -1 when there is no target or no other maid. `alliesAtRisk` counts other registered maids within the configured blast radius of the target for `area`, or within a `20°` half-angle cone around the candidate-cell-to-target direction for `spread` (angle-only approximation with no range or obstruction model); it is 0 for `single` or when no target exists.
- Client cell overlay mode 1 colors cells by `rangedExposure`.

### NN commander v2 feature vector (schema `commander_nn2_v3`, 85 values; v4 appends 16 history values below)

`CommanderNn2Features` builds the fixed-size, clamped [0,1] observation vector used both by `NeuralCommander2` inference and by new trajectory records (`nn2Features`, written by `RuleCommander` alongside `maxHealth`). New records carry the Java-computed 85-value array directly; `tools/commander/export_dataset.py` uses it when its length matches 85, appends the squad slot block to legacy 82-value v2 rows, and otherwise falls back to a legacy-compatible Python formula (v1 judgment block plus neutral defaults for unavailable v2 status fields). Fixed layout:

| Index | Name | Definition |
|---|---|---|
| 0 | health_ratio | health / maxHealth (legacy rows without maxHealth use 20) |
| 1-5 | mask_melee / mask_ranged / mask_defend / mask_heal / mask_guard | action-mask bits |
| 6 | current_ranged_exposure | `rangedExposure` of the candidate cell nearest the maid |
| 7 | current_melee_threat | `1 - meleeThreat/32` (0 when meleeThreat is -1/none) |
| 8 | best_min_exposure | minimum `rangedExposure` over reachable candidates |
| 9 | best_max_escape | max `1/(1 + escapeTime/40 + escapeExposure/10)` over candidates with `escapeExists` |
| 10 | best_ally_line_distance | max `allyLineDistance/32` over candidates (1.0 when always -1/no allied line) |
| 11 | enemy_count | enemy count / 8 |
| 12 | nearest_enemy_dist | nearest-enemy distance from the current candidate cell / 32 |
| 13 | enemy_ranged_present | any enemy is ranged-capable |
| 14-15 | enemy_weapon_normal / enemy_weapon_beam | target enemy historical `weaponClassDamage` for normal/beam divided by 24 (-1/no data = 0) |
| 16-19 | team_size / team_mean_health / team_melee_fraction / team_ranged_fraction | squad size/8, mean health ratio, mask validity fractions |
| 20-21 | own_rel_x / own_rel_z | own offset from squad centroid mapped from [-32,32] to [0,1] |
| 22 | health_abs | absolute health / 40 |
| 23 | armor_value | `getArmorValue()` / 30 |
| 24 | armor_toughness | armor toughness attribute / 20 |
| 25-30 | weapon_melee / weapon_normal / weapon_beam / weapon_spread / weapon_area / weapon_bow | held main-hand weapon category one-hot (TF firearm profile distinguishes normal/beam/spread/area; bow/crossbow -> bow; sword/axe/trident/TF melee -> melee) |
| 31-34 | damage_class_normal / damage_class_beam / damage_class_explosive / damage_class_other | held weapon damage class one-hot |
| 35 | shield_held | vanilla shield in main or off hand |
| 36-37 | bandage_count / food_count | recognized TF bandage count / 16, edible item count / 16 |
| 38-39 | beam_ammo_count / normal_ammo_count | `resurrecttf:boxenergy` count / 128, other TF box ammo + arrows count / 128 |
| 40-57 | burning/poison/wither/slowness/speed/regen/absorption/weakness/strength _present + _duration | presence bit and remaining duration bucket: burning `remainingFireTicks / 200`, mob effects `min(durationTicks, 600) / 600` |
| 58-62 | on_ground / in_water / falling / sprinting / blocking | movement state (`falling` = fallDistance > 0; `blocking` = shield raised) |
| 63-69 | order_role_engage / _engage_ranged / _retreat / _rally / _defend / _guard / _heal | current active commander order role one-hot |
| 70 | order_remaining_ticks | remaining ticks of current order / 200 |
| 71 | time_since_damage | ticks since last damage (hurtTime or lastHurtByMobTimestamp) / 200; 1 when no recent damage |
| 72-73 | nearest_ally_dist / ally_count_alive | nearest other living squad maid distance / 32 (no ally = 1), other living squad maids / 8 |
| 74 | enemy_count_alive | living enemies / 8 |
| 75-76 | targeted_by_enemy / targeted_by_enemy_count | any living enemy's current attack target is this maid, count of such enemies / 8 |
| 77-78 | nearest_enemy_height_diff / target_height_diff | `0.5 + (enemyY - maidY) / 64` for nearest living enemy and squad target (0.5 when absent) |
| 79-81 | target_rel_x / target_rel_z / target_dist | target relative vector `0.5 + (targetX/Z - maidX/Z) / 64` (destination direction) and target distance / 32 (neutral 0.5/0.5/1.0 when absent) |
| 82-84 | squad_slot / squad_slot_sin / squad_slot_cos | slot index in the UUID-sorted squad / squad size; `0.5 + 0.5*sin(2*pi*slot/squadSize)` and `0.5 + 0.5*cos(2*pi*slot/squadSize)` for the rule teacher ring angle |

- No heal-item cooldown or attack cooldown is included; those remain in the execution layer.
- `tools/commander/export_dataset.py` exports arena trajectory entries carrying mask and candidates (feature vector, role label, destination offset relative to the maid divided by 16; destination regression is disabled for ATTACK labels with no destination, while rally HOLD uses zero offset). The default schema is `commander_nn2_v4` (101 values) written to `run/commander_nn2_v4_dataset.json`; `--schema commander_nn2_v3` still exports the legacy 85-value dataset.
- `tools/commander/train_nn2.py` trains a numpy tanh MLP with one or more hidden layers (`--hidden-layers 512,512`), a role classification head and role-gated 2D destination heads; legacy/single-hidden weights are written to `run/commander_weights2.json` (v3) and new v4 weights to `run/commander_weights2_v4.json` with copies under `tools/commander/`. `--history-dropout 0.3` zeroes the 16-value v4 history block on a random 30% of training samples each epoch while keeping all features; the retrained C2 weights are `commander_weights2_v4_dropout.json`. `--zero-history` permanently zeroes the 16-value history block (indices 85-100) for all training samples and writes `"zero_history_inputs": true` into the weights; `NeuralCommander2` reads that flag and zeroes the same block at inference, so history is dropped at both train and inference while the schema and feature layout stay unchanged. Held-out metrics are reported both with normal history and with the history block zeroed. The five-hidden-layer follow-up uses the same v4 data and dropout: 512x5 collapsed to one role at the standard settings, while 256x5 is `commander_weights2_v4_256x5.json` (100% held-out role accuracy, 3.50/7.37-block destination mean/p95, 6,083,503 bytes).
- `NeuralCommander2` loads the configured weights file (default `commander_weights2.json`; schema `commander_nn2_v3` through `commander_nn2_v6`, one or more hidden layers), builds the matching Java feature vector from live `CommanderFeatures.compute` materials, predicts the highest-scoring mask-valid role (falling back to the next best valid role, then rally), and issues ATTACK (engage/engage-ranged), MOVE (retreat/rally/move), DEFEND, GUARD, or HEAL orders through the existing commander contract. Only roles present in the exported weights are scored.
- `/maidmind commander auto nn2 [decisionTicks] [weightsFile] [explorationEpsilon] [explorationTemperature]` disables rule/legacy-NN commanders and enables the global NN2, or every arena's scoped NN2 when arenas are active. Defaults are 40-tick decisions, `commander_weights2.json`, epsilon 0, and temperature 0 (greedy); for example `auto nn2 10` runs the legacy weights at 10 ticks and `auto nn2 40 commander_weights2_v4.json` runs the v4 history-parameter model. Arena definitions persist `commanderType` (`rule`/`nn2`), `nn2DecisionTicks`, `nn2WeightsFile`, `nn2ExplorationEpsilon`, and `nn2ExplorationTemperature`, and restore the selected commander. Teleport suppression includes the global NN2 flag and existing registered-arena ownership covers scoped NN2.
- At high decision rates an unchanged NN2 order (same command type, role, target, hold-fire state, and destination within 2 blocks) keeps the live order and only extends its expiry through `CommanderController.issueKeepIfSame`, so execution is not reset every decision. A terminal or changed order is issued normally. `NeuralCommander2` logs a disable-time timing summary per arena with decision count, average feature/forward/per-maid/per-decision milliseconds, and kept-order count.

### NN commander history features (schema `commander_nn2_v4`, 101 values)

`commander_nn2_v4` keeps all 85 v3 values and appends the previous-decision parameters computed by `CommanderNn2History` on the server thread and mirrored by `export_dataset.py` in per-maid decision order:

| Index | Name | Definition |
|---|---|---|
| 85-92 | prev_role_engage / _engage_ranged / _retreat / _rally / _defend / _guard / _heal / _move | previous decision's role one-hot; all zero before the maid's first decision |
| 93 | ticks_since_role_change | elapsed ticks since the previous role was adopted, clamped to 200 and divided by 200 (1.0 before the first decision) |
| 94-95 | prev_dest_offset_x / _z | previous issued destination offset from the previous maid position: `0.5 + 0.5 * clamp(dx/16, -1, 1)` (0.5 when no destination) |
| 96 | hp_delta_since_last_decision | `0.5 + 0.5 * clamp((health - prevHealth) / prevMaxHealth, -1, 1)` |
| 97 | damage_dealt_since_last_decision | actual arena damage dealt since the previous decision / 24, clamped to [0,1] |
| 98 | damage_taken_since_last_decision | actual arena damage taken since the previous decision / 24, clamped to [0,1] |
| 99 | enemy_count_delta | `0.5 + 0.5 * clamp((enemies - prevEnemies) / 8, -1, 1)` |
| 100 | previous_target_distance | previous decision's target distance / 32 (1.0 when absent or before the first decision) |

`RuleCommander` trajectory maid entries carry a `history` object with the snapshot raw values and the Java feature block; damage event counters feed `CommanderNn2History` from `LivingHurtEvent`. The exporter reconstructs role, role-change timing, destination offset, HP delta, enemy delta, and previous target distance from consecutive trajectory entries for the same maid, reading only the raw between-decision damage counters from `history` (legacy rows without it contribute zero damage). First decisions use neutral history (zero role one-hot, centered offsets, 0.5 HP/enemy delta, zero damage, target distance 1.0). The legacy v3 85-value weights and schema remain loadable unchanged.

### NN commander enemy-melee / approach-risk features (schema `commander_nn2_v5`, 109 values)

`commander_nn2_v5` keeps all 101 v4 values (base 0-84, history 85-100) and appends eight risk values at 101-108. `NeuralCommander2` accepts schema `commander_nn2_v5` alongside legacy v3/v4, and `RuleCommander` records the same eight-value block as `nn2RiskFeatures` next to `nn2Features` (which remains the 85-value base shared with Transformer maid tokens).

| Index | Name | Definition |
|---|---|---|
| 101 | enemy_melee_damage | target enemy effective `meleeDamage` / 200 |
| 102 | enemy_attack_damage | target enemy positive `ATTACK_DAMAGE` attribute / 200 |
| 103 | enemy_observed_mean_damage | target enemy observed mean damage received per hit / 200 |
| 104 | enemy_observed_max_damage | target enemy observed max damage received per hit / 200 |
| 105 | current_approach_risk | `approachRisk` of the candidate cell nearest the maid / 200 |
| 106 | current_lethal_risk | `lethalRisk` flag of the candidate cell nearest the maid |
| 107 | best_min_approach_risk | minimum `approachRisk` over reachable candidate cells / 200 |
| 108 | any_reachable_safe_cell | 1 when at least one reachable candidate is not lethal, else 0 |

`tools/commander/export_dataset.py --schema commander_nn2_v5` emits the 109-value dataset to `run/commander_nn2_v5_dataset.json`; v4/v3 exports remain available. `tools/commander/train_nn2.py` detects the history block at 85-100 and applies `--history-dropout` there. `CommanderOutcomeStats.enemyDamageStatsFor(enemyType)` aggregates observed arena damage received per hit by attacker entity type (mean/max/hit count, bounded to 256 type keys).

### NN commander per-arena outcome context (schema `commander_nn2_v6`, 113 values)

`commander_nn2_v6` keeps all 109 v5 values and appends four recent outcome-context values at 109-112. `CommanderNn2Outcome` keeps bounded in-memory state on the logical server thread keyed by arena id plus configured enemy entity type, and is cleared with `ArenaController.stop`. Episode end records the result and maid deaths (`CommanderOutcomeStats.recordEpisodeResult`); registered-enemy hit events record single-hit damage taken within the recent 1,200-tick (60 s) window.

| Index | Name | Definition |
|---|---|---|
| 109 | last_episode_result_vs_enemy_type | most recent completed episode result for this arena/enemy type: win 1.0, loss 0.0, stalemate or no prior episode 0.5 |
| 110 | last_episode_maid_deaths | maid deaths in the most recent completed episode / 3, clamped |
| 111 | recent_max_damage_taken_per_hit | largest single-hit damage received from a registered arena enemy in the last 1,200 ticks / 200 |
| 112 | episodes_vs_enemy_type | completed episodes against this enemy type / 32 |

`RuleCommander` and `NeuralCommander2` trajectory rows record the Java-computed four-value block as `nn2OutcomeFeatures` plus a raw `outcomeContext` object.

### NN commander weapon-availability and stagnation features (schema `commander_nn2_v7`, 117 values)

`commander_nn2_v7` keeps all 109 v5 values and appends eight values at 109-116: `avail_melee`, `avail_normal`, `avail_beam`, `avail_spread`, `avail_area`, `avail_bow`, `avail_ranged_any` (OR of the five ranged kinds), and `stagnation_decisions_norm` (min consecutive zero-damage decisions, 10) / 10. Each availability flag is 1 only when a weapon of that kind is equipped in hand, arena arm slot or inventory, has matching usable ammo where applicable, is off its attack/fire cooldown (previous engage order age >= melee 12, bow 25, firearm `TfGunSupport.fireIntervalTicks`), and the nearest living enemy is within its effective range (melee 4.5, normal 24, beam 32, spread 16, area 24, bow 24). The stagnation counter resets on episode change, when no living enemy is present, and whenever damage dealt since the previous decision is positive. Weights may optionally set `"weapon_availability_mask": true` to prohibit `engage-ranged` when `avail_ranged_any == 0` and `engage` when `avail_melee == 0`. Optional `"weapon_availability_mask_mode"` selects the mask semantics (`"legacy"` default, or `"armed_no_retreat"` for Stage 4 Arm A: `engage-ranged` is masked only when no carried ranged weapon has usable ammo ignoring range/cooldown, `engage` keeps the legacy `avail_melee` requirement, and `retreat` is deferred as fallback when that mask blocks the highest-logit attack role while a non-retreat role remains allowed). The optional `stall_break_engage.engage_logit_scale` (default `1.0`, finite non-negative) multiplies the engage logit after the stall-break bonus during an allowed burst (Stage 3 suppression; when absent or `1.0` the original behavior is unchanged). The optional `stall_break_engage.engage_logit_penalty` (default `0.0`, finite non-negative) is subtracted from the engage logit after the bonus and before the optional scale (Stage 4 additive suppression; absent keeps the Stage 3 behavior unchanged). Optional `"policy_data_log": "<path>"` appends one JSONL decision record (features, role, destination offset, applicability) per v7 maid decision for offline BC; it does not alter action selection. Candidate A / v5 weights remain unchanged and loadable. `tools/commander/export_dataset.py --schema commander_nn2_v6` (default) emits the 113-value dataset; rows without the array fall back to `outcomeContext` conversion or neutral defaults. `NeuralCommander2` loads v6 weights alongside legacy v3/v4/v5. `tools/commander/train_nn2.py` accepts repeatable `--extra-dataset path@weight` inputs with `--dataset-weight` for grade-weighted BC; sample weights scale both the role and destination losses. Optional weights flag `"adaptive_cell_refinement": true` subdivides only coarse NN2 observation candidate cells whose 8 neighbours differ in `exposure` or `rangedExposure` by at least 0.01 into 1-block sub-cells (3x3 minus center), capped at 25 total candidates (9 coarse + up to 16 refined); flat/uniform regions keep coarse candidates, the observation vector stays v7 (117 values), and an absent/false flag is byte-equivalent to the legacy candidate list. Candidate counts are summarized in the NN2 disable-time timing log. `tools/commander/split_graded_dataset.py` defaults to exporting v6 grade datasets (`--schema commander_nn2_v5` remains available).

### Transformer commander v1 (entity tokens, no history)

- Token sequence (76 tokens, fixed order): commander token (1), maid slots (3, padded + masked), enemy slots (8, padded + masked), spatial summary tokens (16 = 4x4 regions over the 28x28 arena cell grid), candidate cell tokens (48, padded + masked). Candidate cells are reachable non-edge cells sampled deterministically around the squad target enemy (nearest cell plus 12 directions at radius 12 so the rule teacher firing ring is represented exactly), low-ranged-exposure cover cells, the squad centroid (centre plus 4 cardinal points at radius 2), each maid (current cell plus 8 directions at radius 10 for retreat), other enemies, then remaining lowest-exposure cover cells. The three living/registered maids and up to eight enemies occupy their own token slots; enemy/maid slots are sorted by distance to the squad centroid then UUID where the rule teacher picks a target, so the recorded target, enemy pointer labels, and live inference agree deterministically.
- Each token is embedded as `type_embedding[type] + feature_proj(content) + pos_proj(relative_position)` with type embedding, normalized content features, and a 6-value relative position block (dx/32, dz/32, dy/16, horizontal distance/32, unit dx, unit dz) relative to the squad centroid. There are no history tokens in v1.
- Model: NumPy-trained / Java-inferred Pre-LN Transformer encoder, `d_model=128`, 3 layers, 4 attention heads, FFN width 384, GELU activation, final LayerNorm. Weights are loaded once into float arrays from JSON (`commander_transformer_weights.json`); no Python process is involved in live inference.
- Outputs per maid slot: 8-class role classification (masked/unlabeled labels ignored in BC; inference applies the existing action masks with next-best/rally fallback), enemy pointer over 8 enemy slots plus `none` (masked padded slots), candidate-cell pointer over up to 48 candidate cells (destination = selected candidate cell center; inference falls back to the maid position when no candidate exists). A scalar value head is computed from the commander token; the head is included in the checkpoint but not pretrained in v1 (no derived episode outcome labels), and no gradient update targets it.
- Spatial summary: `CommanderFeatures` exposes 16 region summaries (row-major 4x4) over the cell grid, each with walkable rate, cover rate (walkable cells with `rangedExposure == 0`), mean/max ranged exposure over walkable cells, enemy count / 8, ally count / 3, and max `approachRisk` over walkable cells, plus the region center position. Spatial tokens put the max approach risk / 200 in content column 8. Candidate tokens carry exposure, ranged exposure, melee threat, nearest-enemy distance, escape existence/time/exposure, exits, ally line distance, allies at risk, line of sight to target, reachability, plus `approachRisk / 200` in content column 83 and `lethalRisk` in column 84. Enemy tokens put `meleeDamage / 200`, positive `ATTACK_DAMAGE / 200`, observed mean / 200, and observed max / 200 in content columns 10-13. Earlier content columns are unchanged and the 96-wide projection keeps legacy checkpoints loadable.
- Trajectory recording (`RuleCommander`) appends top-level `spatialRegions` (16 position+feature objects), `transformerCandidates` (up to 48 cell/feature objects), and per-enemy `pos` alongside existing `enemyFeatures`; older trajectory rows lacking these fields are skipped by the exporter.
- `tools/commander/export_transformer_dataset.py` exports one team sample per arena decision to an `.npz` dataset. Teacher destination labels select the nearest candidate cell center; when the teacher destination is absent (except rally HOLD, which uses the maid position) or farther than `--far-distance` blocks (default 6.0) from every candidate, the candidate loss for that maid is masked. Enemy pointer labels come from the recorded squad target UUID (or `none` when no enemy exists). `tools/commander/train_transformer_commander.py` trains with NumPy only (manual backward, Adam) and writes JSON float weights plus offline held-out metrics. `tools/commander/check_transformer_parity.py` runs a fixed-input Python/Java parity test through the Gradle `runTransformerParity` task.
- `/maidmind commander auto tf [decisionTicks] [weightsFile]` disables rule/legacy NN/NN2 commanders and enables the global Transformer commander, or every arena's scoped Transformer commander when arenas are active. Defaults are 40 ticks and `commander_transformer_weights.json`. Arena persistence stores `commanderType` (`rule`/`nn2`/`tf`) plus the matching decision ticks and weights file. The Transformer commander logs a disable-time timing summary with feature/forward/per-maid/per-decision averages.

### Transformer commander Python sidecar

- `tools/commander/tf_sidecar.py` is an optional persistent Python process that loads `commander_transformer_weights.json` once and runs the NumPy `TransformerCommanderModel.forward` pass over localhost TCP. Messages are 4-byte big-endian length-prefixed UTF-8 JSON: a request has an `id` and an `observations` array of token tensors (`content`, `pos`, optional `types`, `mask`), and a response returns `role_logits`, `enemy_logits`, `candidate_logits`, scalar `value`, argmax roles/enemies/candidates, and `prep_ms`/`compute_ms`. One request may batch multiple arena observations and executes them in shared NumPy passes. The sidecar only sees numeric tensors; it never accesses Minecraft world state or chooses commands.
- Server config keys: `commander_sidecar_enabled` (default `false`), `commander_sidecar_host` (`127.0.0.1`), `commander_sidecar_port` (`47113`), `commander_sidecar_auto_start` (`true`), `commander_sidecar_python` (`py`), `commander_sidecar_script` (empty = discover `tools/commander/tf_sidecar.py` from the working directory and its parents), `commander_sidecar_timeout_ms` (`1000`), `commander_sidecar_fallback` (`java` or `skip`), and `commander_sidecar_batch_delay_ms` (`5`).
- `TransformerCommander` submits immutable token tensors asynchronously to `TransformerSidecarClient` and polls the completed ticket on later server ticks. The logical server thread never blocks on the socket. A dedicated I/O thread batches queued observations from multiple arenas, performs JSON framing, parses responses, and owns the auto-started sidecar process (`ProcessBuilder`, log `commander_sidecar.log`, shutdown-hook cleanup). If the sidecar is unavailable, fails, or exceeds the timeout, the commander either falls back to the in-JVM `TransformerCommanderModel` forward pass (`java`) or skips issuing a new order (`skip`) according to config. Action-mask handling, candidate destinations, and order issuance remain on the server thread.
- The disable-time timing summary adds `sidecarRequests`, `sidecarCompleted`, `sidecarFallbackJava`, `sidecarSkipped`, `sidecarTimeouts`, `sidecarFailures`, and per-completed-request `avgSidecarComputeMs` (NumPy forward reported by the sidecar) and `avgSidecarRoundtripMs` (submit-to-observed wall time including queueing, JSON framing, compute, and parsing). Manual start: `py tools/commander/tf_sidecar.py --weights run/commander_transformer_weights.json --port 47113`. Fixed-fixture parity across Python reference, sidecar, and Java is checked by `tools/commander/check_sidecar_parity.py`.

## Commander outcome statistics (aggregated, bounded)

- `CommanderOutcomeStats` records action outcomes statistically instead of appending per-decision breakdowns to the trajectory JSONL. The aggregation key is order role (`engage_melee`, `engage_ranged`, `defend`, `heal`, `move`, `guard`, `retreat`, `rally_hold`) x kind of 敵 present at decision time (`melee`, `ranged`, `none`) x 見られ度 bucket of the maid's position (`hidden`: no ranged 敵 has 見通し, equivalently `rangedExposure == 0`; `seen`: at least one does). That is at most 8 x 3 x 2 = 48 keys.
- Observations are attributed only to maids registered to a running arena and only for events against registered arena combatants. Between commander decisions (40 ticks) each maid's current order role is remembered; `CommanderController.issue` callers (`RuleCommander`, `NeuralCommander`) report the issued order to the stats table. Global (non-arena) play is never mixed into arena aggregates.
- Per key the table keeps online sum/sum-of-squares aggregates (count, sum, mean, sample standard deviation, min, max) for damage dealt, damage taken, and shield-blocked damage, plus counters for intervals, ticks (maid-ticks with a live order), kills, maid deaths, shots fired, shots hit, and food eaten.
- A separate bounded weapon effectiveness table (weapon item id x enemy entity type id, capped at 256 entries including an overflow bucket) records landed attacks, sum of observed post-reduction `LivingHurtEvent` actual damage, kills, and derived mean actual damage per hit, attributed to the attacker's main-hand item and target entity type for registered arena combatants only. `weaponSwitchesByMaid` records observed main-hand holding changes per maid as a switching-cost signal.
- `run/commander_episodes.jsonl` receives one summary line per arena episode end (arena id, episode, enemy type/count, result `win`/`loss`/`stalemate`, durationTicks, maidsAlive, totalMaidHealth, damageDealt, damageTaken, kills, maidDeaths). `run/commander_stats.json` is overwritten (never appended) at every episode end, on arena stop, and on server stop with the full 48-key table and means, the weapon effectiveness table, weapon table cap/cost note, per-maid weapon switch counts, cumulative per-role horizontal destination-offset spread (`roleDestinationSpread`: sample count, mean/std offset from the maid at order issue, RMS offset) for measuring movement variety diagnostically, `stallBreaks`, and `episodeStalemates` (stalemates are counted separately from wins/losses). `run/commander_samples.jsonl` keeps 1 in every 50 decision intervals' raw per-maid key assignment with the bucket totals at that moment for spot-checking the aggregates.
- Outcome statistics are observation-only: they never change commander decisions, orders, or rewards. See `docs/commander_outcome_stats.md` for attribution and for metrics that are not reliably observable.

## Arena weapon arms and ResurrectTF gun execution

- Arenas are 81x81 blocks (half-size 40) with a 60-block-high glass wall enclosure and glass ceiling, scaled symmetric stone-brick cover/pillars, and spawn offsets/spacing scaled with the arena size. Construction is a bounded direct block-set loop using flags that suppress neighbor and shape updates; the elapsed build time is logged and included in command feedback. The glass ceiling keeps the world day/night setting visible.
- `/maidmind commander arena row [weaponItemId]` builds arenas side by side along +X (stride 90 blocks: 81-block arena plus 9-block gap), one for each non-boss ResurrectTF hostile mob entity type registered in the jar: `tm04`, `tm05`, `tm07`, `tm11`, `tm18`, `tm26a`, `tm26b`, `tm26c`, `tm45a`, `assalt_wolf`, `cheingirl`, `heli`, `heli2`, `launcher_spider`, `meca_cannon`, `meca_fencer`, `meca_sword`, `roflauncher`, `t_s_f1`, `t_s_f2`, `t_s_f3`, `t_s_f_sky1`, `t_s_f_sky2`, `t_s_f_sky3`, `t_s_ffloat`, `t_s_fkinzhal`, `t_s_ftake2`, `t_s_ftake3`, `t_s_ftank`, `t_s_fwada`, `takao`, `tank1`, `tank2` (33 arenas). The seven boss-bar types (`savinya1`, `t_s_ftaihun`, `t_s_ftake1`, `t_s_fwada2`, `t_s_fzui`, `t_s_ftyrannus`, `t_s_ftyrannus_end`), projectiles, placed bomb/shield entities, swordbit parts, vehicles, and allied/tameable/merchant creatures are excluded. `/maidmind commander arena row5 [weaponItemId]` keeps the original five-arena row (`tm11`, `tm18`, `tm26a`, `tm26b`, `tm26c`). Each row arena has 3 maids and 2 enemies sharing the optional arm weapon, owns its own scoped commander and episode loop, is persisted/restored like any other arena, is enabled by `auto on`, and is stopped by `arena stop`; forced chunks use shared reference counts across the full row. Command feedback reports the row name, arena count, per-arena centers, build time, and any spawn failures.
- `/maidmind commander arena move [terrain]` and `/maidmind commander arena move row` build movement-only 81x81x60 arenas (terrains: flat, cover, steps, natural, nether, end; row stride 90 blocks along +X). They spawn 3 registered maids and no enemies; each episode issues sequential random-destination MOVE orders (role `move`, 3 legs per maid, 500-tick leg timeout; random destinations exclude arena edge-ring cells), samples horizontal progress once per second to count stuck events (below 0.25 blocks; four consecutive low-progress samples skip the leg), records arrivals, falls and damage, and resets maids per episode. Movement arenas force-load chunks, persist `mode`/`terrain` in `commander_arenas.json`, are stopped by `arena stop`, and ignore scoped combat commanders. Every issued leg appends a trajectory record (`mode: movement`, `terrain`, `nn2Features` + destination); path exposure stays 0 because no ranged dummy is present. `run/commander_move_stats.json` is overwritten on episode end/stop with per-terrain arrival rate, mean arrival time, stuck/fall/damage counts and exposure.
- Active arenas force-load every chunk overlapping their arena footprint via `ServerLevel.setChunkForced` (reference-counted across row arenas that share a boundary chunk) so combatants stay loaded and entity-ticking even when no player is near; the reference is released on `arena stop` and when an arena at the same center is replaced. Force-loading is bounded to at most 6x6 chunks per 81x81 arena.
- `/maidmind commander arena <enemy> <count> [weaponItemId]` accepts an optional ranged arm weapon item id or loadout token (`tier1` / `default`). The selected primary item id, resolved secondary id, and loadout name are stored as `weapon`, `secondary`, and `loadout` in `commander_arenas.json`, restored with the arena definition, and used by the arena `RuleCommander`/`CommanderController` for every episode maid. Server config `commander_arena_loadout` (`world/serverconfig/maidmind-server.toml`) defaults to `tier1` and selects the loadout when no explicit weapon/token is supplied; invalid config values fall back to `tier1`. An explicit weapon item id overrides the primary under the configured loadout, so `arena row default` restores the legacy beam rifle behavior while `arena row tier1` selects the tier-1 preset. The same loadout applies to `arena row`, `arena row5`, single arenas, and `commander spawn` debug maids.
- Arena and debug-spawn maids use the TF loadout: main-hand `resurrecttf:tempered_sword` (a standard `SwordItem(TFTiers.TEMPERED, ...)` with no special action requirement, with iron-sword fallback), vanilla shield offhand (the ResurrectTF jar has no shield item id), full army armor (`resurrecttf:army_helmet`, `army_chestplate`, `army_leggings`, `army_boots`), primary and secondary ranged weapons with ammo for both, 8 bandages (`resurrecttf:vantage`), and 4 golden apples. The default `tier1` loadout gives the lowest gun-workbench tier (iron ingot/flint/crafting-table recipe tier) primary `resurrecttf:m16a1` (tier-1 rifle) and secondary `resurrecttf:m1911` (tier-1 pistol); both use normal-bullet `resurrecttf:boxrifle` ammo and no beam weapons are carried. The legacy `default` loadout uses primary `resurrecttf:beam_rifle` with secondary `resurrecttf:ak47`; an explicit arena weapon remains primary and receives `resurrecttf:ak47` as secondary when it is a beam-class weapon or `resurrecttf:beam_rifle` when it is not. Multi-item ammo such as `resurrecttf:boxrifle` is stocked as 16 full-stack placements (16 individual items for singleton ammo), while single-item ammo `resurrecttf:boxenergy` is stocked as 32 total individual copies packed across its bounded slot budget so the dual-weapon loadout still fits the 36-slot maid inventory. The spawn log records loadout, both chosen weapon ids, and every ammo stack count. The arena commander treats the primary arm weapon as preferred ranged from the start so measurement actually fires, without the usual low-health/dangerous-target ranged precondition; non-arena maids keep the original rule and retreat logic unchanged. Automatic secondary switching uses the arena's stored secondary id for the active loadout (so a tier-1 arena never falls back to a beam weapon).
- Commander `HEAL` uses a TF bandage first and falls back to edible food (golden apple) when no bandage remains. Recognized bandages are `resurrecttf:vantage` (jar `VantageItem(4.0)`, 14-tick use), `resurrecttf:vantage_aid` (`VantageItem(6.0)`, 14-tick use), and `resurrecttf:aidvantage` (`MedicalItem.vantage(6.0)`, 14-tick use). Because the jar's `finishUsingItem` heals only `Player` entities, the commander applies the heal amount server-side, consumes one bandage, and spaces applications by the 14-tick use duration; each use is logged and counted in the stats `bandageUsed` field while food uses remain in `foodUsed`.
- Ranged commander execution equips the configured primary arm item and otherwise keeps the existing 20-block distance, line-of-sight, stationary firing-position and hold-fire checks. When the primary's embedded magazine is 0 and no matching ammo items remain in the maid inventory, execution automatically switches the main hand to the carried secondary weapon; the change is recorded by the existing `weaponSwitchesByMaid` main-hand holding trace. Candidate `weaponKind` and ally-risk features stay based on the configured primary arm weapon even after the main hand switches to the secondary. Bow/crossbow firing keeps the original 25-tick arrow path unchanged. ResurrectTF firearm items (`GunItem`, `RailgunItem`, `CannonItem` detected through the optional runtime jar with reflection) are fired server-side from the execution layer: the maid's inventory supplies the same ammo ids (`boxrifle`, `boxshot`, `boxsniper`, `boxenergy`, `boxgrenade`, etc.) and the embedded magazine is decremented; the same projectile entity type the item creates (`bullet`, `beam`, `beam2`, `beam3`, `laser`, `grenade`, `mechanic_arrow`, `pa_bullet`, `railgun`, or the cannon's entity type) is spawned at the maid's eye with the item's damage/speed/inaccuracy and aimed at the target. Projectile entity identity selects the ResurrectTF damage source kind (`beam`/`laser` = `PENETRATE`, `bullet` = `BULLET`, `pa_bullet` = `PA_BULLET`). Fire interval is item-derived when discoverable (full-auto `cycleCount + 1`, semi-auto charge-rate threshold ticks, railgun 780-tick recast) and otherwise 25 ticks.
- Approximation: the jar's own `use`/`releaseUsing` methods require a `Player` (look vector, player inventory, cooldowns, recoil packets), so they are not invoked directly. The emulation omits player recoil, item-use animations/durability/cooldowns and enchantment damage bonuses, aims at the target center rather than the player look vector, loads gun magazines immediately from maid inventory when empty, and consumes cannon ammo on fire. Any reflection/registry failure logs a bounded warning and skips the shot instead of throwing into gameplay.

### BC lethal-melee exclusion and RL reward v0 data collection

- `tools/commander/export_dataset.py` and `export_transformer_dataset.py` accept `--exclude-min-melee-damage <value>` (default `0` = disabled). When enabled, a trajectory decision is skipped when any recorded enemy is `resurrecttf:t_s_ftank`, `resurrecttf:t_s_fkinzhal`, `resurrecttf:tank1`, or `resurrecttf:tank2`, or has effective `meleeDamage`/`attackDamage` at or above the threshold. Skipped rows are counted in dataset metadata as `excluded_lethal_rows` and do not update per-maid history state.
- Reward v0 (`CommanderRewardV0`): win `+10`, loss `-10`, damage dealt `+5 * clamp01(damageDealt / sumEnemyMaxHealth)`, damage taken `-5 * clamp01(damageTaken / sumMaidMaxHealth)`, maid death `-3` each, time `-0.005` per tick, bandage `-0.15` each, apple `-0.5` each; role reward is always `0`. Episode records (`commander_episodes.jsonl`) now include `grade` (`S` win with no maid deaths, `A` win with deaths, `B` loss with kills, `C` other loss/stalemate), `startTick`, health-pool totals, bandage/apple counts, `rewardComponents`, and `reward`. Trajectory decision rows include `rewardComponents` for the elapsed decision interval; the terminal win/loss and final partial interval are included on the episode record.
- `NeuralCommander2` and `TransformerCommander` accept an optional `explorationEpsilon` after the weights file in `/maidmind commander auto nn2|tf <decisionTicks> <weightsFile> [explorationEpsilon]`; NN2 additionally accepts an optional `explorationTemperature` after epsilon (`auto nn2 <decisionTicks> <weightsFile> <explorationEpsilon> <explorationTemperature>`). With a positive epsilon, role selection picks uniformly among the mask-valid roles with probability epsilon (otherwise greedy or temperature-sampled) and both commanders append RL trajectory rows (`episode`, per-maid `explored`, features, history, reward components, masks, candidates, and arena observation materials) to `commander_trajectory.jsonl`. With a positive temperature, NN2 samples mask-valid roles from the temperature-scaled softmax and logs the behavior-policy mixture `roleLogprob`, allowed role names, destination mean/sampled offset and Gaussian `destLogprob` alongside reward components so `tools/commander/train_ppo_nn2.py` can compute PPO ratios exactly. NN2 stochastic rollout destination offsets add a fixed 0.15-normalized-block Gaussian exploration term; greedy inference is unchanged. Arena persistence includes the configured epsilon and temperature values. `tools/commander/split_graded_dataset.py` joins those trajectory rows with episode grades and writes per-grade trajectory, NN2, and Transformer dataset files plus `graded_summary.json`.
- `tools/commander/train_ppo_nn2.py` fine-tunes an NN2 checkpoint with PPO: mask-respecting categorical role policy plus Gaussian destination regression head, a separate scalar value MLP, reward v0 decision-interval rewards from trajectory rows and the episode reward remainder as terminal reward, GAE (gamma 0.99, lambda 0.95) and clipped surrogate (clip 0.2). The trainer reads bounded trajectory/episode line ranges, saves the actor in the existing NN2 weights schema (plus value head and PPO summary fields ignored by Java), and supports rollback to the best evaluated checkpoint. Multi-layer NN2 architectures use the existing `--hidden-layers` trainer option (`128,128,128` or `256,256,256`).

### Arena reward v1 and 9-arena enemy-tier curriculum

- Reward v1 (`CommanderRewardV1`) is emitted alongside reward v0 on every new episode and decision-interval record: episode records include `rewardV1`/`rewardV1Components` and trajectory rows include `rewardV1Components` (`reward`/`rewardComponents` v0 fields remain for backward compatibility). Components: win `+15`, loss `-8`, timeout/stalemate `-5`; damage dealt `+8 * clamp01(damageDealt / enemyMaxHealthTotal)`; kill bonus `+2` per enemy defeated; damage taken `-3 * clamp01(damageTaken / maidMaxHealthTotal)`; maid death `-3` each; time `-0.002` per tick with ticks where enemy HP decreased waived; stagnation `-0.1` per completed 100-tick window with living enemies and no damage dealt; bandage and golden apple `-0.02` each; role `0`.
- `tools/commander/train_ppo_nn2.py` prefers `rewardV1Components`/`rewardV1` when present (falling back to v0 for legacy logs), defaults PPO clip to `0.15`, and supports a fixed BC/reference policy with `--bc-checkpoint`, `--kl-coef`, and `--kl-dest-weight`. The KL term penalizes drift of the masked role distribution and destination Gaussian mean from the reference BC checkpoint and can be decayed between rounds by the caller. The role log-probability gradient uses the corrected sign `(onehot(a) - p) / T`; `--entropy-coef` (default 0; experiment values 0.05 / 0.10) adds the SAC-style mask-valid role entropy bonus. The trainer zeroes the v4 history block for `zero_history_inputs` checkpoints, applies the checkpoint's stall-engage logit bonus on stall-burst rows, and copies inference flags (`weapon_availability_mask`, `weapon_availability_mask_mode`, `adaptive_cell_refinement`, `stall_break_engage`, etc.) into the output weights.
- OG-PPO (`tools/commander/ogppo.py`, `tools/commander/train_ogppo_nn2.py`, `NeuralCommander2`): an
  optional `"ogppo"` weights object adds a K-option stance head (`Wo`, `bo`, default K=4) and a
  zero-initialized scalar `gate` scaling an option-specific low-rank correction (`E` Kxrank, `U`
  rank x (3 * roleCount), default rank=2) added to the existing role logits and destination offsets.
  With `gate=0` the corrected outputs are numerically identical to the legacy checkpoint. During
  stochastic collection the option is sampled from the epsilon-uniform mixture
  `(1 - option_epsilon) * softmax(option_logits) + option_epsilon / K` and the complete behavior
  probability is logged (`ogppoOption`, `ogppoOptionLogprob`, plus existing `roleLogprob` and
  `destLogprob`); greedy inference uses the argmax option with `option_epsilon=0`. The PPO trainer
  uses the complete logged behavior probability, situation-cluster stratified minibatches built
  only from existing observation features (health ratio, nearest-enemy distance, enemy count,
  current ranged exposure, movement availability, recent damage; no face ID), a KL anchor to the
  initial checkpoint, option load-balancing, and an entropy bonus defaulting to beta=0.05. Role
  gradients keep the corrected sign `(onehot - p) / T`. `policy_data_log` rows also include the
  selected `option` and `option_probs` for coverage monitoring.
- `tools/commander/curriculum.py` groups the 33 non-boss ResurrectTF arena enemy kinds into four strength tiers (`STRENGTH_TIERS`) from live max health and observed damage. Each collection round composes nine parallel arenas: 6 from the current main tier, 2 from the challenge tier (`main+1`), and 1 from the refresh tier (`main-1`), rotating through each tier's kinds deterministically. Rolling evaluation over the last three greedy evaluations promotes the main tier after three consecutive evaluations with rolling win rate `>= 85%` and minimum per-enemy arena win rate `>= 75%`; a rolling win rate below `55%` demotes it. Promotion triggers a two-evaluation cooldown and demotion a one-evaluation cooldown; tier changes reset the rolling window.
