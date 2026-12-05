# MaidMind Design

## Runtime architecture
- Minecraft 1.20.1 / Forge / Java 17.
- The unified combat policy is a single neural policy that observes the maid and environment and generates short movement-and-attack action sequences of at most two actions plus an END_SEQUENCE token. A fresh observation is requested after each completed short sequence.
- In every learning mode, NN movement destinations are projected onto a horizontal owner-centered radius based on the smaller of server view distance and simulation distance, minus the configurable `unified_policy_owner_range_safety_chunks` margin (default 3 chunks). The guard covers waypoint movement and attack pursuit; normal TLM tasks retain their existing movement behavior.
- A MOVE_TO_CELL waypoint samples horizontal distance progress once per second. When progress is insufficient, the executor tries up to three safe adjacent standable detours from the captured terrain grid, excluding cells already attempted in that action. Reaching a detour grants a small configurable reward and the original waypoint is retried. If all recovery attempts fail, the waypoint is skipped so the sequence can continue; no teleport or external pathfinder is used.
- The next inference captures the maid's updated position and terrain. The existing thirty-sequence working memory also carries the completed action summary and bounded sequence reward, including no-progress penalties and successful-recovery bonuses, so the policy receives the outcome without changing the numeric feature schema.
- Minecraft entity and world access stays on the logical server thread.
- Combat-event and survival rewards are accumulated only inside an active sequence reward window. Policy sequences and bootstrap demonstrations use generation-tagged windows so a demonstration cannot drain or consume a newer policy sequence's rewards. Demonstrations open a reward window only when no policy sequence is active; optional demonstrations overlapping policy execution retain their action labels with zero demonstration reward.
- Python inference, dataset conversion, and training run outside the server thread.
- Training conversion and replay buffers stay in resident RAM. Do not use temporary memmaps or copy append-only experience logs to snapshot files; capture a synchronized byte boundary and read only that immutable prefix.
- Training telemetry records stage wall time, periodic Python child-process CPU time and host CPU/memory pressure, plus CUDA utilization and current/peak allocator memory when training on CUDA.
- Server tick telemetry separately records wall-clock tick intervals and time spent inside the mod's server-tick handler. Long interval/work warnings are correlated against training-run start/end timestamps to test whether background training overlaps server stalls.
- Inference profiling measures each boundary independently: observation capture, feature encoding, request serialization, worker queue wait, process I/O, worker request parsing, input/tensor preparation, episodic-memory retrieval, policy generation, response parsing, server-thread dispatch, and action-sequence activation. Worker compute and Minecraft server scheduling delay remain separate metrics so optimization targets are evidence-based.
- Training consumes immutable snapshots of world-scoped sequence experience data.
- Every training run writes to a uniquely named candidate checkpoint. A candidate checkpoint is validated by a candidate worker and activated only at a safe synchronization point. The training lock remains held until activation succeeds or fails, preventing a later run from deleting or competing for a pending candidate.

## Persistent data
- Experience and generated training artifacts are scoped to the Minecraft world under `<world-save>/maidmind/`.
- The sequence experience JSONL and feature schema are the source data for conversion and training.
- The active policy checkpoint is configured separately and must remain compatible with the current schema. The automatic checkpoint filename includes the numeric feature-schema version, preserving older incompatible checkpoints.
- Feature sidecars, sequence JSONL files, converted NPZ datasets, and online episodic-memory artifacts use the same schema-version suffix. The generic `combat_feature_schema.json` remains a compatibility alias; before updating it, startup preserves an existing older sidecar as `combat_feature_schema_vN.json`.
- Schema v1-v6 checkpoints remain readable through their existing top-level schema fields. Starting with schema v7, checkpoints must include explicit metadata (`metadata_version`, `model_format_version`, model architecture, feature-schema version, categorical-schema version, and schema fingerprint); conflicting duplicated fields or unknown format versions are rejected.
- Existing experience, schema, and checkpoint files must be preserved during configuration/path fixes.

## Python tool layout
- Inference worker: `tools/training/inference_worker.py`.
- Policy trainers and episodic-memory scripts: sibling files under `tools/training/`.
- Sequence dataset converter: `tools/dataset/prepare_sequence_dataset.py`.
- The worker script path is the anchor used to resolve these companion paths.

## Required server configuration
- `unified_policy_worker_script`: absolute path to an existing `inference_worker.py`. A blank value is auto-discovered by searching upward from the process working directory for `tools/training/inference_worker.py`; the generated Forge config also receives this path when the repository is found.
- `unified_policy_checkpoint`: absolute file path for the active checkpoint. A blank value resolves to the current world's `maidmind/unified_combat_policy.pt`, keeping models isolated per world. The learning manager creates its parent directory and verifies that it is writable.
- Explicit relative paths and directory paths are invalid. Blank values use the automatic resolution rules above.
- Episodic query checkpoint and memory bank are optional, but must be configured together and must both exist.
- Missing required paths or scripts prevent policy training/inference startup and must produce explicit diagnostics.

## Initial and continued learning
- A newly created world defaults to continuous learning. Existing worlds retain their saved learning mode.
- While the world has no deployable checkpoint, TLM melee path/attack demonstrations are recorded automatically even when the optional demonstration toggle is off. This bootstrap collection stops once the first checkpoint exists; the explicit toggle can continue demonstration collection afterward.
- If the active policy checkpoint is absent, the first deployable policy is initialized with supervised behavior cloning from collected action-sequence demonstrations. The default is 10 epochs to keep first-run bootstrap bounded; `learning_initialization_epochs` remains configurable for longer training. Training also stops early after five consecutive epochs without validation-loss improvement, while retaining the best-validation checkpoint.
- Behavior-cloning action-type loss uses bounded inverse-frequency weighting. Training logs the action histogram and class weights so rare attack/wait labels remain visible.
- Initial unified-policy training emits flushed batch progress at roughly five points per epoch, followed by a flushed epoch summary with elapsed time and an estimated remaining duration. The Minecraft background-training log can therefore show live progress instead of waiting for Python's buffered stdout.
- Validation samples are split by combat episodes inferred from world game-time gaps, keeping records from the same timestamp together. A single continuous episode falls back to a chronological timestamp holdout; a single-timestamp dataset cannot provide validation.
- Once a policy checkpoint exists, later policy updates use the configured reinforcement trainer. If all sampled sequence rewards are identical (standard deviation below `1e-6`), REINFORCE has no action-ranking signal: emit a successful no-op candidate that preserves the existing checkpoint and skip gradient updates. Never replace this case with entropy-only updates, which would change the policy without reward evidence.
- Episodic-memory training is a separate optional background stage. Its failure must not discard or block the policy-training candidate.
- Candidate activation must preserve the currently running policy until the candidate worker passes startup and schema validation. Failed or abandoned candidates are cleaned up, and completion callbacks release the training lock on both success and failure.
- The first successful inference response in each server session is announced once in the in-game chat. The announcement is emitted only after a response is received and at least one player is online; if no player is connected, later successful responses retry the announcement. This also covers a worker activated after initial checkpoint training.
- Every background policy-training run announces its start and completion/failure in the in-game chat. Notifications are dispatched on the logical server thread; detailed diagnostics remain in the server log.

## Noisy reinforcement-combat task
- noisy_reinforcement_combat is a separate Touhou Little Maid attack task that uses the same unified checkpoint, observation schema, sequence executor, reward tracking, and world-scoped experience store as reinforcement_combat.
- The noisy task perturbs each valid action-head logit with independent Gaussian noise before selecting the highest-scoring action. This affects action type, movement cell, target slot, and WAIT duration, allowing deliberate policy mutations even when the unperturbed argmax has become stable.
- Invalid choices remain masked before noise is applied, and the existing Java sequence validator rechecks targets and movement cells against the live world before execution. Noise cannot bypass those safety checks.
- noisy_combat_logit_noise_scale controls the Gaussian standard deviation (default 1.0, range 0.0-10.0); zero disables perturbation. The normal task retains deterministic inference except for the existing continuous-learning categorical sampling behavior.
- No separate policy or dataset is created: noisy-task episodes feed the same reward-driven reinforcement updates so the policy can learn from the consequences of mutated behavior.

## Randomized reinforcement-combat task

- randomized_reinforcement_combat is an initial-exploration task that shares the unified checkpoint, observation schema, action sequence executor, reward tracking, and world-scoped sequence experience store with the standard and noisy combat tasks.
- It samples each autoregressive action and its arguments from the unified policy's categorical distributions, while the world is in continuous or batch learning mode. This explores the policy's current distribution while keeping the collected actions on-policy for REINFORCE.
- Existing model-derived validity masks are applied before sampling, and the live Java sequence executor validates every target and waypoint again. Unavailable or unsafe actions cannot be selected or executed. When a valid hostile target is present, the first generated token also masks both `WAIT` and `END_SEQUENCE`, so the sequence must begin with an available attack, movement, or valid shield action. REINFORCE applies the same first-token mask to its policy distribution and entropy, and excludes legacy hostile-context samples beginning with either no-op token.
- Every completed randomized sequence is scored by the same sequence-scoped combat rewards and can be used by the existing REINFORCE trainer. The task does not create a separate model or dataset.
- Randomization is probabilistic: it increases coverage over repeated sequences but does not guarantee that every action appears in every individual sequence. Shield actions require a held shield, and attacks require a valid observed target.

## Combat policy evaluation
- Offline checkpoint evaluation uses a separate held-out sequence dataset and teacher-forced decoder inputs.
- Reports include action-token accuracy, full sequence exact match including arguments, per-action argument accuracy, confusion matrix, sequence loss, and recorded reward distribution.
- These metrics measure recorded-action prediction quality, not closed-loop gameplay success.
- Actual combat effectiveness requires a controlled Minecraft arena benchmark with repeated fixed-condition trials and outcome metrics such as win/loss, death, elapsed ticks, damage dealt, and damage received.


## Persistent command settings

- Learning mode and maid respawn mode are independent world-level settings.
- `MaidMindWorldData` stores both mode IDs in Minecraft overworld SavedData, persisted as `data/maidmind_settings.dat` inside the world save.
- The server loads the saved values during `ServerStartedEvent`, before player login. A missing learning-mode value defaults to `continuous` for first-run bootstrap; an invalid saved value falls back to `inference_only`. Respawn defaults to `disabled`.
- Command changes update the controller and mark SavedData dirty for normal world autosave/save.
- The settings are shared across players in the world, consistent with the operator-only commands. They survive player logout, server restart, and world reload.



## Shield defense actions

The unified sequence policy exposes RAISE_SHIELD and LOWER_SHIELD tokens. Raising starts vanilla LivingEntity item use with the held shield; Minecraft retains its native raise delay, facing check, projectile/melee block rules, knockback, and durability handling. The shield may remain raised across WAIT and movement tokens. ATTACK_TARGET lowers it before attacking; LOWER_SHIELD releases it explicitly. Cancellation releases active item use, while a normally completed sequence may leave the shield raised for the next policy decision.

Feature schema version 6 adds holding_shield, shield_raised, shield_blocking, and shield_durability_ratio. Successful blocks are rewarded through Forge ShieldBlockEvent with configurable per-block and blocked-damage rewards. Holding or raising a shield alone earns no block reward. The sequence action vocabulary and model output head also changed; v5 datasets and checkpoints remain preserved and are not reused for v6 training.

## Ranged combat and finite ammunition
- The unified policy observation represents ranged equipment generically: whether any supported ranged weapon is held, its effective range, remaining firing cooldown, and aggregate ranged ammunition count. Arrow and firework counts remain separately available for ammunition accounting.
- `ATTACK_TARGET` uses a generic ranged-weapon descriptor (range, cooldown, projectile velocity, and Infinity eligibility) to fire when ammunition exists, the target is visible, and it is in range. Bow and crossbow differences are confined to descriptor creation; adding another ranged weapon does not require another policy feature.
- If ranged firing is unavailable, the executor retains its existing melee fallback and approach behavior.
- Arrow and firework consumption costs are configurable and measured from net inventory-count changes between sequence observations. Positive count changes are not penalized.
- The ranged-weapon consolidation introduced numeric feature schema v5. Shield support advances the current schema to v6; v6 datasets and checkpoints are versioned separately, and v5 artifacts remain preserved and excluded from v6 training.
- Crossbow firework rockets, multishot, and the native loading animation are not yet implemented.

## Unified combat movement speed
- The unified policy emits movement destinations, not an unrestricted velocity or speed value.
- `UnifiedCombatSequenceExecutor` caps the TLM `MoveControl` speed modifier at `1.0`, using the maid's normal `Attributes.MOVEMENT_SPEED` as the base.
- Swimming follows Touhou Little Maid's native `MaidMoveControl` behavior, including its 3x swimming speed. The policy does not replace that controller or remove the swimming multiplier.
- This cap applies only to NN-controlled combat movement; normal TLM tasks retain their own movement behavior.

## Movement efficiency reward
- Completed unified-policy sequences receive a configurable small cost for each explicit `MOVE_TO_CELL` token (`reward_move_action_penalty`, default `-0.005`).
- When a valid non-allied living target is present, the first generated action token cannot be `END_SEQUENCE`; the policy must produce a real action before ending the sequence.
- A completed sequence that observed a hostile but selected no `ATTACK_TARGET` receives `reward_no_attack_with_hostile_penalty` (default `-0.25`). Legacy immediate-END replay samples from hostile contexts are filtered before REINFORCE so they cannot train the policy to prefer empty sequences.
- The cost is applied at sequence completion alongside event and formation rewards. It encourages the policy to avoid unnecessary waypoint actions while keeping the penalty small relative to combat outcomes.
- Movement performed internally by `ATTACK_TARGET` to approach a valid enemy is excluded. Necessary pursuit must remain possible even when the explicit waypoint cost is negative.
- This changes reward values for newly recorded experiences only. Existing JSONL experience and checkpoints are preserved; the observation/action schema does not change.

- While a `MOVE_TO_CELL` action is active, the executor samples horizontal distance to its waypoint once per second. If that distance decreases by less than `reward_move_min_progress_per_second` (default `0.25` blocks), it adds `reward_move_no_progress_penalty_per_second` (default `-0.05`).
- Measuring reduction in distance to the requested waypoint avoids treating vertical jumping or sideways sliding against a wall as successful movement. The penalty is limited to active waypoint commands; waiting and normal attack pursuit are not penalized by this check.
- A waypoint that exceeds the existing movement timeout is skipped and the sequence continues, preserving the failed movement attempt and its accumulated penalty in the completed training experience.
- Both progress parameters are server-configurable. This changes rewards for newly recorded experiences only; the observation/action schema and existing checkpoints remain compatible.


## Owner-follow distance reward and teleport policy

- During an active unified NN action sequence, the executor retains its owner-follow restriction handling and cancels movement timeouts without teleporting the maid to its owner.
- Touhou Little Maid's owner-follow brain task and chunk-unload safety Mixin both call `EntityMaid.teleportToOwner(LivingEntity)`. A restriction-radius change cannot prevent these direct calls.
- MaidMind's `EntityMaidTeleportMixin` intercepts the shared method at its head. While the maid UUID exists in `UnifiedCombatSequenceExecutor`'s active execution map, the injection cancels the call and returns false. This suppresses both TLM teleport paths for the full NN sequence.
- The Mixin is loaded from the MaidMind jar manifest. MixinGradle generates the refmap for production method remapping. Touhou Little Maid's source and jar remain unmodified.
- When no NN sequence is active, the original TLM teleport implementation runs unchanged.
- The owner-distance penalty is sampled once per second during an active sequence. It starts beyond `reward_owner_distance_start`, grows exponentially, and is capped by `reward_owner_distance_max_per_second`.
- The penalty pauses while hostiles are nearby and ignores absent, dead, unloaded, or cross-dimension owners. Idle time is excluded from the sequence reward.

## Maid-to-maid combat coordination

- Each observed entity slot includes four coordination values: exponential ally proximity (sum of `exp(-distance / 16)` over other loaded maids), count of maids within 16 blocks of that entity, mean distance to other loaded maids, and count of other active unified-policy sequences committed to that entity.
- Allied-maid proximity is measured from each ally to the observed entity, not from the observing maid to its allies. Values are normalized and clamped in the numeric schema; no absolute maid coordinates are exposed.
- A sequence's selected hostile target is tracked from its first planned `ATTACK_TARGET` token until sequence completion/cancellation. This includes the interval after a ranged projectile is launched, so other maids can observe and receive credit for coordinated attacks.
- When at least two active sequences select the same hostile target, damage grants configurable shared focus-fire reward to all active participants and an additional assist reward to participants other than the direct attacker. Defeating that target grants a configurable shared defeat bonus.
- Proximity/count/distance inputs and focus-fire/assist rewards are separate signals. Being near a target or ally alone does not produce combat reward.
- The four per-enemy features advance the numeric observation schema to v7. Existing v1-v6 datasets and checkpoints remain preserved and isolated; v7 receives a fresh checkpoint/dataset and must be trained with the new feature layout.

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

## Cover-aware movement and conditional break-contact

- The current numeric observation schema is v8. Each 17×17 terrain cell contains the existing nine numeric values plus `hostile_exposure`, for ten values per cell including the presence mask.
- `hostile_exposure` is sampled only for standable candidate cells. It is the fraction of at most four nearest entities classified by Minecraft's `Enemy` marker, not allied to the observing maid, and within 32 blocks that have clear block-collision line of sight to the candidate maid eye position. The sample count is retained in `TerrainObservation`; no live entity references leave the server thread.
- Cover sampling is configurable through `combat_cover_max_hostiles` (default 4) and `combat_cover_hostile_radius` (default 32 blocks). Observation capture remains on the logical server thread and existing stage profiling measures its cost.
- At sequence completion, a conditional break-contact potential is evaluated when either endpoint has a hostile and either endpoint health ratio is at most 0.35 or sequence damage received is at least 2.0. It combines improvement in center-cell hostile exposure (weight 0.25) and increase in nearest-hostile distance normalized to an 8-block cap (weight 0.25), then clamps to ±0.5 by default. Every value is server-configurable.
- No reward is issued for simply remaining hidden. The reward is suppressed when the maid is already beyond the owner-distance follow threshold and the sequence increases owner separation. Existing combat-event, survival, formation, team coordination, and movement rewards remain active.
- The v7-to-v8 migration creates a separate checkpoint, preserves all nine existing terrain-projection columns, and zero-initializes the new exposure column. The v7 checkpoint and all v7 data artifacts remain unchanged. The new column requires REINFORCE fine-tuning and newly collected v8 experience before the policy can exploit it.
