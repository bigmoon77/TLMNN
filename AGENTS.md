# Repository instructions

## Project scope
- This repository contains the MaidMind Forge 1.20.1 mod and its Python training/inference tools.
- Preserve the single unified combat policy: one model generates ordered movement and attack sequences.
- When a valid non-allied living hostile target is observed, mask both `END_SEQUENCE` and `WAIT` on the first generated action token. Apply the identical mask in REINFORCE log-probability/entropy calculations and filter legacy hostile-context samples beginning with either no-op token.
- NN-controlled movement must cap its TLM speed modifier at 1.0; retain Touhou Little Maid's native 3x swimming behavior through `MaidMoveControl`.
- Clamp every unified-policy movement destination to a horizontal radius around the maid's live owner derived from the smaller server view/simulation distance, minus the configurable `unified_policy_owner_range_safety_chunks` margin (default 3 chunks). Apply the same guard to waypoint movement and attack pursuit in inference_only, continuous, and batch modes; leave non-NN maid tasks unchanged.
- Reward explicit `MOVE_TO_CELL` actions for insufficient horizontal progress toward their waypoint, sampled once per second. After a low-progress sample, try up to three safe adjacent standable detours, excluding previously attempted cells; award the configurable recovery bonus only after reaching a detour, then retry the original waypoint. Skip the waypoint after recovery attempts are exhausted; never teleport.
- Keep Minecraft world/entity access on the logical server thread. Run dataset conversion, model training, and Python inference in background processes.
- Keep training working buffers in RAM. Do not add temporary memory-mapped arrays, snapshot copies, or disk-backed replay staging to reduce RAM use. Capture a byte boundary on append-only JSONL inputs and read that fixed prefix directly.
- Keep inference performance instrumentation split by stage: observation capture, encoding, request serialization, worker queue wait, process write, worker JSON parsing, input/tensor preparation, episodic-memory retrieval, policy generation, response wait/parsing, server-thread dispatch, and sequence application. Report interval averages and per-request DEBUG breakdowns without changing policy behavior; do not conflate worker compute time with Minecraft server-thread delay.
- Keep training and server performance telemetry separate but time-correlated: report each Python stage duration, periodic child-process CPU and host-memory samples, CUDA utilization/allocator memory at training epochs, and server tick interval/work duration. Long tick warnings must indicate whether a training run overlapped the measured interval; telemetry must remain diagnostic and low overhead.
- Scope combat-event, survival, owner-distance, and coordination rewards to an explicitly active sequence window; never carry idle-time rewards across sequence boundaries. Owner-distance pressure is sampled once per second, grows exponentially beyond its configured threshold, is capped, and pauses while hostiles are nearby. Generation-tagged demonstration windows must never drain or consume a newer policy sequence's rewards.
- Per-enemy observation slots include allied-maid proximity, nearby ally count, mean ally distance, and the number of other active policy sequences committed to that target. Keep the selected target visible for the full sequence, including after ranged shots are launched.
- Award focus-fire and assist rewards only when at least two active maid sequences selected the same hostile target and damage/defeat events occur. Keep team damage, non-attacker assist, and shared defeat coefficients independently configurable; proximity alone must never grant combat reward.
- Suppress both Touhou Little Maid owner-follow teleport paths while a unified NN action sequence is executing. The addon Mixin must intercept the shared `EntityMaid.teleportToOwner(LivingEntity)` method and return false only during active NN execution. Keep the Mixin config, refmap generation, and jar manifest registration synchronized. NN movement timeouts cancel the sequence without teleporting the maid to its owner; do not add teleport recovery that bypasses learned movement.

## Implementation rules
- Keep runtime configuration, implementation, and `docs/architecture.md` consistent.
- Resolve an empty inference-worker setting by discovering tools/training/inference_worker.py from the process working directory and its parents. Resolve an empty checkpoint setting to the current world's maidmind/unified_combat_policy.pt. Explicit configured paths must remain absolute and valid.
- Treat the configured inference worker as the anchor for companion Python script paths. Validate every required script as a regular file.
- Preserve existing world experience data, schemas, and checkpoints unless the task explicitly requests migration or deletion. Keep schema sidecars, sequence datasets, episodic-memory artifacts, and automatic checkpoints versioned together; a schema upgrade must not overwrite artifacts from the previous version.
- Keep Java compatible with the repository's Java 17 toolchain.
- Prefer explicit types and descriptive names. Keep methods focused and document non-obvious lifecycle or synchronization behavior.
- Add or update automated tests when changing data validation, path resolution, or Python process behavior.
- Resolve unified-policy checkpoint versions through `tools/training/checkpoint_metadata.py`. Preserve legacy schema v1-v6 loading; require and validate explicit metadata for schema v7 and later, and keep all policy checkpoint consumers on the shared resolver.
- Keep the standard and noisy reinforcement-combat tasks on the same unified policy and action executor. Apply configurable Gaussian logit noise only to the noisy task; keep action validity masks and live-world sequence validation in force.
- Keep the randomized reinforcement-combat task on the same unified policy, executor, reward tracker, and world-scoped experience store. Sample autoregressively from the policy's masked categorical distributions so REINFORCE remains on-policy; preserve all action masks and live-world sequence validation.
- When a REINFORCE snapshot has constant rewards (standard deviation below `1e-6`), skip gradient updates and emit the original validated checkpoint as a no-op candidate. Do not fail the training pipeline or apply entropy-only changes without a reward ranking signal; log the skipped-update reason and reward statistics.
- When a valid non-allied living target exists, the unified policy must not emit `END_SEQUENCE` as its first token. REINFORCE must apply the same first-token action mask, filter legacy hostile-context immediate-END samples, and penalize completed hostile-context sequences that contain no `ATTACK_TARGET` using the configurable reward setting.


- Persist world-level gameplay command settings through Minecraft SavedData; load them before player login and document their default/fallback behavior.

## Validation
- Run `./gradlew build` for Java/Forge changes.
- Run `py -m unittest discover -s tools/dataset -p "test_*.py"` for dataset changes.
- Run `py -m unittest discover -s tools/training -p "test_*.py"` for training/inference changes.
- Keep GitHub Actions CI aligned with these commands.

## Combat policy evaluation
- Keep offline teacher-forced action-prediction metrics clearly distinguished from closed-loop Minecraft combat performance.
- Evaluation datasets must be independently collected and schema-compatible; never describe training-set metrics as held-out performance.
- Preserve checkpoint and episodic-memory pairing when evaluating memory-conditioned policies.
- Run `py -m unittest discover -s tools/training -p "test_*.py"` after evaluator changes.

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

## Cover-aware movement and break-contact reward (schema v8)

- Numeric observation schema v8 appends `hostile_exposure` to each terrain cell. The value is the fraction of up to four nearest non-allied `Enemy` entities within 32 blocks that have unobstructed block-collision line of sight to the candidate cell's maid eye position. Non-standable cells are not ray-tested. Keep the sample count in the value-only terrain observation so missing samples are not interpreted as confirmed cover.
- The Python terrain projection supports legacy 9-value cells and current 10-value cells. Keep the v7 layout loadable; the v7-to-v8 migration copies the existing nine terrain projection columns and zero-initializes the new exposure column.
- Break-contact reward is computed once at sequence completion only when a hostile is present and the maid is at or below the configured low-health ratio or received the configured damage during that active sequence. It combines reduction in current-cell hostile exposure and normalized increase in nearest-hostile distance, then clamps the total to the configured per-sequence absolute cap.
- Do not award break-contact reward for moving farther from the owner when the maid is already beyond `reward_owner_distance_start`. Preserve existing damage, death, survival, formation, team-coordination, and movement rewards.
- Keep schema v7 experience, sidecars, datasets, checkpoints, and episodic-memory artifacts separate and untouched. New schema v8 artifacts use versioned filenames. Validate migration parity with zero hostile-exposure input before using v8 checkpoints.
