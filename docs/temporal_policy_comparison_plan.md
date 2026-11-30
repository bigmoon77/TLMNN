# Temporal Policy Model Comparison Plan

## 1. Purpose

Compare compact recurrent and attention-based temporal policies for MaidMind/TLMNN, with real-time character control as the primary constraint.

The experiment will answer:

- Does temporal context improve combat and movement decisions over the current single-observation policy?
- How do a GRU-based policy and a small causal Transformer compare at similar parameter counts?
- How much training data and how many optimizer updates are required to reach a given level of performance?
- What are the inference latency, memory, and throughput costs in the actual Minecraft-to-Python runtime?
- Which history representation gives the best quality/cost trade-off?

This is a research plan. It does not authorize replacing the deployed policy or changing the current runtime behavior.

## 2. Current-system constraints and data boundary

The current unified combat policy predicts an ordered action sequence from one environment observation. The existing sequence dataset stores one current observation and one next observation per sample, while the `action_types` array represents up to 32 action tokens within a decision sequence. Those 32 action tokens are **not** 32 historical observation frames.

Temporal experiments therefore need a separate history-window construction step. Do not reinterpret the existing action-token dimension as a time dimension.

Relevant existing contracts:

- Preserve the unified policy invariant: movement and combat remain outputs of one jointly trained policy.
- Preserve numeric and categorical schema versions, fingerprints, feature order, action IDs, and vocabulary mappings.
- Keep the existing inference-only checkpoint active while temporal candidates are trained and evaluated separately.
- Keep exact replay records. Compressed temporal features are derived inputs and must not replace source experiences.
- The current runtime captures immutable observations on the server thread and performs inference on a worker thread. Temporal state must not cause world/entity access from the worker.

The numeric input width must be read from the active checkpoint/schema at runtime; do not hard-code a historical width into the experiment.

## 3. Models to compare

All variants must use the same observation feature schema, categorical vocabularies, action decoder, action masks, and output contract wherever possible. The temporal module is the primary variable.

### A. Current-policy baseline (no history)

- Input: current observation only.
- Purpose: establish the existing single-observation quality and latency baseline.
- Keep a frozen checkpoint and record its exact schema fingerprint and model configuration.

### B. FC history baseline

- Encode a fixed number of recent observations and concatenate their representations, or concatenate normalized numeric observations for a clearly defined small-window baseline.
- Use explicit padding/masks for unavailable history.
- This baseline measures the benefit of history without a recurrent or attention mechanism.
- Record its parameter growth as history length increases.

### C. GRU temporal policy

- Encode each observation with a shared observation encoder.
- Update a compact GRU hidden state once per new observation.
- Feed the current observation representation and updated hidden state to the existing unified action decoder.
- Store one hidden state per maid in the runtime.
- Reset hidden state on world/session changes, maid unload/reload when continuity cannot be verified, terminal transitions, schema/checkpoint changes, and explicit sequence resets.
- The first experiment should use a small hidden width (for example 32 or 64), with larger widths included only in the capacity sweep.

### D. Small causal Transformer temporal policy

- Use the same observation encoder as the GRU variant.
- Keep a bounded sliding window of encoded observations and their validity mask.
- Use causal attention so a timestep cannot access future observations.
- Use a small model width (for example 32 or 64), 1–2 encoder layers, and a small number of heads (for example 2 or 4, where dimensions divide evenly).
- Evaluate short context windows first (for example 4, 8, and 16 observations); test 32 only if latency and memory remain acceptable.
- Do not add a large pretrained language-model-style architecture.

The example dimensions above are starting points for a sweep, not final model requirements.

## 4. History construction and frame selection

Build temporal samples by grouping records by maid UUID and sorting by server game time.

For each decision timestamp, construct a history ending at the current observation. Never include future observations, future actions, or rewards from the target decision in the input.

Compare these history policies:

1. **Latest-K:** retain the latest K observations.
2. **Uniform sampling:** choose K observations at fixed offsets from a bounded lookback interval.
3. **Hybrid event sampling:** retain a small recent window plus observations associated with meaningful events, such as damage, target appearance/disappearance, defeat, or a large state change.
4. **Compact deltas (optional follow-up):** represent selected changes such as health delta, target-distance delta, and velocity delta alongside occasional full observations.

Initial K values: 4, 8, and 16. Include a no-history baseline. A 32-step window is an optional stress test, not the default.

History validity rules:

- Do not cross a terminal boundary.
- Do not join records across different maid UUIDs, worlds, sessions, or incompatible schema fingerprints.
- Detect missing or non-contiguous time intervals. Either pad/mask the gap or start a new history; document the chosen rule.
- Preserve actual time gaps as an input feature or positional/time encoding when sampling is non-uniform.
- Keep a fixed maximum history size for predictable runtime cost.
- Event sampling must have a fallback sampling schedule so long periods without events remain represented.

For the first controlled comparison, use one agreed history construction policy across GRU and Transformer. Evaluate alternative selection policies only after the backbone comparison is reproducible.

## 5. Dataset splits and leakage prevention

Use chronological and identity-aware evaluation.

- Split by maid UUID where dataset size permits, so evaluation includes maids unseen during training.
- Also report a chronological holdout for maids represented in both partitions, with a strict time boundary.
- Never randomly split adjacent transitions from the same episode across train and validation.
- Fit normalization statistics on training data only; reuse them unchanged for validation and test.
- Build each history window entirely within its partition and episode boundary. Do not allow a validation/test query to retrieve future or held-out observations as context.
- Keep a final test partition untouched until model and hyperparameter selection are complete.
- Record dataset fingerprint, sample counts, maid counts, time range, split indices, and history-construction version in every run.

If the current dataset is too small for stable identity-aware splits, report that limitation and collect more experience before making a strong generalization claim.

## 6. Fairness and experiment matrix

Use two complementary comparisons.

### A. Matched training-data and update budget

Train every model on the same training samples, with the same chronological splits and fixed optimizer-step checkpoints. Record results at several points, for example:

- 1, 2, 5, 10, 20, and 40 passes over the training set, where feasible.
- Also record exact optimizer updates and examples/tokens consumed; epoch count alone is not comparable when batch sizes differ.

Use the same reward/action targets and evaluation code. Tune learning rates per architecture only in a separate, documented tuning stage.

### B. Matched parameter budget

Compare models at approximately similar trainable parameter counts, for example small, medium, and large budgets. Choose actual sizes after counting parameters in the implemented models.

For every run record:

- Total and trainable parameter counts.
- Model width, layer count, head count, GRU hidden width, and history length.
- Batch size, optimizer, learning rate, weight decay, gradient clipping, seed, and precision.
- Training examples, optimizer updates, epochs, wall-clock training time, and peak GPU memory.
- Checkpoint size and load time.

Do not claim one architecture is more data-efficient based only on a run with a larger model or a different training budget.

## 7. Evaluation metrics

### Policy quality

Use held-out offline metrics as diagnostics, not as the final measure of gameplay quality:

- Action-type accuracy and per-class precision/recall.
- Movement-cell accuracy and target-index accuracy where applicable.
- Sequence exact-match rate and valid-sequence rate.
- Reward prediction metrics only if a reward head is included and trained consistently.

The primary quality measure should be controlled in-game evaluation:

- Mean episode/encounter reward.
- Damage dealt and received.
- Defeats and maid deaths.
- Combat success rate and survival duration.
- Invalid/cancelled action-sequence rate.
- Movement completion and target-revalidation outcomes.

Report mean, standard deviation, and number of evaluation episodes. Use the same worlds, scenarios, starting conditions, and evaluation policy settings across models.

### Runtime cost

Measure both model-only and end-to-end costs:

- Model inference latency: median, P95, and P99.
- Full request round-trip latency, including Java/Python communication.
- Observation capture/encoding time.
- Throughput and missed/late decision intervals.
- CPU and GPU utilization, peak memory, and model resident memory.
- GRU state memory per maid and Transformer history-buffer memory per maid.

Measure warm and cold startup separately. Synchronize CUDA around timed GPU regions. Use repeated runs and report hardware/software versions.

The target is stable real-time behavior at the configured decision interval. Do not assume a fixed FPS target until the actual gameplay scheduling interval and end-to-end budget are agreed.

## 8. Graphs and result artifacts

Generate machine-readable CSV/JSON summaries and reproducible plots. Each result row must include the run ID, model type, parameter count, history length/selection policy, seed, dataset fingerprint, optimizer updates, examples consumed, elapsed training time, quality metrics, inference latency, and memory metrics.

Required graphs:

1. **Learning curve vs optimizer updates:** held-out quality and in-game reward against optimizer updates.
2. **Learning curve vs examples consumed:** quality/reward against training examples or tokens consumed.
3. **Learning curve vs wall-clock time:** quality/reward against elapsed training time.
4. **Model scale vs quality:** parameter count against final held-out and in-game performance.
5. **Model scale vs latency:** parameter count against median/P95 inference latency.
6. **History length vs quality/cost:** history length against performance, latency, and memory.
7. **Quality-latency trade-off:** each run as a point, with latency on the x-axis and policy quality on the y-axis.

Use separate plots for offline metrics and in-game metrics. Include error bars or confidence intervals when repeated seeds/episodes are available. Do not draw interpolated curves that imply measurements between observed runs. Preserve raw result files so plots can be regenerated.

## 9. Runtime integration design

Temporal state is per maid and must be owned by a clearly defined runtime component.

### GRU

- Send the current observation plus the maid's previous hidden state to the worker.
- Return or retain the updated hidden state for the next decision.
- Ensure only one in-flight request per maid, or explicitly version requests so stale hidden states cannot overwrite newer state.
- Reset state on the lifecycle boundaries defined above.
- Keep hidden state out of persistent replay records initially; replay must remain deterministic and reconstructable from observations.

### Transformer

- Maintain a bounded per-maid ring buffer of encoded observations, timestamps, and validity masks.
- Append only once per accepted observation.
- Bound the buffer by the configured context length.
- Clear it on the same lifecycle boundaries as GRU state.
- Avoid repeated encoding of old observations if the implementation can safely cache their encoded representations.

For both variants, preserve the current server-thread/worker-thread boundary and the current safe candidate-checkpoint activation lifecycle. A temporal checkpoint must not be promoted until schema, history protocol, reset behavior, latency, and gameplay validation all pass.

## 10. Implementation phases and exit criteria

### Phase 0 — Baseline and instrumentation

- Freeze the current policy checkpoint and dataset/split fingerprints.
- Record parameter count, inference latency, memory, and current gameplay metrics.
- Verify that the evaluation harness can reproduce the baseline.

Exit: baseline results and raw metadata can be regenerated.

### Phase 1 — Temporal dataset builder

- Build per-maid chronological histories from existing transition/sequence records.
- Add terminal, time-gap, session, schema, and split-boundary validation.
- Export deterministic history windows and masks.
- Add unit tests for ordering, padding, reset boundaries, and future-data leakage.

Exit: identical inputs are produced across repeated runs, and tests prove no future or cross-episode leakage.

### Phase 2 — GRU prototype

- Add a compact GRU temporal module behind a separate model configuration/checkpoint format.
- Train and evaluate offline with the current action decoder.
- Measure parameter count, training curves, and inference latency.

Exit: GRU candidate loads in an isolated worker and passes offline and runtime protocol tests.

### Phase 3 — Small Transformer prototype

- Add a compact causal Transformer using the same observation encoder and action decoder.
- Train and evaluate on exactly the same splits and budgets as GRU.
- Verify causal masking with a test that changing future tokens cannot affect earlier outputs.

Exit: Transformer candidate loads in an isolated worker and passes the same protocol tests.

### Phase 4 — Comparison and ablations

- Run matched-data/update and matched-parameter experiments.
- Compare latest-K, uniform, and hybrid event sampling.
- Run multiple seeds where data and compute permit.
- Generate all required graphs and a concise result summary.

Exit: every graph is generated from saved raw metrics and every run is reproducible from recorded configuration.

### Phase 5 — Controlled gameplay evaluation

- Evaluate candidates in isolated test worlds/scenarios.
- Compare against the frozen baseline under identical conditions.
- Validate per-maid state isolation, resets, unload/reload, task changes, terminal transitions, and worker restart behavior.
- Promote no candidate automatically.

Exit: a candidate demonstrates a meaningful quality improvement while meeting the agreed end-to-end latency and stability budget.

## 11. Proposed repository layout

The exact paths can be adjusted to match the implementation when work begins.

```text
docs/
  temporal_policy_comparison_plan.md

tools/
  dataset/
    prepare_temporal_dataset.py
    test_prepare_temporal_dataset.py
  training/
    train_temporal_policy.py
    evaluate_temporal_policy.py
    benchmark_temporal_inference.py
  experiments/
    configs/
    results/
    plots/
```

Keep generated datasets, checkpoints, and large raw experiment artifacts out of Git unless there is an explicit reason to version them. Commit small configuration files, scripts, test fixtures, and summary tables/plots as appropriate.

## 12. Risks and decisions to revisit

- **Data volume:** temporal windows do not create new independent experiences. Overlapping windows can inflate sample count without increasing information. Report unique transitions/episodes as well as window count.
- **Reward attribution:** preserve the current completed-sequence reward boundary. Do not assign one sequence reward independently to every historical frame without a defined credit-assignment method.
- **Policy drift:** offline imitation/behavior metrics may not predict closed-loop gameplay performance. In-game evaluation is mandatory before promotion.
- **Hidden-state staleness:** asynchronous inference can produce out-of-order recurrent state. Enforce one in-flight request per maid or version every state update.
- **Sampling bias:** event-based frame selection can omit uneventful but important intervals. Keep a periodic fallback and compare sampling strategies.
- **Capacity vs architecture:** parameter-matched and compute-matched comparisons answer different questions; report both where feasible.
- **Real-time budget:** optimize end-to-end latency, not only neural-network forward time.

## 13. Initial recommendation

Start with Phase 0 and Phase 1 only after the current gameplay/action-execution path is stable enough to provide trustworthy experience data.

Then implement GRU and small causal Transformer as separate experimental candidates. Keep the current unified policy as the baseline and fallback. Do not choose a winner from parameter count or offline loss alone; choose based on learning curves, held-out gameplay performance, and end-to-end real-time cost.
