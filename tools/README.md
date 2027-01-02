# MaidMind dataset tools

## Convert a world replay file into a training dataset

Python 3.10+ and NumPy are required.

```powershell
py -m pip install -r tools/requirements.txt
py tools/dataset/prepare_dataset.py --input "run/saves/New World/maidmind/combat_experience.jsonl"
```

The output is written beside the input as `combat_dataset.npz`. Override it with `--output`.

The converter streams the JSONL file line by line and validates every v2 record against
`combat_feature_schema.json` before accepting it. It checks record version, schema version
and fingerprint, exact feature order and vector length, finite values, action IDs 0–3,
finite rewards, maid UUID, game time, and terminal/non-terminal next-state rules.

Malformed or incompatible records are skipped and reported. Use `--strict` to fail
instead of producing a partial dataset. Legacy v1 records are counted and skipped because
they do not contain encoded vectors. Their raw observations remain available for a future migration tool.

## NPZ arrays

| Array | Shape | Type | Meaning |
|---|---|---|---|
| `states` | [N, input_size] | float32 | Current observation |
| `actions` | [N] | int64 | Action ID |
| `rewards` | [N] | float32 | Scalar reward |
| `next_states` | [N, input_size] | float32 | Next observation; zero-filled for terminal samples |
| `terminals` | [N] | bool | Terminal transition mask |
| `maid_uuids` | [N] | string | Maid identity |
| `game_times` | [N] | int64 | World game time |
| `feature_names` | [input_size] | string | Ordered feature names |
| `schema_version`, `schema_fingerprint` | scalar | | Input contract |

Action IDs are stable: 0 = HOLD, 1 = APPROACH_TARGET, 2 = RETREAT_FROM_TARGET,
3 = ATTACK_TARGET. Do not change their meanings after data has been collected.

This tool only prepares and validates samples. It does not train or modify a model.


## First policy initialization and subsequent learning

When the configured unified-policy checkpoint does not exist, the mod initializes it from recorded complete action sequences. Before a first model exists, enable the server config key `enable_tlm_sequence_demonstrations=true` so the existing TLM melee AI supplies teacher sequences; this recorder observes paths and targets without issuing commands. In continuous mode, the default trigger is 64 newly recorded sequences; in batch mode, use `/maidmind learning train` after collecting at least two sequences. The initial behavior-cloning epoch count is controlled by the server config key `learning_initialization_epochs` (default: 50).

The initial candidate is trained with `unified_combat_policy.py`. Once its inference worker starts successfully, the candidate is promoted to the configured checkpoint path. Later training runs use `reinforcement_trainer.py` to update the existing model with sequence rewards.

## Convert unified combat action sequences

The unified-policy dataset is stored separately from the legacy single-action replay:

```powershell
py tools/dataset/prepare_sequence_dataset.py --input "run/saves/New World/maidmind/combat_action_sequences.jsonl"
```

The converter validates each complete ordered sequence, including its explicit final END_SEQUENCE token (up to 31 action tokens plus the stop token), and exports:

| Array | Shape | Meaning |
|---|---|---|
| `states` / `next_states` | [N, input_size] | Numeric environment observations |
| `action_types` | [N, 32] | 0 = MOVE_TO_CELL, 1 = ATTACK_TARGET, 2 = WAIT, 3 = END_SEQUENCE |
| `move_grid_x` / `move_grid_z` | [N, 32] | Ordered local 17×17 grid waypoints |
| `target_indices` | [N, 32] | Entity slot for attack tokens; -1 otherwise |
| `wait_ticks` | [N, 32] | WAIT duration; zero otherwise |
| `action_mask` | [N, 32] | Valid sequence-token mask |
| `entity_type_indices` / `next_entity_type_indices` | [N, 32] | Current/next categorical enemy type indices |
| `entity_type_vocabulary` | [vocabulary_size] | Entity registry identifiers; index 0 is padding |
| `terrain_block_indices` / `next_terrain_block_indices` | [N, 289, 3] | Current/next ground, feet, and head block categories |
| `terrain_block_vocabulary` | [vocabulary_size] | Block registry identifiers; index 0 is padding |
| `equipment_item_indices` / `next_equipment_item_indices` | [N, inventory_slots] | Current/next categorical item indices |
| `equipment_counts` / `next_equipment_counts` | [N, inventory_slots] | Current/next stack counts by maid inventory slot |
| `equipment_vocabulary` | [vocabulary_size] | Item registry identifiers; index 0 is padding |
| `schema_version`, `categorical_schema_version`, `schema_fingerprint` | scalar | Input contract versions and fingerprint |
| `rewards`, `terminals` | [N] | Reward for the complete sequence and terminal flag |

Movement and attack tokens remain in one ordered target sequence. The converter does not split them into separate training datasets or policies.

Run validation tests with:

```powershell
py -m unittest discover -s tools/dataset -p "test_*.py"
```

The sequence format defines the training-data contract. The Python unified model and trainer are integrated with Java runtime inference. `UnifiedCombatInferenceRuntime` submits immutable observations asynchronously, and `UnifiedCombatSequenceExecutor` validates and executes the returned ordered waypoints, attacks, waits, and sequence termination on the logical server thread. See `docs/architecture.md` for the runtime lifecycle and safety rules.

## Train the unified sequence network

Install the optional training dependencies:

```powershell
py -m pip install -r tools/training/requirements.txt
```

Train one shared encoder/Transformer decoder:

```powershell
py tools/training/unified_combat_policy.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --output "run/saves/New World/maidmind/unified_combat_policy.pt"
```

The model encodes maid state, 32 entity slots, the 17×17 terrain grid and categorical block layers, enemy types, and inventory items into one shared environment memory. A single autoregressive Transformer decoder generates the ordered token sequence. Action-type, terrain-cell, target, and wait projections are output heads from that same decoder representation; they are not independent policies.

Training initially uses sequence-level behavior cloning. The reward and terminal arrays are retained for reward-driven reinforcement learning. Action-type loss uses bounded inverse-frequency weights (square-root inverse frequency by default, capped at 5 before normalization), and logs the action histogram and effective weights. Validation groups samples into combat episodes using world game-time gaps (`--episode-gap-ticks`, default 1,200); a single continuous episode falls back to a chronological timestamp holdout. The checkpoint includes model dimensions, feature fingerprint, categorical vocabularies, action counts/weights, and validation split metadata. The same checkpoint format is consumed by the Java-managed inference worker.

Run the optional model shape/gradient test after installing the training dependencies:

```powershell
py -m unittest discover -s tools/training -p "test_*.py"
```

## Collect sequence demonstrations in Minecraft

In the server config, set:

```toml
enable_tlm_sequence_demonstrations = true
enable_initial_combat_policy = false
```

The collector observes the normal TLM melee task's current navigation path and attack target. It does not control the maid. Every 20 ticks it closes one sequence sample with the reward accumulated during that window. Only maids using an `IAttackTask` are included.

After collecting enough samples, convert the file:

```powershell
py tools/dataset/prepare_sequence_dataset.py --input "run/saves/New World/maidmind/combat_action_sequences.jsonl"
```

This is an optional teacher-data source. The eventual runtime policy remains one unified neural network for both route generation and attacks.

## Run the unified policy inference worker

The persistent JSON-lines worker loads one trained checkpoint and keeps it in memory. It accepts one encoded observation per line on standard input and emits one response per line on standard output:

```powershell
py tools/training/inference_worker.py --checkpoint "run/saves/New World/maidmind/unified_combat_policy.pt" --device auto
```

The first output line is a readiness object. Each subsequent request uses the same encoded observation fields written by Java storage: schema versions and fingerprint, numeric `values`, `entityTypeIds`, the three 289-entry terrain block arrays, and inventory slot/item/count arrays. Responses contain the complete ordered `actions` list with an explicit final `END_SEQUENCE` token. The worker rejects incompatible numeric schemas, categorical schemas, fingerprints, malformed arrays, and inventory slots outside the checkpoint's trained slot shape.

Unknown categorical identifiers map to the padding/unknown vocabulary index 0. The worker does not access Minecraft or choose replacement actions; it only runs the checkpoint and returns the model's sequence. Java owns process management, validates the response, and executes the exact ordered sequence on the server thread.

Run worker protocol tests with:

```powershell
py -m unittest discover -s tools/training -p "test_*.py"
```



## Experimental neural episodic memory

The small auxiliary memory prototype learns a 64-dimensional latent representation for each complete experience sequence. It encodes both observations, the ordered action sequence, reward, and terminal flag. The latent bank is useful for similarity-based retrieval of related past episodes.

```powershell
py tools/training/train_episodic_memory.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --checkpoint "run/saves/New World/maidmind/episodic_memory.pt" --memory "run/saves/New World/maidmind/episodic_memory_bank.npz" --device auto
```

This is an offline experiment. It does not replace the exact replay dataset and is not connected to live policy inference. The autoencoder is lossy, so keep the original experiences until retrieval quality and downstream learning effects have been evaluated.

Run its tests with:

```powershell
py -m unittest discover -s tools/training -p "test_*.py"
```


### Train the regularized episodic-memory encoder

The regularized trainer standardizes descriptor features using training-split statistics and adds VICReg-style variance and covariance penalties to reconstruction loss. Normalization parameters are saved in the checkpoint and applied by the evaluator.

Keep the original model and memory bank. Use separate output names for the experiment:

```powershell
py tools/training/train_episodic_memory.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --checkpoint "run/saves/New World/maidmind/episodic_memory_vicreg.pt" --memory "run/saves/New World/maidmind/episodic_memory_bank_vicreg.npz" --device auto
```

The default regularization weights are `--variance-weight 0.1` and `--covariance-weight 0.01`. Use `--minimum-feature-std 0.05` to set the lower bound for feature standard deviations. Batch size must be at least 2.

Evaluate the new files with the same evaluator:

```powershell
py tools/training/evaluate_episodic_memory.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --checkpoint "run/saves/New World/maidmind/episodic_memory_vicreg.pt" --memory "run/saves/New World/maidmind/episodic_memory_bank_vicreg.npz" --top-k 5 --query-index 0 --device auto
```

Compare the new effective rank and retrieval metrics with the original model. A higher effective rank alone is not sufficient; retrieval should also outperform the random-neighbor baseline while reconstruction remains useful.

### Train reward-aware episodic memory

The reward-aware experiment retains feature normalization and VICReg regularization, and adds:
- A latent reward-prediction head trained against tanh-scaled sequence rewards.
- A soft contrastive target combining current-observation similarity and reward similarity.
- Evaluation of reward prediction MAE, RMSE, correlation, and a mean-reward baseline.

Keep the existing original and VICReg checkpoints/banks. Train the new experiment into separate files:

```powershell
py tools/training/train_episodic_memory.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --checkpoint "run/saves/New World/maidmind/episodic_memory_semantic.pt" --memory "run/saves/New World/maidmind/episodic_memory_bank_semantic.npz" --device auto
```

The default weights are `--reward-weight 0.2` and `--contrastive-weight 0.05`. The contrastive target balances current-state similarity and reward similarity with `--state-similarity-weight 0.5`. The similarity scale and temperatures can be tuned independently.

Evaluate using the normal evaluator. Compare reward prediction against its mean baseline, and compare leave-one-out retrieval against the random-neighbor baseline. Do not select a model from Effective Rank alone.

```powershell
py tools/training/evaluate_episodic_memory.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --checkpoint "run/saves/New World/maidmind/episodic_memory_semantic.pt" --memory "run/saves/New World/maidmind/episodic_memory_bank_semantic.npz" --top-k 5 --query-index 0 --device auto
```


### Evaluate episodic-memory retrieval

After training the episodic-memory encoder, run leave-one-out retrieval evaluation:

```powershell
py tools/training/evaluate_episodic_memory.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --checkpoint "run/saves/New World/maidmind/episodic_memory.pt" --memory "run/saves/New World/maidmind/episodic_memory_bank.npz" --top-k 5 --query-index 0 --device auto
```

The evaluator excludes each query episode from its own neighbor set, verifies that the checkpoint and latent bank match the dataset, and reports similarity, reward, and action-histogram metrics. It also reports latent dimension spread, active dimensions, covariance effective rank, random-pair cosine statistics, per-section reconstruction MSE, and a deterministic random-neighbor baseline. These diagnostics help identify latent representation collapse and determine whether nearest-neighbor retrieval improves over random selection. `--query-index` prints the nearest episodes for one sample. This is an offline whole-episode comparison: it includes actions, next state, and reward. Live decision-time retrieval uses the separate current-observation query encoder described below.


### Validate episodic-memory generalization

The trainer now reserves the latest 20% of each maid's episodes for validation. Earlier episodes are used for training and form the exported memory bank. Single-episode maid histories remain in training. Normalization statistics are fitted on training data only, preventing validation leakage.

Train a fresh reward-aware model and bank (the existing semantic artifacts are preserved if you choose new output names):

```powershell
py tools/training/train_episodic_memory.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --checkpoint "run/saves/New World/maidmind/episodic_memory_semantic_holdout.pt" --memory "run/saves/New World/maidmind/episodic_memory_bank_semantic_holdout.npz" --device auto
```

Evaluate held-out queries against the training-only memory bank:

```powershell
py tools/training/evaluate_episodic_memory_holdout.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --checkpoint "run/saves/New World/maidmind/episodic_memory_semantic_holdout.pt" --memory "run/saves/New World/maidmind/episodic_memory_bank_semantic_holdout.npz" --top-k 5 --query-index 0 --device auto
```

The evaluator reports held-out reward prediction and reconstruction errors, nearest-training-neighbor reward/action similarity, and a deterministic random-bank baseline. The split is chronological per maid, not a random row split, reducing leakage from nearby episodes. The offline validation query still uses the full held-out episode descriptor (including next state, actions, and reward). The separate current-observation-only query encoder and optional Minecraft worker integration are documented below.


### Train a reward-aware live-observation episodic memory

The first query-encoder experiment distilled the full-episode teacher latent. Although teacher cosine reached 0.972, held-out retrieval underperformed a random bank. The teacher sees future state, selected actions, and reward, which are unavailable at decision time. Matching that latent does not guarantee useful live retrieval.

The current experiment trains the query encoder and memory bank in the same vector space, using current observations only:
- A reward head predicts the tanh-scaled episode reward from the current observation.
- A semantic contrastive objective aligns latent neighborhoods with both current-state similarity and reward similarity.
- The memory bank is generated by encoding the training observations with this same query encoder, so query and bank vectors are directly compatible.
- The latest 20% of each maid's episodes remain held out. Normalization and bank construction use training episodes only.

Train a fresh encoder and bank:

```powershell
py tools/training/train_observation_query_encoder.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --output "run/saves/New World/maidmind/episodic_memory_query_reward.pt" --memory-output "run/saves/New World/maidmind/episodic_memory_bank_query_reward.npz" --device auto
```

The current trainer stores a robust reward transform in checkpoint format version 3:
`sign(reward) * tanh(log1p(abs(reward)) / scale)`. The scale is fitted from the training split only (90th percentile of log reward magnitude). This avoids collapsing almost all high positive rewards to the same value as plain `tanh(reward)`. The evaluator reads the checkpoint transform automatically and remains compatible with older version 2 checkpoints. Retrain after pulling changes; old query checkpoints retain their original saturated reward targets.

Evaluate held-out current-observation queries:

```powershell
py tools/training/evaluate_observation_query_encoder.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --query-checkpoint "run/saves/New World/maidmind/episodic_memory_query_reward.pt" --memory "run/saves/New World/maidmind/episodic_memory_bank_query_reward.npz" --top-k 5 --query-index 0 --device auto
```

Only enable runtime retrieval after retrieved reward and action similarity outperform the random-bank baseline. The query encoder and bank must share the dataset schema fingerprint and exact chronological training split.

### Connect episodic retrieval to the Minecraft inference worker

The persistent Python worker loads the current-observation query checkpoint and matching latent bank alongside the unified combat policy. It retrieves up to five similar episodes and constructs a 64-dimensional context from their latent vectors. Retrieval is restricted to entries with `game_time < current_game_time`, so same-tick and future experiences are excluded.

A legacy policy checkpoint (without `model_config.memory_size`) continues to run without memory conditioning and only reports retrieval diagnostics. A memory-conditioned checkpoint declares `memory_size=64`; the retrieved context is projected into an additional Transformer encoder token and can influence the generated movement/attack sequence.

First create a memory-conditioned policy checkpoint from the existing policy and two-head memory artifacts:

```powershell
py tools/training/train_memory_conditioned_policy.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --checkpoint "run/saves/New World/maidmind/unified_combat_policy.pt" --episodic-query-checkpoint "run/saves/New World/maidmind/episodic_memory_query_two_head.pt" --episodic-memory "run/saves/New World/maidmind/episodic_memory_bank_query_two_head.npz" --output "run/saves/New World/maidmind/unified_combat_policy_memory.pt" --device auto
```

After validating the output, configure:

- `unified_policy_checkpoint`: the new `unified_combat_policy_memory.pt`.
- `unified_policy_episodic_query_checkpoint`: the exact `episodic_memory_query_two_head.pt` used during fine-tuning.
- `unified_policy_episodic_memory`: its matching `episodic_memory_bank_query_two_head.npz`.

The worker validates schema fingerprints, observation width, latent width, and exact training-bank indices before becoming ready. A memory-conditioned policy refuses to start if either memory artifact is missing or incompatible.


### Evaluate live-observation episodic-memory retrieval

After training the current-observation query encoder, evaluate its held-out retrieval quality:

```powershell
py tools/training/evaluate_observation_query_encoder.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --query-checkpoint "run/saves/New World/maidmind/episodic_memory_query_reward.pt" --memory "run/saves/New World/maidmind/episodic_memory_bank_query_reward.npz" --top-k 5 --device auto
```

In addition to reward prediction and random-neighbor comparisons, the evaluator reports train/validation reward quantiles, precision@k for retrieving the training bank's top-decile rewards, results split by top-decile versus ordinary validation-query rewards, and the relationship between sampled current-state cosine similarity and absolute reward gaps. The high-reward precision baseline is the fraction of training-bank entries in its top reward decile, which is the expected precision of uniform random retrieval. These are diagnostic metrics; they do not authorize enabling episodic memory in the live policy by themselves.


### Separate live-state retrieval from reward prediction

The two-head query encoder experiment separates the retrieval embedding from reward estimation. Its state encoder learns a state-only contrastive space; an independent reward network predicts the transformed episode reward from the same current observation. The reward loss cannot directly alter the state encoder parameters. This checkpoint uses format version 4, while the evaluator and inference worker remain compatible with older query checkpoints.

Train and evaluate without overwriting previous experiment artifacts:

```powershell
py tools/training/train_observation_query_encoder.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --output "run/saves/New World/maidmind/episodic_memory_query_two_head.pt" --memory-output "run/saves/New World/maidmind/episodic_memory_bank_query_two_head.npz" --device auto
py tools/training/evaluate_observation_query_encoder.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --query-checkpoint "run/saves/New World/maidmind/episodic_memory_query_two_head.pt" --memory "run/saves/New World/maidmind/episodic_memory_bank_query_two_head.npz" --top-k 5 --device auto
```

Compare held-out reward prediction, retrieved reward, top-decile Precision@5, positive-reward rate, and action-histogram cosine against the random-bank baseline. The two-head encoder is the current candidate for memory-conditioned policy training; the separate policy fine-tuning step below is required before retrieved context can influence action generation.



### Reward-aware candidate-generation experiment

The two-head query encoder now supports a mixed state/reward contrastive target for its retrieval embedding. The default `--state-similarity-weight 0.75` keeps current-state similarity dominant while allowing transformed-reward similarity to shape candidate neighborhoods. The independent reward-prediction head remains separate and does not directly update the retrieval embedding. Set the weight to `1.0` to reproduce the previous state-only objective.

Keep the existing two-head checkpoint and bank as the baseline. Train this experiment into new files:

```powershell
py tools/training/train_observation_query_encoder.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --output "run/saves/New World/maidmind/episodic_memory_query_reward_aware.pt" --memory-output "run/saves/New World/maidmind/episodic_memory_bank_query_reward_aware.npz" --state-similarity-weight 0.75 --reward-similarity-scale 0.25 --device auto
```

Evaluate it with the same chronological holdout and expanded candidate sweep used for the baseline. Compare candidate top-decile recall and precision at every pool size before comparing reranked Precision@5 and action similarity. If the 0.75 result improves candidate recall without an unacceptable loss of behavioral similarity, also train a `--state-similarity-weight 0.5` variant. These remain offline experiments and do not change Minecraft runtime behavior.


### Evaluate reward-based reranking

The live-observation evaluator automatically prints a `reward_reranking` sweep. It considers the top 20/50/100 state-similar training memories and reranks them using historical reward percentile weights 0, 0.25, 0.5, 1, and 2. Weight 0 provides the candidate-pool state-only baseline. In addition to overall retrieved reward, positive-reward rate, top-decile Precision@K, action-histogram cosine, and retained state similarity, the sweep reports candidate-pool top-decile recall, separate high-reward/ordinary-query metrics, and deltas against the state-only baseline for each candidate size. Pass `--reranking-csv "run/saves/New World/maidmind/episodic_memory_reranking_two_head.csv"` to export every configuration and metric to a UTF-8-BOM CSV for spreadsheet analysis and graphing. MaidMind CSV results under `run/saves/*/maidmind/` are intentionally tracked by Git; commit the CSV after each experiment so retrieval changes can be compared against the exact model/data revision. For example: `git add "run/saves/New World/maidmind/episodic_memory_reranking_two_head.csv"` followed by `git commit -m "results: record episodic memory reranking evaluation"`. Increasing reward alone is insufficient if behavioral relevance collapses. This is evaluation-only and does not alter the model or runtime behavior.


#### Expanded two-stage retrieval sweep

The reranking sweep now defaults to wider state-similarity candidate pools (100, 250, 500, and 1,000) and a finer historical-reward weight grid (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, and 2.0). Override either grid with `--reranking-candidate-sizes` or `--reranking-reward-weights`.

Candidate generation is evaluated separately from final top-K reranking. The CSV reports candidate-pool top-decile recall, candidate-pool top-decile precision, the random-bank precision expectation, and precision lift. This distinguishes a weak state-similarity candidate generator from a reranker that simply reorders the candidates it receives.

Example:

```powershell
py tools/training/evaluate_observation_query_encoder.py --dataset "run/saves/New World/maidmind/combat_sequence_dataset.npz" --query-checkpoint "run/saves/New World/maidmind/episodic_memory_query_two_head.pt" --memory "run/saves/New World/maidmind/episodic_memory_bank_query_two_head.npz" --top-k 5 --device auto --reranking-csv "run/saves/New World/maidmind/episodic_memory_reranking_two_head_expanded.csv"
```

The expanded sweep remains an offline evaluation. Action-histogram similarity is an evaluation metric only; it is not available as a live query-time reranking input.

## Periodic episodic-memory training during Minecraft sessions

When the server learning mode is `continuous` or `batch`, the background learning manager also rebuilds the live-observation episodic query encoder from the accumulated `combat_action_sequences.jsonl` snapshot.

This runs after the same snapshot has been converted to `combat_sequence_dataset.npz` for policy training. It does not block the Minecraft server thread.

- Continuous mode starts a run after `learning_continuous_sample_threshold` new completed sequences.
- Batch mode runs when `/maidmind learning train` is invoked.
- The query encoder is retrained from the full accumulated dataset each time. It is not updated one sample at a time.
- Retrieval training explicitly uses `--state-similarity-weight 1.0` to preserve state-only candidate generation. Reward prediction remains an independent head; reward reranking is evaluated separately.
- Training duration is controlled by the server config `learning_episodic_memory_epochs` (default 40).

Each successful run writes these files beside `combat_action_sequences.jsonl`:

| File | Purpose |
|---|---|
| `episodic_memory_query_online.pt` | Candidate current-observation query encoder |
| `episodic_memory_bank_query_online.npz` | Matching training-only latent bank |
| `episodic_memory_online_reranking.csv` | Held-out candidate-pool and reward-reranking metrics |

The evaluator uses the per-maid chronological holdout and reports candidate top-decile recall/precision, precision lift over random, retrieved reward, Precision@5, and action-histogram similarity. The complete sweep is saved to CSV and also appears in the Minecraft log. These candidate artifacts do not replace the configured runtime query checkpoint/bank automatically. Review the held-out results before changing the runtime config.

Check progress with:

```text
/maidmind learning status
```

## Evaluate a trained combat policy

The offline evaluator compares a checkpoint with a **separate held-out** sequence dataset.
It reports action-token accuracy, full-sequence exact match (including action arguments),
movement-cell accuracy, attack-target accuracy, wait-duration accuracy, action confusion,
sequence loss, and the recorded reward distribution.

Reserve a separate evaluation world and do not train on its recorded sequences. Convert
its JSONL file with the matching feature schema, then run:

```powershell
py tools/dataset/prepare_sequence_dataset.py --input "run/saves/Combat Evaluation/maidmind/combat_action_sequences.jsonl" --schema "run/saves/Combat Evaluation/maidmind/combat_feature_schema.json" --output "run/saves/Combat Evaluation/maidmind/combat_sequence_evaluation.npz" --strict

py tools/training/evaluate_combat_policy.py --checkpoint "run/saves/Training World/maidmind/unified_combat_policy.pt" --dataset "run/saves/Combat Evaluation/maidmind/combat_sequence_evaluation.npz" --output "run/saves/Combat Evaluation/maidmind/combat_policy_evaluation.json" --device auto
```

For memory-conditioned checkpoints, also pass the paired `--episodic-query-checkpoint`
and `--episodic-memory` files. See [combat policy evaluation](../docs/combat_policy_evaluation.md)
for the full workflow and interpretation.

This is teacher-forced action prediction evaluation, not a live Minecraft win-rate
benchmark. A controlled in-game arena benchmark remains a separate future task.


## Commander BC exclusion and RL graded collection

The commander exporters support skipping lethal-melee matchups (tank-family types and effective melee damage >= 100):

```powershell
py tools/commander/export_dataset.py --trajectory run/commander_trajectory.jsonl --output run/commander_nn2_v5_dataset_no_lethal.json --exclude-min-melee-damage 100
py tools/commander/export_transformer_dataset.py --trajectory run/commander_trajectory.jsonl --output run/commander_transformer_dataset_no_lethal.npz --exclude-min-melee-damage 100
```

For RL data collection, run an arena row with mask-respecting role exploration (`epsilon 0.1`), for example `maidmind commander auto nn2 40 commander_weights2_v5_no_lethal.json 0.1`. The trajectory records per-decision reward v0 components and the episode log records grades S/A/B/C plus terminal reward. Split the collected trajectory into graded datasets with:

```powershell
py tools/commander/split_graded_dataset.py --trajectory run/commander_trajectory_rl.jsonl --episodes run/commander_episodes.jsonl --out-dir run/rl_graded
```

Grade-weighted NN2 BC combines the no-lethal teacher export with the graded RL datasets using repeatable `--extra-dataset path@weight` inputs:

```powershell
py tools/commander/train_nn2.py --dataset run/commander_nn2_v5_dataset_no_lethal.json --dataset-weight 1.0 --extra-dataset "run/rl_graded/commander_nn2_grade_S.json@2.0" --extra-dataset "run/rl_graded/commander_nn2_grade_A.json@1.0" --extra-dataset "run/rl_graded/commander_nn2_grade_B.json@0.3" --extra-dataset "run/rl_graded/commander_nn2_grade_C.json@0.1" --out run/commander_weights2_v5_grade_weighted.json --copy-tools tools/commander/commander_weights2_v5_grade_weighted.json --epochs 150 --history-dropout 0.3
```

`commander_nn2_v6` (113 values) appends four recent per-arena outcome-context values to v5: last episode result versus the same enemy type, last episode maid deaths, recent maximum single-hit damage taken in a 1,200-tick window, and completed episodes versus that enemy type. New trajectory rows record them as `nn2OutcomeFeatures`; `export_dataset.py` defaults to v6 and `split_graded_dataset.py` exports v6 grade datasets by default (`--schema commander_nn2_v5` remains available for v5).

## NN2 deeper architecture and PPO fine-tuning

`tools/commander/train_nn2.py --hidden-layers 128,128,128` (or `256,256,256`) trains a three-hidden-layer NN2 from `run/commander_nn2_v5_dataset_no_lethal.json`; compare the held-out destination error to choose the architecture. `NeuralCommander2` loads these multi-layer checkpoints without code changes.

For on-policy collection, `/maidmind commander auto nn2 40 <weightsFile> 0 1.0` enables mask-respecting temperature sampling (`explorationEpsilon=0`, `explorationTemperature=1.0`). The trajectory logs per-maid `allowedRoles`, `roleLogprob`, `destMean`, `destOffset`, `destLogprob`, and `explorationTemperature`; greedy inference leaves them and the fixed 0.15-normalized-block destination exploration noise unchanged. `--entropy-coef` adds the mask-valid role entropy bonus (0 disables; 0.05 / 0.10 are the pre-registered experiment values); the role log-probability gradient sign is `d log p_a / d logit = (onehot(a) - p) / T`. The trainer zeroes the v4 history block for `zero_history_inputs` checkpoints and copies inference flags (`adaptive_cell_refinement`, `weapon_availability_mask`, `weapon_availability_mask_mode`, `stall_break_engage`, etc.) into the output weights. A PPO update over a bounded trajectory/episode line range is run with:

```powershell
py tools/commander/train_ppo_nn2.py --checkpoint run/commander_weights2_v5_128x3_ppo_init.json --trajectory run/commander_trajectory.jsonl --start-line 15524 --end-line 23241 --episodes run/commander_episodes.jsonl --episode-start-line 27840 --episode-end-line 28400 --out run/commander_weights2_v5_128x3_ppo_r1.json --epochs 2 --batch 256 --lr 0.00005 --value-lr 0.0003 --dest-weight 0.5 --temperature 1.0 --summary-out run/ppo3_r1_summary.json
```

The trainer uses reward v0 decision-interval components plus the completed episode's reward remainder as terminal reward, GAE (gamma 0.99, lambda 0.95), clip 0.2, a categorical mask-respecting role surrogate, a Gaussian destination-head surrogate, and a separate value head. Checkpoint selection compares greedy 33-arena evaluation win rate and rolls back when a candidate drops by more than 3 percentage points.

### OG-PPO option head and zero-gated low-rank corrections

- `tools/commander/train_ogppo_nn2.py` adds K=4 option logits from the last
  hidden layer and rank-2 option-conditioned corrections to the role logits
  and destination-mean coordinates. The scalar correction gate starts at 0.0,
  so an initialized OG-PPO checkpoint reproduces the source checkpoint's role
  logits and destination means exactly (checked by unit test and by Java load
  parity before rollout). Option parameters are stored in the `ogppo` block of
  the NN2 weight JSON; legacy checkpoints without that block load unchanged.
- Rollout exploration samples options from a 0.2 uniform mixture and logs
  `option`, `optionLogprob`, `inputFeatures`, and the existing conditional
  role/destination log-probabilities. The trajectory also records
  `explorationOptionEpsilon` and `optionTemperature`. Greedy evaluation
  selects the argmax option and applies the gated correction for it.
- Training uses the complete behavior log-probability (option + role +
  destination), PPO clipping (0.15), entropy regularization beta=0.05, KL
  anchoring to the initial checkpoint (role, destination, option), an option
  load-balancing penalty, and stratified minibatches over 8 observation-only
  state clusters (health ratio, nearest-enemy distance, enemy count, cover
  exposure, escape/movement viability, recent damage taken). Map/face IDs are
  not cluster or model inputs. Per-cluster option trials/usage and option
  mutual information are written to the training summary and evaluation
  coverage report. Reward, action masks, and safety validation are unchanged.
