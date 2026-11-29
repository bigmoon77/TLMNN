# MaidMind dataset tools

## Convert a world replay file into a training dataset

Python 3.10+ and NumPy are required.

```powershell
python -m pip install -r tools/requirements.txt
python tools/dataset/prepare_dataset.py --input "run/saves/New World/maidmind/combat_experience.jsonl"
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
