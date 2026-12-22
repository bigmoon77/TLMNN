# Combat reward configuration

MaidMind exposes combat reward magnitudes through the Forge server configuration.

After starting a world once, edit:

`<world>/serverconfig/maidmind-server.toml`

The configuration is generated automatically from `MaidMindConfig`. Changes take effect after the server configuration is reloaded or the world/server is restarted. Existing accumulated experience is not rewritten when reward values change.

## Parameters

| Key | Default | Meaning |
| --- | ---: | --- |
| `reward_damage_dealt_weight` | `1.0` | Multiplier per point of damage dealt by a maid |
| `reward_damage_received_weight` | `-1.0` | Multiplier per point of damage received |
| `reward_defeat_bonus` | `5.0` | Bonus for defeating a living entity |
| `reward_death_penalty` | `-10.0` | Reward added when a maid dies; negative values are penalties |
| `reward_survival_per_second` | `0.01` | Reward added for each second the maid stays alive |
| `reward_owner_distance_start` | `8.0` | Owner distance in blocks where the per-second follow penalty begins |
| `reward_owner_distance_weight` | `0.05` | Base weight for the exponential owner-distance penalty |
| `reward_owner_distance_exponent` | `0.2` | Exponential growth rate per block beyond the threshold |
| `reward_owner_distance_max_per_second` | `2.0` | Maximum owner-distance penalty magnitude per second |
| `reward_arrow_consumed_penalty` | `-0.05` | Reward adjustment per arrow consumed during a combat sequence |
| `reward_firework_consumed_penalty` | `-0.10` | Reward adjustment per firework rocket consumed during a combat sequence |
| `reward_move_action_penalty` | `-0.005` | Reward adjustment per explicit `MOVE_TO_CELL` action in a completed combat sequence |
| `reward_no_attack_with_hostile_penalty` | `-0.25` | Reward adjustment when a sequence ends without `ATTACK_TARGET` while a hostile is observed |
| `reward_move_min_progress_per_second` | `0.25` | Minimum reduction in horizontal waypoint distance per second before a stalled-movement penalty applies |
| `reward_move_no_progress_penalty_per_second` | `-0.05` | Reward adjustment per second when an active `MOVE_TO_CELL` action makes insufficient progress |
| `reward_move_recovery_bonus` | `0.05` | Bonus when a maid reaches a safe detour after a stalled waypoint is detected |
| `reward_shield_block_bonus` | `1.0` | Bonus for each successful shield block |
| `reward_shield_blocked_damage_weight` | `0.1` | Additional reward multiplier per point of damage prevented by a shield |
| `reward_shield_durability_penalty` | `-0.02` | Reward adjustment per shield durability point consumed by a successful block |
| `reward_formation_owner_target_distance` | `6.0` | Owner distance in blocks treated as the formation target |
| `reward_formation_owner_weight` | `0.05` | Owner-follow reward per block of progress |
| `reward_formation_owner_max_abs` | `0.5` | Absolute cap for owner-follow reward per completed sequence |
| `reward_formation_ally_target_distance` | `4.0` | Nearest allied-maid distance in blocks treated as the cohesion target |
| `reward_formation_ally_weight` | `0.025` | Ally-cohesion reward per block of progress |
| `reward_formation_ally_max_abs` | `0.25` | Absolute cap for ally-cohesion reward per completed sequence |

Formation rewards are only calculated when no hostile entity is visible in either the previous or current observation. The owner and ally components are independently clamped, then added together.

## Notes

- Defaults preserve the reward values used before these settings were exposed.
- Forge validates values against the ranges documented in the generated TOML comments.
- Reward values are read when each reward is recorded. A config reload therefore affects subsequent reward events; already accumulated rewards keep their original values.
- Ammunition costs are calculated from the net decrease in the maid inventory between sequence start and completion. Pickups that offset consumption reduce the measured net cost.
- Movement cost is applied once per explicit `MOVE_TO_CELL` token when a sequence completes. The default `-0.005` is intentionally small and configurable. Movement performed internally by `ATTACK_TARGET` to approach an enemy is excluded so necessary pursuit is not discouraged.
- If the starting observation contains a hostile and the completed sequence contains no `ATTACK_TARGET` token, the configured no-attack penalty (default `-0.25`) is added. In addition, policy generation masks `WAIT` and `END_SEQUENCE` as the first token while a valid hostile target exists; the first action must be an available attack, movement, or valid shield action. REINFORCE uses the same mask and excludes legacy hostile-context samples beginning with either no-op token. Sequences that include an attack token are evaluated by actual damage, defeat, survival, and other existing reward events.
- While `MOVE_TO_CELL` is active, horizontal distance to its waypoint is sampled every 20 ticks. If the distance decreases by less than `reward_move_min_progress_per_second` (default `0.25` blocks), `reward_move_no_progress_penalty_per_second` (default `-0.05`) is added. This detects blocked movement such as repeatedly jumping into a wall. The executor then tries up to three safe adjacent standable detours from the captured terrain grid, avoiding cells already attempted for that waypoint. Reaching a detour adds `reward_move_recovery_bonus` (default `0.05`) and retries the original waypoint. If no safe detour is available or the recovery budget is exhausted, the waypoint is skipped so the rest of the sequence can continue. The next inference observes the updated position and terrain; recent-sequence working memory carries the previous action summary and bounded reward, including the penalty and recovery bonus. No teleport or vanilla pathfinder is used.
- Arrow and firework counts are recorded separately. The current ranged executor fires arrows; crossbow firework-rocket firing is not implemented yet.
- Successful shield blocks are recorded from Forge ShieldBlockEvent. Raising or holding a shield earns no block reward; durability cost is applied only when the event reports that the shield takes damage.
- Item-pickup rewards are not part of this configuration because item-pickup reward logic has not been implemented.


## Owner-distance penalty

Once per second during an active policy sequence, a living maid receives an owner-distance penalty when its owner is alive and in the same dimension. The penalty is applied only when no hostile entity is within the 64-block combat-perception radius.

For distance (d), threshold (d_0), weight (w), exponent (k), and maximum (m):

`penalty = min(m, w * (exp(k * max(0, d - d0)) - 1))`

The penalty is subtracted from the active sequence reward. The exponent argument is numerically bounded before evaluation, and the result is capped per second. No penalty is accumulated while the owner is absent, dead, in another dimension, or while nearby-hostile pursuit is possible. Idle time is ignored by the existing sequence reward-window lifecycle.

The default threshold is 8 blocks. The default weight, exponent, and cap are deliberately exposed as server settings so the strength can be tuned from recorded sequence rewards without changing the observation schema.

During active NN sequences, TLM owner-follow teleport is suppressed. Movement and attack-approach timeouts cancel the sequence without teleporting the maid to the owner; this prevents teleport recovery from concealing movement failures.

## Arena RL reward v1

Arena episodes and RL trajectory rows additionally record reward v1 (`CommanderRewardV1`, fields `rewardV1` / `rewardV1Components`) alongside the legacy reward v0 fields:

| Event | Reward v1 |
| --- | ---: |
| Win | `+15` |
| Loss | `-8` |
| Timeout / stalemate | `-5` |
| Damage dealt | `+8 * clamp01(damageDealt / enemyMaxHealthTotal)` |
| Enemy kill bonus | `+2` per defeated enemy |
| Damage taken | `-3 * clamp01(damageTaken / maidMaxHealthTotal)` |
| Maid death | `-3` each |
| Time | `-0.002` per tick, waived on ticks where enemy HP decreased |
| Stagnation | `-0.1` per completed 100-tick window with enemies alive and no damage dealt |
| Bandage / golden apple | `-0.02` each |
| Role | `0` |

The PPO trainer (`tools/commander/train_ppo_nn2.py`) uses reward v1 when the fields are present, clips the PPO surrogate at `0.15`, and optionally applies a decaying KL penalty toward a fixed `--bc-checkpoint`.
