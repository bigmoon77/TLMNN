# 作戦指揮AI 基本設計 v1（2026-12-20）

## 境界
Commander（将来NN／当面ルール・デバッグコマンド）→ Command v1 → CommanderController（所有権・期限・状態）→ WALK_TARGET橋渡し → 既存TLM Brain／Navigation／攻撃AI。
指揮命令の真実はController側に持ち、WALK_TARGETは共有インターフェースとしてのみ使う。

## Command v1
- schemaVersion=1、commandId、maidUuid（宛先解決専用）、type=MOVE/HOLD/CLEAR
- MOVE: destination（発行時点で絶対座標へ固定）、targetMode=FIXED/FOLLOW、followTargetUuid（FOLLOW時のみ、モデル外解決）
- issuedTick、expiresTick、speedModifier、closeEnoughDist
- 相対座標は発行側で絶対化する。FIXEDは再計算しない。FOLLOWは毎tick対象現在位置へ再解決する。
- 新命令は同一メイドの旧命令を置換。期限切れ・CLEAR・死亡・退出で解除。

## 所有権
Controllerが最後に書いたWalkTargetの目標座標を保持する。解除時は現在のWALK_TARGETがその値と一致する場合だけ消す。既存AIが上書きしていたら触らない（割り込みとして状態に記録）。
HOLDは所有分を消してNavigation停止。ただし既存AIが後から書く分は止めない（生存判断優先）。

## 状態
ACCEPTED / EXECUTING / COMPLETED（到達）/ EXPIRED / CLEARED / INTERRUPTED（既存AI上書き検出）/ TARGET_LOST / MAID_UNAVAILABLE。
実行率指標は受理・実行・完了・中断理由を分けて数える土台とする。

## Phase 0
NNなし。デバッグコマンド `/maidmind commander move <dx> <dy> <dz> [durationTicks]`（最寄りメイド、相対指定）、`hold`、`clear`、`status` で実機確認する。
合格条件: MOVEで移動、HOLDで停止、CLEAR／期限切れで解除、既存戦闘AIが壊れない、競合が状態として見える。


## Phase 0 server verification (2026-12-20, MSI dedicated server)

- Environment: portable Temurin JDK 17 at `C:\code\jdk17`, tree
  `C:\code\TLMNN-commander`, ForgeGradle `runServer` (no client needed).
- Server properties must keep `spawn-animals=true`: EntityMaid extends
  TamableAnimal, and vanilla `shouldDiscardEntity` discards Animal
  entities when animal spawning is off. This was the root cause of maids
  vanishing immediately after summon; difficulty was not the cause.
- Debug `spawn` subcommand creates a maid with a fixed owner UUID, home
  mode on, persistence required, and registers MaidWorldData info.
- MOVE initially reached INTERRUPTED because existing TLM behaviours
  overwrite WALK_TARGET. Fix: record interruption count, reassert the
  order, and drive `getNavigation().moveTo` directly when navigation is
  done. After that MOVE completed at the destination
  (dist 1.25 at completion), and HOLD / CLEAR / expiry (40-tick MOVE ->
  EXPIRED) all transitioned as designed.
- After completion the maid returns toward her schedule/home position;
  that is existing TLM behaviour, not commander interference.
- Not yet verified: combat interruption behaviour with a real hostile,
  FOLLOW mode, multiple maids under simultaneous orders, client visuals.

## Phase 1/2 progress (2026-12-20, MSI dedicated server)

- Multi-maid simultaneous orders verified with 3 maids.
- RuleCommander (teacher): 40-tick decisions, engage ring around nearest
  hostile, retreat below 35% health, rally formation otherwise. Debug
  toggle `/maidmind commander auto on|off`. Verified against 2 zombies:
  all maids received engage MOVE orders, interruptions recorded.
- Trajectory JSONL written to `run/commander_trajectory.jsonl`
  (20 decisions captured; sample kept in tools/commander/).
- Trajectory records now carry top-level `schemaVersion=2`. Judgment
  materials (mask/candidates/enemyFeatures) use game terms: 物陰 (cover),
  見通し (line of sight), 見られ度 (exposure). Ranged 見られ度
  (`rangedExposure`) counts only ranged enemies; `meleeThreat` is the
  nearest melee enemy distance (-1 if none). Candidates record both the
  shortest path and a minimum-見られ度 path (`hiddenPathTime`,
  `hiddenPathExposure`, `hiddenMaxExposedRun`). Candidates also record
  per-cell 逃げ道 features (`escapeExists`, `escapeTime`, `escapeExposure`
  via one multi-source hidden-path Dijkstra from zero-exposure cells, and
  `exits` walkable orthogonal neighbours). See `docs/architecture.md`.
- Imitation prototype `tools/commander/imitation_prototype.py`: numpy MLP
  learns role (99.5% held-out) and destination offset (mean error
  2.2 blocks, p95 7.4) from synthetic teacher data replicating the rule
  commander. Destination regression is the weak point, mainly the
  retreat discontinuity; a pointer/offset-structured head is the next
  design step before wiring NN output into the game.

## Neural commander + PPO prototype (2026-12-20)

- Role-gated destination heads (one per role) cut imitation destination
  error to mean 0.84 blocks / p95 2.0, role accuracy 99.6% held-out.
- NeuralCommander.java loads exported weights
  (`run/commander_weights.json`, hidden 128) and issues orders through
  the same contract; `/maidmind commander auto nn` verified live on the
  MSI server with 3 maids (orders EXECUTING, interruptions recorded).
- `tools/commander/ppo_prototype.py`: numpy PPO/GAE (gamma 0.99,
  lambda 0.95, clip 0.2, Huber value loss) on a synthetic engage-ring
  environment; episodic reward improved -42.3 -> -18.5 over 40
  iterations. This is the fine-tuning path after imitation, not yet
  wired to the game.
- ATTACK order added: sets TLM attack task + ATTACK_TARGET memory +
  navigation to target; rule commander engage now issues ATTACK.
  Verified orders EXECUTING and MaidTask=touhou_little_maid:attack on
  the MSI server. Actual damage to zombies was not confirmed in this
  session (entities wander/teleport via schedule, zombie health stayed
  20); combat effectiveness remains to verify with a contained arena.

## NN commander v2 (2026-12-21, MSI dedicated server)

- `CommanderNn2Features` (schema `commander_nn2_v1`, 22 clamped 0-1 values)
  shares one fixed judgment-material feature vector between trajectory
  recording and `NeuralCommander2` inference: per-maid health ratio, mask
  bits, current-cell rangedExposure/meleeThreat, best candidate aggregates
  (min exposure, max escape, allyLineDistance), enemy summary (count,
  nearest distance, ranged present, normal/beam weaponClassDamage), and team
  summary. Existing arena trajectory materials were exported by
  `tools/commander/export_dataset.py`.
- Dataset: 6551 arena maid decisions from 4244 trajectory rows (7549 rows
  without judgment materials skipped); roles present were engage 3767,
  engage-ranged 1895, rally 845, retreat 44 (defend/guard/heal absent from
  teacher data).
- `tools/commander/train_nn2.py` trained a 128-hidden tanh numpy MLP with a
  role classification head and role-gated destination heads: held-out role
  accuracy 98.85% (9 retreat samples 88.9%, rally 100%); destination offset
  mean error 5.0 blocks / p95 16.6 blocks on 557 held-out destination
  samples. Weights are in `run/commander_weights2.json` and
  `tools/commander/commander_weights2.json`.
- `NeuralCommander2` + `/maidmind commander auto nn2` issue real ATTACK /
  MOVE / DEFEND / GUARD / HEAL orders through the existing commander
  contract, enforce masks with next-best/rally fallback, and run as scoped
  instances for active arenas (arena save restores `commanderType`).
- Live verify: arena row + auto nn2 for ~2 minutes completed 18 episodes
  (all damage>0), 11 wins / 7 losses = 61.1% win rate. The only cycling
  arenas in the window were tm11 (11 wins), tm26a (6 losses), tm26c (1
  loss); tm18/tm26b did not finish an episode in the window. Baseline
  comparison: rule commander previous session snapshot was 23/23 wins
  (100%), and the historical episode log before this run was 118/151
  (78.1%). Main limitations: destination targets miss the target direction
  input (they are not in the requested feature list), and TF arena guns do
  not set the bow-only `mask.ranged` bit, so many predicted engage-ranged
  roles fall back (often to rally/melee), reducing ranged uptime and causing
  stalls/retreat deaths.


## NN commander v2 fixes (2026-12-21)

- Ranged action mask now includes usable ResurrectTF firearms and the
  configured arena arm weapon (with usable ammo) in addition to bow/crossbow
  plus arrows; visibility of a live enemy is still required.
- Feature schema upgraded to `commander_nn2_v2` (82 clamped 0-1 values):
  the original 22 judgment-material values plus maid HP abs/armor/toughness,
  held weapon category and damage class one-hot, shield/bandage/food/beam and
  normal ammo counts, nine status-effect presence+duration buckets, movement
  state, current order role+remaining ticks, time since damage, nearest ally
  distance and ally/enemy alive counts, targeted-by-enemy count, height
  differences, and target relative vector/distance (destination direction).
  No heal-item or attack cooldown features.
- Fresh rule-commander arena-row collection (500 decisions, 1446 samples,
  roles engage-ranged 884 / retreat 56 / rally 506) exported and retrained.
  Held-out role accuracy 100% (289 samples); held-out destination error mean
  7.40 blocks / p95 14.85 blocks (oracle and predicted role heads identical).
- Live arena-row `auto nn2` ~3 minutes: 69 completed episodes, 69 wins / 0
  losses (100%), all with damage > 0; per-arena wins tm11 21, tm18 17,
  tm26a 16, tm26c 13, tm26b 2. Rule baseline fresh collection was 94/94
  wins; the previous NN2 v1 run was 11/18 (61.1%).


## Squad slot feature and movement-only arenas (2026-12-21)

- NN2 feature schema upgraded to `commander_nn2_v3` (85 clamped 0-1 values):
  indices 82-84 append the UUID-sorted squad slot index / squad size and the
  sine/cosine of the rule teacher's `2*pi*slot/squadSize` ring angle. Legacy
  v2 trajectory rows (82 values) are migrated by the exporter.
- Re-exported the existing combat trajectory (1446 samples) and retrained with
  the same MLP/split/seed: held-out role accuracy 100%, destination error
  mean 2.25 blocks / p95 4.27 blocks (previously 7.40 / 14.85).
- Movement-only arenas: `/maidmind commander arena move [terrain]` and
  `... move row` for flat, cover, steps, natural, nether, end. Each episode has
  3 sequential random MOVE destinations per maid with arrival time, stuck
  sampling, falls/damage tracking, per-terrain stats in
  `run/commander_move_stats.json`, persistence/restore, and trajectory records
  carrying the 85-value NN2 features plus destination.

## Higher decision rate and history features (2026-12-21)

- `NeuralCommander2` now supports configurable decision intervals and weights
  files: `/maidmind commander auto nn2 [decisionTicks] [weightsFile]` (defaults
  40 ticks and `commander_weights2.json`). Arena persistence stores
  `nn2DecisionTicks` and `nn2WeightsFile` alongside `commanderType`. Legacy v3
  85-feature weights and the new v4 101-feature weights are both loadable, and
  the model supports one or more hidden layers.
- Keep-if-same order handling: at higher decision rates an unchanged NN2 order
  (same type, role, target, hold-fire state and destination within 2 blocks)
  keeps the live order and extends only its expiry, so execution is not reset
  every decision.
- Schema `commander_nn2_v4` appends 16 previous-decision values to the v3
  block: previous role one-hot (8), ticks since role change, previous
  destination offset (2), HP delta, damage dealt, damage taken, enemy count
  delta, and previous target distance. `CommanderNn2History` feeds live Java
  inference and `RuleCommander` trajectory snapshots; `export_dataset.py`
  reconstructs the block per maid in decision order. The v4 weights use hidden
  layers 512x512 (`commander_weights2_v4.json`, 6,827,769 bytes).
- C2 follow-up (2026-12-21): commander-layer stall breaker added for combat
  arenas (per-arena last damage-dealt tick / episode start; 400 ticks without
  damage forces one `engage-ranged` or `engage` reposition with line-of-sight
  reachable non-edge destination, another 400 ticks marks the episode
  `stalemate` separately from win/loss and resets; stats count `stallBreaks`
  and `episodeStalemates`). v4 retrained with 30% history-block dropout
  (`commander_weights2_v4_dropout.json`) keeping all 101 features.
- Five-hidden-layer follow-up (2026-12-21): the same v4 101-feature dataset and
  30% history dropout trained with 512x5 collapsed to one role at the standard
  settings (held-out destination error 18.07 blocks), so the 256x5 fallback was
  trained; it reached 100% held-out role accuracy and 3.50/7.37-block
  destination error (mean/p95), better than the 512x2 variants, in
  `commander_weights2_v4_256x5.json` (6,083,503 bytes). At 10-tick decisions
  with the stall breaker over 33 arenas for 8 minutes it completed 1,679
  episodes, won 93.21%, lost 114, had 558 maid deaths, 35 stall breaks, 0
  stalemates, 33/33 arenas completing, and 0.79 ms average per maid decision.
- 8-minute 33-arena row measurements (new targeting conditions): baseline NN2
  40-tick v3 was 95.10% wins / 1,386 episodes / 350 maid deaths; variant A
  (v3 weights at 10 ticks with keep-if-same) was 94.99% / 1,517 / 417; variant
  B (v4 512x512 at 40 ticks) was 92.49% / 706 / 194; variant C (v4 512x512 at
  10 ticks) was 97.72% / 527 / 53 with many long unfinished/stalled episodes
  and fewer completed arenas, so its higher win rate is not directly
  comparable as throughput. Inference averaged 0.05 ms (A), 0.94 ms (B), and
  1.06 ms (C) per maid decision in Java.
