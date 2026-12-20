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
- Imitation prototype `tools/commander/imitation_prototype.py`: numpy MLP
  learns role (99.5% held-out) and destination offset (mean error
  2.2 blocks, p95 7.4) from synthetic teacher data replicating the rule
  commander. Destination regression is the weak point, mainly the
  retreat discontinuity; a pointer/offset-structured head is the next
  design step before wiring NN output into the game.
