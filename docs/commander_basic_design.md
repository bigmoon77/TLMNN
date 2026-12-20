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
