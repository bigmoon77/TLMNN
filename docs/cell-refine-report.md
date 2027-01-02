# 物陰境界セル細分化 + PPOエントロピー項 実施レポート

- 日付: 2027-01-02
- 作業ツリー: `C:\code\TLMNN-par-a`、ブランチ `exp/cell-refine`（`exp/ac-compare` から分岐）
- 事前登録: `docs/cell-refine-preregistration.md`（評価データ取得前にコミット `22453b0`）
- 対照: 候補A重み `run/commander_weights2.json`、SHA256
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`
  （作業前後で一致、未変更）
- 結果JSON: `docs/cell-refine-results.json`

## 1. 実装内容

### 1.1 物陰境界の候補セル細分化（`adaptive_cell_refinement`）

既存のNN2観測用候補セル（粗い3ブロック格子の現在セル + 8方向半径9の最近傍歩行可能セル、
最大9候補）を最小変更で拡張した。

- 各粗候補セルについて、周囲8近傍の粗セルとの `rangedExposure` または `exposure` の差が
  0.01以上なら物陰境界セルと判定する（`AdaptiveCellRefinement.exposureDiffers`）。
- 物陰境界セルだけをセル内3×3（中心を除く1ブロック間隔の8点）へ細分化し、
  その座標で歩行可否・`exposure`・`rangedExposure`・`meleeThreat`・`distEnemy`・
  `losToTarget`・`approachRisk`・`lethalRisk` を再計算して候補に追加する。
  経路・逃走・味方射線距離は親粗セルのグラフ値を使う。
- 平地・物陰が一様な粗セルは細分化しない。
- 候補総数の上限は25（粗9 + 細分化最大16）。上限で決定的順序により打ち切る。
- 重みJSONの任意ブール `adaptive_cell_refinement` でON/OFFを切り替える。
  未指定/falseは従来の候補列・特徴量と同一。観測ベクトル長とv7スキーマ（117入力）は
  変更しないため、候補A/A/Cの既存重みを無変換で読み込める（サーバログで
  `schema=commander_nn2_v5` / `commander_nn2_v7` の読み込みを確認）。
- 候補数はNN2の終了時タイミングログへ累積値と1判断あたり平均を出力する
  （`candidates=[calls=... coarseAvg=... finalAvg=... maxPerCall=...]`）。
- 変更ファイル: `CommanderFeatures.java`, `NeuralCommander2.java`,
  新規 `AdaptiveCellRefinement.java`、`docs/architecture.md`,
  `docs/commander_commands.md`。
- テスト: 新規 `AdaptiveCellRefinementSelfTest.java` を実行し `OK`。
  OFFで追加候補0・一様セルで追加0・境界セルで8点追加・上限25・重複なし・
  閾値判定を確認。`py -m unittest discover -s tools/commander -p "test_*.py"`
  は41テストOK。`gradlew build --offline` も成功した。

### 1.2 PPOエントロピー項と勾配符号修正

desktop側 `origin/experiment/ppo-retry` をフェッチして差分を確認し、
`tools/commander/train_ppo_nn2.py` とテストへ以下を移植した。

- role log-probability の勾配符号修正
  `d log p_a / d logit = (onehot(a) - p) / T`。
- SAC-style エントロピー項 `--entropy-coef`（既定0、0 / 0.05 / 0.10 を指定可能）。
  `entropy_role_mean` と設定値を学習サマリへ記録する。
- 同ブランチの整合修正: `zero_history_inputs` の履歴ブロックゼロ化、
  `stall_break_engage.engage_logit_bonus` の推論時整合、
  推論フラグの出力重みへの引き継ぎ。本ブランチのフラグ
  `weapon_availability_mask` / `weapon_availability_mask_mode` /
  `adaptive_cell_refinement` も引き継ぐよう `INFERENCE_FLAG_KEYS` を拡張した。
- テスト: `test_policy_gradient_direction_and_entropy_bonus` ほか5テストを含む
  41テストOK（正のadvantageで選択role確率が増加、βのみでエントロピー増加を確認）。
- PPO微調整は実施しなかった。事前登録どおり学習なし評価を先行し、A条件が
  3 seedすべてゲート合格したこと、C条件も学習・再評価を3 seed分実施するには
  残り時間が不足したため。β=0.05はCLIで指定可能な状態で用意済み。

## 2. 評価実行

- 2027-01-02 19:47-22:12、専用サーバ、ワールド `run/stage01_world`、
  z=455000-461000（1 phaseごと+1000）、`arena row tier1`（33面）、
  各面15完了エピソード（各条件495/495）、greedy、40tick判断、2000tick上限、
  `commander_stall_breaker_enabled=true`。
- 条件順: `control`（候補A、細分化OFF）→ `a_s1..s3`（Arm A + 細分化ON）→
  `c_s1..c_s3`（Arm C + 細分化ON）。全7 phaseがquota到達。
- 評価後、`commander_stall_breaker_enabled=false` と `level-name=world` を復元。
  Javaプロセスは残っていない。
- 補足: 同一セッションの細分化OFF A/C再測定は、総時間4時間の制約と
  主7 phase完了後の残り時間を考慮して実施しなかった。前回A/C比較セッション
  （`docs/commander-inference-ac-compare-report.md`）の細分化OFF値は
  別セッション参考値として後述する。

## 3. 候補数増加（レポート要件）

NN2候補数は、細分化OFFの対照では1判断あたり平均8.28候補（最大9）、
細分化ONのA/C各phaseでは粗候補平均8.54-8.63に細候補が平均12.3-12.6点追加され、
最終平均20.93-21.15候補、最大25候補/判断（事前登録の上限）だった。
従来比は約2.53-2.55倍（+12.3前後/判断、+152-155%）、上限25で頭打ち。

| Phase | 細分化 | 判断数 | 粗候補平均 | 最終候補平均 | 追加/判断 | 最大/判断 |
|---|---|---:|---:|---:|---:|---:|
| control | OFF | 55686 | 8.280 | 8.280 | 0.000 | 9 |
| a_s1 | ON | 53835 | 8.599 | 21.154 | 12.555 | 25 |
| a_s2 | ON | 49963 | 8.564 | 21.079 | 12.515 | 25 |
| a_s3 | ON | 47410 | 8.630 | 20.921 | 12.291 | 25 |
| c_s1 | ON | 45908 | 8.623 | 21.115 | 12.492 | 25 |
| c_s2 | ON | 51943 | 8.545 | 21.069 | 12.524 | 25 |
| c_s3 | ON | 52129 | 8.606 | 20.933 | 12.326 | 25 |

## 4. 閉ループ結果（固定条件tier-1、各面最初の15）

ゲート閾値: 通常29面 >= 対照 78.39 - 1.0 = 77.39%、ftake2 >= 1/15、
engage_melee <= 対照 0.64 + 3.0 = 3.64%、495/495完了。各seedで全項目、
3 seedすべて満たす条件のみ採用。

| 条件 | 通常29面 | 対照差(pt) | ftake2 | engage_melee% | engage差(pt) | retreat% | 死亡 | 死亡/ep | 495完了 | ゲート |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| control (A, OFF) | 78.39 ±0.69 | - | 0/15 | 0.64 | - | 28.90 | 485 | 0.980 | 495/495 | - |
| a_s1 (ON) | 80.69 ±0.71 | +2.30 | 2/15 | 0.25 | -0.39 | 24.00 | 471 | 0.952 | 495/495 | PASS |
| a_s2 (ON) | 80.00 ±0.72 | +1.61 | 5/15 | 0.58 | -0.07 | 24.53 | 481 | 0.972 | 495/495 | PASS |
| a_s3 (ON) | 80.92 ±0.76 | +2.53 | 7/15 | 0.54 | -0.11 | 24.33 | 471 | 0.952 | 495/495 | PASS |
| c_s1 (ON) | 82.30 ±0.70 | +3.91 | 8/15 | 2.09 | +1.45 | 22.74 | 475 | 0.960 | 495/495 | PASS |
| c_s2 (ON) | 78.85 ±0.62 | +0.46 | **0/15** | 0.26 | -0.38 | 25.35 | 486 | 0.982 | 495/495 | **FAIL (ftake2)** |
| c_s3 (ON) | 80.00 ±0.77 | +1.61 | 5/15 | 0.52 | -0.12 | 25.44 | 466 | 0.941 | 495/495 | PASS |

全条件で許容範囲を確認したゲート項目は、A 3 seedすべてで
`normal29 >= 77.39`、`ftake2 >= 1/15`、`engage_melee <= 3.64`、`495/495`。
Cは c_s2 が ftake2 0/15 のため条件不採用。

補足指標（条件平均）:

| 条件群 | 通常29面 | 全33面 | tank4 | engage_ranged% | 後退% | 死亡/ep | 平均tick | 与ダメージ/ep | 被ダメージ/ep | kill/ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 78.39 | 68.89 | 0.00 | 49.70 | 28.90 | 0.980 | 332.3 | 369.3 | 101.9 | 1.43 |
| A (ON 3seed平均) | 80.54 | 70.77 | 0.00 | 54.16 | 24.29 | 0.959 | 306.6 | 379.5 | 105.7 | 1.45 |
| C (ON 3seed平均) | 80.38 | 70.64 | 0.00 | 53.84 | 24.51 | 0.961 | 302.1 | 381.6 | 105.9 | 1.45 |

細分化ONのA/Cは対照より通常29面が +1.6〜+3.9pt、ftake2が改善し、
後退は約4-6pt減、平均tickも短縮した。A/Cとも engage_melee は
c_s1の2.09%を除き0.25-0.58%で対照近傍。死亡数はA/Cとも対照-4〜-19
（c_s2は+1）で、全条件で全滅以外の敗北（surviving loss）は0だった。

### 4.1 面別の死亡率・要因（全条件平均およびseed範囲）

要因区分: 敗北は全滅（maidsAlive=0）、stalemate、2000tick超、勝利時死亡に分類。
stalemateと2000tick超は敗北扱い。

| 面 | 条件 | 勝率% | 死亡エピ% | 死亡/ep | 全滅 | stalemate | timeout | 勝利時死亡数 | 勝利時死亡エピ数 | 平均tick |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| t_s_fwada | control | 26.7 | 86.7 | 2.33 | 11 | 0 | 0 | 2 | 2 | 512 |
| t_s_fwada | A (3seed平均) | 40.0 | 93.3 | 2.27 | 9.0 | 0 | 0 | 7.0 | 5.0 | 491 |
| t_s_fwada | C (3seed平均) | 35.6 | 95.6 | 2.36 | 9.7 | 0 | 0 | 6.3 | 4.7 | 601 |
| t_s_f1 | control | 66.7 | 80.0 | 1.67 | 5 | 0 | 0 | 10 | 7 | 466 |
| t_s_f1 | A (3seed平均) | 71.1 | 71.1 | 1.36 | 4.0 | 0.3 | 0 | 7.7 | 6.3 | 449 |
| t_s_f1 | C (3seed平均) | 71.1 | 75.6 | 1.51 | 4.0 | 0.3 | 0 | 10.0 | 7.0 | 423 |
| t_s_ftake2 | control | 0.0 | 86.7 | 1.00 | 0 | 15 | 0 | 0 | 0 | 1673 |
| t_s_ftake2 | A (3seed平均) | 31.1 | 75.6 | 1.27 | 2.0 | 8.0 | 0.3 | 1.7 | 1.7 | 1548 |
| t_s_ftake2 | C (3seed平均) | 28.9 | 80.0 | 1.20 | 1.3 | 8.3 | 1.0 | 2.3 | 2.0 | 1538 |

特記事項:

- `t_s_fwada`: 対照は勝率26.7%・勝利時死亡2。細分化ON Aは勝率40.0%（a_s1で60.0%）へ
  改善し全滅も11→9.0へ減ったが、a_s2/a_s3は死亡エピ100%・全滅11/10で
  seed差が大きい。Cは勝率35.6%で改善したが、高tick化（601）と勝利時死亡6.3が残る。
- `t_s_f1`: A/Cとも勝率71.1%へ改善。Aは死亡エピ80.0→71.1%、死亡/ep1.67→1.36、
  勝利時死亡数10→7.7へ減。Cは死亡エピ75.6%だが勝利時死亡数10.0で対照と同等。
- `t_s_ftake2`: 対照は勝利0・stalemate15/15。細分化ON Aは3 seed合計14勝
  （2/5/7、探査平均4.67/15）、Cは合計13勝（8/0/5、平均4.33/15）で、
  c_s2の0/15がC条件のゲート不合格要因。勝ったエピソードでは平均tickが短く、
  勝利時死亡も発生している。stalemateは対照15→A平均8.0/C平均8.3へ減少。
- `t_s_ftake3` と `t_s_f_sky1..3`、`t_s_ftank`、`t_s_fkinzhal`、`tank1`、`tank2` は
  全条件で勝率0%のままで、主因は全滅（各面15/15、ftank系のみ死亡/ep 2.87-3.00）だった。
  `t_s_f_sky1` の平均tickは対照427→A302/C342へ短縮したが勝率は0のまま。
- 死亡位置の集計では全条件で `ranged` 敵種・可視バケットが大半、`melee` は0。
  死因は勝利時死亡よりも敗北時全滅が中心だが、`t_s_fwada` と `t_s_f1` は
  勝利時死亡も多い。

### 4.2 前回A/C比較（細分化OFF、別セッション）との補足比較

同一プロトコルの前回セッション（`docs/commander-inference-ac-compare-report.md`）は
対照81.15%、ftake2 2/15、A平均80.00%（ftake2平均3.0/15）、C平均80.77%（同5.0/15）
だった。今回の細分化ONは絶対値でA平均80.54%、C平均80.38%、ftake2平均4.67/4.33。
今回の対照自体が78.39%・ftake2 0/15と低かったため、対照比の改善幅は
A OFF -1.15pt→ON +2.15pt（相対+3.3pt）、C OFF -0.38pt→ON +1.99pt（相対+2.4pt）と
大きく見えるが、別セッション間の変動（過去にも対照80.00-81.15%）を含むため
細分化単体の因果効果とは断定できない。同一セッション内で確認できるのは、
対照（候補A、OFF）よりA/C ON条件が3 seed中2-3 seedで勝率・ftake2とも上回ったことである。

## 5. 判定と制約

- **A条件（Arm A + 細分化ON）: 採用ゲート合格。** 3 seedすべてで
  通常29面 >= 対照-1pt、ftake2 >= 1/15、engage_melee <= 対照+3pt、495/495完了。
  通常29面平均80.54%（対照比+2.15pt）、ftake2平均4.67/15、死亡/ep0.959（対照0.980）。
- **C条件（Arm C + 細分化ON）: 不採用。** c_s1/c_s3は合格だが c_s2 が
  ftake2 0/15で不合格。事前登録の「3 seedすべて」を満たさない。事後調整・seed差し替えなし。
- PPO微調整は未実施（学習なしでA合格、時間制約）。エントロピー項と勾配符号修正は
  コード・テストとして利用可能な状態で、βは0/0.05/0.10を設定できる。
- 同一セッションの細分化OFF A/C再評価は未実施。主比較の対照は候補A OFFであり、
  A/Cの細分化単体寄与は別セッション参考値との比較に留まる。
- 候補A重みは未変更（SHA256一致）、mainへのマージなし、既存成果物の削除なし。
- 評価後設定は復元済み、Javaプロセスなし、Web検索/取得は未使用。

## 6. 成果物

- 事前登録: `docs/cell-refine-preregistration.md`
- レポート: `docs/cell-refine-report.md`
- 結果JSON: `docs/cell-refine-results.json`
- コード: `CommanderFeatures.java`, `NeuralCommander2.java`,
  `AdaptiveCellRefinement.java`, `AdaptiveCellRefinementSelfTest.java`,
  `tools/commander/train_ppo_nn2.py`, `tools/commander/test_train_ppo_nn2.py`,
  `docs/architecture.md`, `docs/commander_commands.md`, `tools/README.md`
- ローカル評価物: `C:\AIWorkspace\cell_refine_eval*`,
  `cell_refine_a_s{1..3}_log.jsonl`, `cell_refine_c_s{1..3}_log.jsonl`,
  `cell_refine_eval_analysis.txt`, `cell_refine_summary.py`、
  設定コピー `run/cell_refine_{control,a_s1..3,c_s1..3}.json`
