# 遮蔽境界セル細分化 + PPOエントロピー項 事前登録

- 日付: 2027-01-02（閉ループ評価データを見る前に作成）
- 作業ツリー: `C:\code\TLMNN-par-a`、ブランチ `exp/cell-refine`（`exp/ac-compare` から分岐）
- 制御/対照: 候補A重み `run/commander_weights2.json`（SHA256
  `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`、変更しない）。
  同一セッションで `cell_refine_control.json` として再測定する。細分化OFFの
  従来挙動と等価（`adaptive_cell_refinement` 未指定 = false）。
- 参照（別セッションの既存成果）: `docs/commander-inference-ac-compare-report.md`。
  A/Cの細分化OFF結果は前回同一プロトコルの別セッション値として補足比較に使う。
  今回のゲート判定と単体寄与の主比較は同一セッションの対照とON条件で行う。

## 実装1: 遮蔽境界のセル細分化（`adaptive_cell_refinement`）

既存のNN2移動先候補セル（3ブロック格子の現在セル + 8方向半径9ブロックの
最近傍歩行可能セル、最大9候補）を最小変更で拡張する。

- 各候補セルについて、8近傍の粗セルの `rangedExposure` または `exposure`
  との差の最大値が 0.01 以上なら「遮蔽境界セル」と判定する。
- 遮蔽境界セルだけをセル内3×3（1ブロック間隔、中心以外の8点）に細分化し、
  歩行可能かつ親セル到達可能な細セルを候補へ追加する。各細セルの
  `exposure` / `rangedExposure` / `meleeThreat` / `distEnemy` / `losToTarget` /
  `approachRisk` / `lethalRisk` はその実座標で再計算する。経路・逃走・射線距離は
  親粗セルのグラフ値を用いる。
- 平坦・遮蔽一様な領域の粗候補は変更しない。
- 候補総数の上限は25（粗9 + 細分化最大16）。上限到達時は決定的な順序で打ち切る。
- 候補数の増加は実行時の候補数カウンタ（粗候補数・細候補数・平均候補数）で
  記録し、レポートに従来比を記載する。
- 重みファイルの任意ブール `adaptive_cell_refinement` でON/OFFを切り替える。
  未指定/OFFでは従来と完全に同一の候補列・特徴量になることをテストで確認する。
- 観測ベクトル長・特徴スキーマは変更しない（v7の117入力のまま）。したがって
  A/C重みは無変換で読み込める。

## 実装2: PPOエントロピー項と勾配符号修正

desktop側 `origin/experiment/ppo-retry` の差分を取り込み、
`tools/commander/train_ppo_nn2.py` に以下を移植する。

- role log-probability の勾配符号修正 `d log p_a / d logit = (onehot(a) - p) / T`。
- SAC-style エントロピー項 `--entropy-coef`（既定0、0 / 0.05 / 0.10 を設定可能）。
- 併せて同ブランチの学習整合修正（`zero_history_inputs` の履歴ゼロ化、
  `stall_break_engage` 等の推論フラグと `weapon_availability_mask_mode` /
  `adaptive_cell_refinement` の出力重みへの引き継ぎ、stall engage bonus）を移植する。
- 単体テストで正の advantage が選択role確率を増やすこと、エントロピー項が
  エントロピーを増やすことを確認する。

## 評価プロトコル（固定）

- 専用サーバ、ワールド `run/stage01_world`、新規z領域（ベース455000、1phaseごとに+1000）、
  `arena row tier1`（33面）、各面15完了エピソード（1条件495）、各面最初の15を解析。
- greedy、40tick判断、2000tick上限、stalemate/上限超過は敗北扱い、
  `commander_stall_breaker_enabled=true`（評価後に復元）。
- 条件と順序: `control`（候補A、細分化OFF）→ `a_s1` `a_s2` `a_s3`（Arm A +
  `adaptive_cell_refinement=true`）→ `c_s1` `c_s2` `c_s3`（Arm C +
  `adaptive_cell_refinement=true`）。各条件の重みは `run/ac_*.json` のコピーで、
  `adaptive_cell_refinement` と `policy_data_log` パスだけを変更する。
- PPO学習: まず学習なしで上記を評価する。学習なしでゲート合格なら学習しない。
  不合格でも総時間4時間の制約内で学習・再評価の時間が確保できる場合のみ、
  A/C重みを初期値として `--entropy-coef 0.05` 固定でPPO微調整を試す
  （β=0.05を事前登録値とする。学習を実施した場合は初期値・beta・seed・
  評価条件をレポートに明記する）。時間不足なら学習なし結果のみで終了する。
- 総時間・停止条件: 作業開始から4時間（2027-01-02 23:45頃）を上限とする。
  評価ドライバの締切を過ぎた残りphaseは「未評価」とし、部分的なseedは
  比較・ゲート判定に使わない。主7 phase完了時点で残り時間が45分未満なら
  追加OFF再測定は実施せず、既存の別セッションOFF結果を補足参照する。

## ゲート（各seedで全項目、3 seedすべて満たすこと）

対照を同一セッションの `control` とする。

1. 通常29面マクロ勝率 >= 対照 通常29面 - 1.0 pt。
2. `ftake2` 勝数 >= 1/15（0勝でない）。
3. `engage_melee` のrole-interval share <= 対照 + 3.0 pt。
4. 全495エピソード完了（quota到達）。死亡数は記録し、対照から極端な悪化がないか
   併記する（採用ゲートは上記1-4、全seedで判定）。
5. いずれかのseedが項目を満たさない条件は不採用。事後的な強度調整・seed差し替えは
   しない。細分化単体の寄与は同一セッション対照（A系は候補A=細分化OFF）および
   別セッションのA/C OFF結果から記述する。

## 記録成果物

- 結果JSON: `docs/cell-refine-results.json`（または
  `C:\AIWorkspace\cell_refine_arena_result.json` と要約JSON）。
- 面別の勝率、死亡率（deaths/maid-episodes）、エピソード死亡率、全滅／stalemate／
  勝利時死亡の要因、平均tick、与ダメージ／被ダメージ、kill数を全条件・全seedで記録。
  特に `t_s_fwada`、`t_s_f1`、`t_s_ftake2` の変化を明記する。
- レポート: `docs/cell-refine-report.md`。
- 評価後に対照・A/Cの設定を復元し、Javaプロセスを残さず、候補A重みSHA256を再確認する。
