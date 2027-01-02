# OG-PPO（オプション付きPPO）事前登録

- 日付: 2027-01-02（学習ログ・閉ループ評価データを見る前に作成）
- 作業ツリー: `C:\code\TLMNN-par-a`、ブランチ `exp/ogppo-a`（`exp/cell-refine` から分岐）
- 対象: NN2指揮AI（`NeuralCommander2`、役割ヘッド・移動先ヘッド・オプションヘッドの3系統出力）。
  下位の既存ルールベースAIは変更しない。
- 候補A重み `run/commander_weights2.json` は変更しない
  （SHA256 `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`）。
- 初期方策: `run/cell_refine_a_s1.json`（土台A = engage半減＋可用性マスク改良 + 細分化ON、
  `adaptive_cell_refinement=true`、v7 117入力）。候補A重み本体は上書きしない。
  同一セッション対照は同じ初期方策を学習なしで使う（`run/ogppo_control.json`、ogppo項目なし）。
- v8成果物（`docs/cell-refine-*`、既存の重み・ログ）は上書き・削除しない。
  新規成果物は `run/ogppo_*.json`、`C:\AIWorkspace\ogppo_*`、`docs/ogppo-*` に別名で保存する。

## 実装仕様（評価前に固定）

### オプションヘッドとゼロ初期化補正

- 各判断で K=4 のオプション（立ち回り）を選ぶオプションヘッドを追加する。
  隠れ層 h から `option_logits = h @ Wo + bo`（Wo/bo はゼロ初期化で初期事前分布は一様）。
- 既存の役割ロジット（R=4）と移動先オフセット（R×2）を合わせた D=3R=12 次元の出力に対し、
  選んだオプション k の低ランク補正 `gate * (E[k] @ U)` を加える。
  rank=2、E は 4×2、U は 2×12。ゲート `gate` はゼロ初期化（スカラ）。
  E/U は学習可能だが、`gate=0` のとき補正は数値上完全にゼロで、
  学習前は既存チェックポイントと役割ロジット・移動先平均が同一になる（単体テストで確認）。
- 行動マスク、実行器の安全性検査、stall breaker、報酬（reward V1）は変更しない。
  既存の3ヘッド（役割・移動先平均）と補正のみを学習する。
- 細分化ON（`adaptive_cell_refinement=true`）、`weapon_availability_mask_mode="armed_no_retreat"`、
  `stall_break_engage`（engage_logit_scale=0.5）を維持する。

### 探索と完全な挙動確率

- 学習収集時はオプションを挙動混合
  `q(k|s) = (1-ε_opt) * softmax(option_logits)_k + ε_opt / K`、ε_opt=0.20（0.15〜0.25の範囲）
  からサンプルする。評価時は ε_opt=0 の貪欲（最大オプション）とする。
- 役割は温度 T=1.0 のマスク付きソフトマックスからサンプルし、移動先は選択役割の
  平均±0.15（正規化ブロック）ガウスからサンプルする。
- 経験ログ（`commander_trajectory.jsonl`）にオプション選択確率
  `ogppoOptionLogprob`、条件付き `roleLogprob`、`destLogprob`、`ogppoOption` を記録する。
  PPOはオプション選択＋役割の完全な挙動確率（`ogppoOptionLogprob + roleLogprob`）と
  移動先ガウス確率を使って比率を計算する。

### 局面クラスタ・層別サンプリング・被覆監視

既存の観測ベクトル（v7 117値）の要約のみでクラスタを作る。面ID・アリーナIDは使わない。

- 体力比 `health_ratio` < 0.35（低）/ 以上（高）
- 最寄り敵距離 `nearest_enemy_dist` < 0.5（近）/ 以上（遠）
- 周囲の敵数 `enemy_count` = 0（なし）/ > 0（あり）
- 物陰露出 `current_ranged_exposure` < 0.01（隠れ）/ 以上（見られ）
- 移動可否 `any_reachable_safe_cell >= 0.5` かつ `on_ground >= 0.5`（可）/ それ以外（不可）
- 直近の被ダメージ `damage_taken_since_last_decision > 1e-4` または
  `time_since_damage < 0.9`（あり）/ なし

最大 2^6=64 クラスタ。PPOの各ミニバッチは、存在する各クラスタから均等に
シャッフル済みサンプルを取り出して層別構成する。学習サマリと評価ログで
クラスタ別試行数・オプション使用率・エントロピー・相互情報量を記録する。

### 学習設定（3 seed 共通、事前固定）

- PPO: clip=0.15, gamma=0.99, GAE lambda=0.95, dest_weight=0.5, dest_sigma=0.15,
  lr=1e-4, value_lr=3e-4, value_steps=1, batch=256（層別）, epochs=4, grad_clip=5.0,
  advantage正規化あり。
- エントロピー項: β=0.05（役割・オプションのSAC型エントロピー項）。
- KLアンカー: 初期チェックポイント（学習なし土台A+細分化）を参照に
  `kl_coef=0.02`（役割分布 KL + 移動先平均ガウス KL、`kl_dest_weight=1.0`）。
- オプション偏り抑制: バッチ内オプションソフトマックス平均の一様分布への
  KL負荷分散項 `option_balance_coef=0.02`。
- 学習seed: 101, 102, 103。各seedは初期方策から開始し、E/U/Wo/bo の乱数初期化と
  PPOシャッフルに同一seedを使う（初回gate=0）。
- 学習ラウンド: 各seed 3ラウンド。1ラウンド = 固定180秒の収集（専用サーバ、
  `arena row tier1`、40tick判断、`auto nn2 40 <weights> 0 1.0`、新規z領域）→
  新規追記分のみのPPO更新。ラウンド1はgate=0の初期OG-PPO重み（学習前と同一出力）で収集し、
  更新後の重みでラウンド2、同様にラウンド3を実施する。
  収集zは `z_base=480000` から1ラウンドごとに+1000（9領域、480000〜488000）。
- 最終評価重みは各seedのラウンド3更新結果をコピーし、`ogppo.option_epsilon=0` と
  `policy_data_log` パスだけを設定する（重み本体は変更しない）。

## 評価プロトコル（固定）

- 専用サーバ、ワールド `run/stage01_world`、新規z領域 `z_base=500000`（1 phaseごとに+1000）、
  `arena row tier1`（33面）、各面最初の15完了エピソード（1条件495）、
  2000tick上限、stalemate/上限超過は敗北扱い、greedy、40tick判断、
  `commander_stall_breaker_enabled=true`（評価後復元）。
- 条件と順序: `control`（`run/ogppo_control.json`、土台A+細分化・学習なし・ogppoなし）
  → `ogppo_s1` → `ogppo_s2` → `ogppo_s3`（各seedの最終OG-PPO重み、greedy、ε_opt=0）。
- 全phase完了後に `commander_stall_breaker_enabled=false` と `level-name=world` を復元し、
  Javaプロセスを残さない。候補A重みのSHA256を再確認する。
- 総時間上限4時間。評価ドライバの締切を過ぎた残りphaseは「未評価」とし、
  部分的なseedはゲート判定に使わない。

## ゲート（各seedで全項目、3 seedすべて満たすこと）

対照を同一セッションの `control` とする。

1. 通常29面（tank4を除く29面）マクロ勝率 >= 対照 - 1.0 pt。
2. `t_s_ftake2` 勝数 >= 1/15（0勝でない）。
3. `engage_melee` role-interval share <= 対照 + 3.0 pt。
4. 全495エピソード完了（quota到達）。死亡数・死亡率も記録し、対照からの極端な悪化を併記する。
5. いずれかのseedが項目を満たさない条件は不採用。事後的な強度調整・seed差し替えはしない。

## 必須記録

- 面別勝率・死亡率・死因（全滅／stalemate／timeout／勝利時死亡）、
  特に `t_s_fwada`、`t_s_f1`、`t_s_ftake2` の変化。
- engage_melee率、後退率、死亡数、平均tick、与ダメージ／被ダメージ、kill数。
- オプション被覆: クラスタ別試行数・使用率、オプション別使用率、エントロピー、相互情報量。
  1オプションの使用率が95%以上なら「1つに潰れた」と明記する。
- 学習サマリ（各ラウンドのgate、option使用率、KL、エントロピー、サンプル数）。
- 結果JSON: `docs/ogppo-results.json`、レポート: `docs/ogppo-report.md`。
