# エントロピー正則化実験 報告

- 日付: 2027-01-02
- ブランチ: `experiment/entropy-regularization`（基点 `main` `79d57d8`）
- 目的: NN2 指揮 AI の PPO 学習に SAC 的なエントロピー最大化項を追加し、温度パラメータ（エントロピー係数 β）を複数条件で掃引して engage 率と勝率のトレードオフを測る。
- 制約: Candidate A の既存重みは上書きせずコピーのみ使用、main へのマージなし、既存ファイル削除なし、web 検索なし、実験ブランチのみ push。

## 結論

- PPO 学習器に `--entropy-coef`（別名 `--entropy-temperature`）を追加し、mask 済み role 分布のエントロピー項 β·H(π) を actor 更新に加えた。既存の推論フラグ保持、`zero_history_inputs` の履歴ゼロ化、stall-break の engage logit bonus 再現も合わせて実装した。
- 実験準備中に、既存 PPO の role log-probability 勾配の符号が逆（正の advantage で選択 role の確率が下がる）であることを検出したため修正した。`(onehot - p)/T` の向きを数値テストで確認している。
- **対照（同一ハーネスで再測定した Candidate A）**: 通常29面 81.15%、ftake2 0/15、engage 率 50.65%（engage-ranged 49.95%、engage-melee 0.71%）、495 エピソード。
- **フル条件（quota 15、3 seeds）**:
  - **β=0.05**: 平均 通常29面 79.85%（対照 -1.30pt）、ftake2 合計 2/45 勝（seed1 1/15, seed2 0/15, seed3 1/15）、平均 engage 53.54%（対照 +2.88pt）。
  - **β=0.10**: 平均 通常29面 79.46%（対照 -1.69pt）、ftake2 合計 5/45 勝（seed1 0/15, seed2 3/15, seed3 2/15）、平均 engage 50.45%（対照 -0.21pt）。
- **ゲート判定: 不合格（全 seed 条件を満たす温度なし）**。通常29面の「対照 -1pt 以内」は β=0.05/0.10 の一部 seed で達成したが全 3 seed では未達、ftake2 は 0 勝脱出した seed がある一方で 0/15 の seed も残った。β=0.05 seed2 は engage 率が対照 +3.41pt で上限超過。個別には β=0.05 seed3 と β=0.10 seed3 が対照比で全ゲート条件を満たした。
- **観測されたトレードオフ**: β が小さい（0〜0.03）と engage 率が上がり（オフライン予測 +2〜3pt、スクリーン β=0 で 55.47%）、β=0.05 で engage はわずかに増加し ftake2 勝ちが散発、β=0.10 で engage はほぼ対照並みに戻り ftake2 勝ちが増えるが通常面勝率が約 1.7pt 低下、β≥0.3 では engage 率と通常面勝率が大きく低下した（β=0.3 スクリーン: 通常29面 76.55%、engage 43.94%）。

## 1. 実装変更

- `tools/commander/train_ppo_nn2.py`
  - `--entropy-coef`（エイリアス `--entropy-temperature`, 既定 0）を追加。mask 済み role 分布（behavior temperature 使用）のエントロピー `H(π)` を目的関数に加え、`dL/dz += β · p · (log p + H) / T` を actor の role logit 勾配へ加算。固定 sigma の destination Gaussian エントロピーは mean に依存しないため変更なし。PPO summary に `entropy_coef`, `entropy_role_mean` を記録。
  - role log-probability 勾配の符号を修正（`d log p_a / d logit = (onehot(a) - p) / T`）。修正前は正 advantage で選択 role 確率が低下していた。
  - 入力チェックポイントの推論フラグ（`zero_history_inputs`, `stall_break_engage`, `prototype_role_head`, `pure_fallback_ban`, `conditional_engage_allow`）を出力へ保持。
  - `zero_history_inputs` の checkpoint では学習時も history 16 特徴（index 85–100）をゼロ化し、Java 推論と一致させた。
  - `stall_break_engage` の有効な checkpoint では、記録された `allowedRoles` に `engage` が含まれる行（stall burst 行）に Java と同じ `engage_logit_bonus` を加え、behavior policy と学習側の分布を一致させた。
- `tools/commander/test_train_ppo_nn2.py`: 勾配方向、エントロピー増加、推論フラグ保持、zero-history、stall bonus メタデータのテストを追加。
- `docs/architecture.md`: 上記 trainer 仕様を追記。
- `docs/entropy-experiment-preregistration.md`: 実験開始前の条件・ゲート・制約を記録。
- `docs/entropy-experiment-results.json`, `docs/entropy-experiment-offline.json`: 全評価結果とオフライン診断の機械可読記録。

## 2. 実験条件

- 学習用ロールアウト: Candidate A を `run/commander_weights2_candidate_a.json` にコピーし、33面 tier1 `arena row` で `auto nn2 40 <weights> 0 1.0 101`（temperature=1、seed=101）を 180 秒実行。185 エピソード、1949 trajectory 行、5226 学習遷移を取得。behavior の role 区間比率は engage-ranged 33.54%、retreat 33.92%、rally 31.30%、engage-melee 1.25%。
- 学習: reward v1、GAE(γ=0.99, λ=0.95)、clip 0.15、epochs 4、batch 256、lr 1e-4、value lr 3e-4、BC KL 係数 0.01（参照 Candidate A）、β ごとに seed 1/2/3。全条件で同一ロールアウトを使用。
- 掃引 β: 0, 0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 1.0, 3.0, 10.0。オフライン診断は全 β で実施し、ゲート評価は β=0.05 と β=0.10 の 3 seeds をフル評価、β=0/0.10/0.3 を quota 5 スクリーニング。
- ゲート評価: tier1、greedy（temperature=0）、40 tick 判断、commander stall breaker 有効、各面先頭 15 完了エピソード。通常29面マクロ勝率、ftake2 勝数、role interval 比率（`engage_melee + engage_ranged` を engage 率）を `commander_episodes.jsonl` と `commander_stats.json` 差分から算出。
- 対照: ワークスペースに Stage4 Arm C の checkpoint/ログが存在しなかったため直接再評価できない。同一ハーネスで測定した Candidate A を主対照とし、β=0 の PPO 条件を補助対照（スクリーニング）とした。参考として公表値の Candidate A は通常29面 80.12%（2 セッション平均, ftake2 4/30）で、今回の同一ハーネス測定 81.15% はこれと整合的な範囲にある。

## 3. オフライン掃引（5226 状態、seed1 の代表値）

| β | 平均 policy entropy | KL(role vs Candidate A) | greedy 予測 engage 率 |
|---:|---:|---:|---:|
| Candidate A | 0.7148 | 0 | 48.53% |
| 0 | 0.6997 | 0.0008 | 51.19% |
| 0.01 | 0.7012 | 0.0007 | 51.19% |
| 0.03 | 0.7077 | 0.0004 | 50.80% |
| 0.05 | 0.7151 | 0.0003 | 50.33% |
| 0.10 | 0.7321 | 0.0004 | 47.84% |
| 0.15 | 0.7407 | 0.0010 | 44.95% |
| 0.20 | 0.7437 | 0.0014 | 44.53% |
| 0.30 | 0.7492 | 0.0021 | 43.74% |
| 1.0 | 0.7958 | 0.0089 | 32.43% |
| 3.0 | 0.8311 | 0.0213 | 28.19% |
| 10.0 | 0.8474 | 0.0334 | 25.72% |

β の増加に伴い方策エントロピーは単調に増え、greedy 予測 engage 率は β≈0.05 付近をピークに低下へ転じる。全 seed 値は `docs/entropy-experiment-offline.json` に保存した。

## 4. ゲーム内フル評価（quota 15、各面 15 完了、495 episodes/条件）

対照: 通常29面 **81.15%**、ftake2 **0/15**、engage **50.65%**（閾値: 通常29面 ≥80.15%、ftake2 ≥1 勝、engage ≤53.65%）。

| 条件 | seed | 通常29面 | 対照差 | ftake2 | engage率 | engage差 | 判定（通常/ftake2/engage） |
|---|---:|---:|---:|---:|---:|---:|---|
| β=0.05 | 1 | 79.54% | -1.61pt | 1/15 | 53.57% | +2.91pt | × / ○ / ○ |
| β=0.05 | 2 | 79.54% | -1.61pt | 0/15 | 54.06% | +3.41pt | × / × / × |
| β=0.05 | 3 | 80.46% | -0.69pt | 1/15 | 52.98% | +2.32pt | ○ / ○ / ○ |
| β=0.05 平均 | - | 79.85% | -1.30pt | 2/45 | 53.54% | +2.88pt | 全seed不合格 |
| β=0.10 | 1 | 78.85% | -2.30pt | 0/15 | 50.26% | -0.39pt | × / × / ○ |
| β=0.10 | 2 | 79.31% | -1.84pt | 3/15 | 52.48% | +1.83pt | × / ○ / ○ |
| β=0.10 | 3 | 80.23% | -0.92pt | 2/15 | 48.60% | -2.06pt | ○ / ○ / ○ |
| β=0.10 平均 | - | 79.46% | -1.69pt | 5/45 | 50.45% | -0.21pt | 全seed不合格 |

- β=0.05 は 3 seed 合計で ftake2 2/45 勝、β=0.10 は 5/45 勝となり、対照（0/15）から 0 勝は脱出した。一方で seed 単位ではまだ 0/15 の seed が残る。
- 両 β とも通常29面は平均で対照より 1.3〜1.7pt 低く、全 seed で「-1pt 以内」は満たさなかった。engage 率は β=0.10 では全 seed 対照 +3pt 以内、β=0.05 は seed2 が +3.41pt で超過。
- 参考: 公表 Candidate A (80.12%) を対照にすると β=0.05 の全 3 seed は通常29面 -1pt 以内に入るが、β=0.10 seed1 は -1.27pt で外れる。今回の比較は同一ハーネス再測定値（81.15%）に対する厳密判定を採用した。

### quota 5 スクリーニング（参考、ゲート判定外）

| 条件 | 通常29面 | ftake2 | engage率 | 備考 |
|---|---:|---:|---:|---|
| 対照 Candidate A の先頭5件 | 80.69% | 0/5 | 計測なし（全体50.65%） | reference |
| β=0 | 79.31% | 1/5 | 55.47% | engage 増加大 |
| β=0.10 seed1 | 82.07% | 1/5 | 50.24% | フルでは 78.85% / 0/15 |
| β=0.30 seed1 | 76.55% | 0/5 | 43.94% | 勝率・engage とも低下 |

quota 5 はサンプル数が少なく、β=0.10 seed1 のようにフル quota 15 と大きく結果が変わるため、ゲート判定には quota 15 のフル評価のみを使用した。

## 5. 考察と制約

- SAC 的エントロピー項は β を上げるほど方策を平坦化し、greedy 推論での engage-ranged 選択を減らす方向に働いた。低 β では PPO の報酬更新による engage 増加が残り、engage 上限 +3pt を割りやすい。
- ftake2 勝ちは β=0.05〜0.10 で出現するが seed 依存が大きく、通常29面の低下も伴うため、単一温度の一括採用はゲートを満たさなかった。より強い KL 制約（対照への近接ペナルティ）と小さい β の組み合わせ、または基準満たす seed 安定化の追加掃引が必要。
- 評価は各条件 1 セッション・各面 15 エピソードであり、通常29面の seed 間・条件間変動は約 ±1〜2pt 程度ある。公表 Candidate A 80.12% と今回再測定 81.15% の差もこの変動幅に収まる。
- Stage4 Arm C の成果物がワークスペースに存在しないため、Stage4 Arm C との直接比較は未実施（欠落として明記）。Candidate A のコピーに対する実験のみで、既存 Candidate A、main、既存データは変更・削除していない。

## 6. 成果物・検証

- コード/テスト: `tools/commander/train_ppo_nn2.py`, `tools/commander/test_train_ppo_nn2.py`, `docs/architecture.md`
- 実験記録: `docs/entropy-experiment-preregistration.md`, `docs/entropy-experiment-report.md`, `docs/entropy-experiment-results.json`, `docs/entropy-experiment-offline.json`
- ローカル生データ/重み: `run/entropy_results/`（評価フェーズ JSON、重み `weights/`, `weights_mid/`, `weights_high/`）、`run/commander_trajectory.jsonl`, `run/commander_episodes.jsonl`
- 検証: `py -m unittest discover -s tools/commander -p "test_*.py"` → 35 tests OK、`py -m unittest discover -s tools/training -p "test_*.py"` → 105 tests OK、`py -m unittest discover -s tools/dataset -p "test_*.py"` → 30 tests OK、`gradlew build --offline` → BUILD SUCCESSFUL。
- 完了通知: `send-signal -Task tlmnn-entropy -Event done -Detail entropy`。
