# Command Following 実装手順書

## 目的と実装方針

UnifiedCombatPolicy に作戦指示（Command）を条件付けし、個体が目標・役割・交戦規定を維持して行動できるようにする。最初は指揮モデルやJev系判定モデルを導入せず、固定された指示を使った指示条件付きBehavior Cloning（BC）を成立させる。

**既存の単一UnifiedCombatPolicyを維持する。** 移動用・攻撃用の別モデルや、モデル出力を上書きする戦術ヒューリスティックは追加しない。既存の行動シーケンス（最大2アクション＋END_SEQUENCE）を継続利用する。

### 実在を確認した主なファイル

| パス | 現在の責務 |
|---|---|
| `tools/training/unified_combat_policy.py` | SequenceDataset、UnifiedCombatPolicy、BC学習・評価・CLI |
| `tools/dataset/prepare_sequence_dataset.py` | JSONL検証、NPZ変換 |
| `tools/training/inference_worker.py` | 常駐推論ワーカー、JSONLではなく改行区切りJSONの要求・応答 |
| `tools/training/reinforcement_trainer.py` | 既存の系列単位REINFORCE |
| `tools/training/test_unified_combat_policy.py` | モデル・学習の既存テスト |
| `tools/dataset/test_prepare_sequence_dataset.py` | データ変換の既存テスト |
| `src/main/java/com/bigmoon77/maidmind/integration/tlm/CombatSequenceExperience.java` | 1系列分の経験値型 |
| `src/main/java/com/bigmoon77/maidmind/integration/tlm/CombatSequenceExperienceStorage.java` | バージョン付き追記専用JSONL保存 |
| `src/main/java/com/bigmoon77/maidmind/integration/tlm/CombatSequenceRecorder.java` | 完了系列の観測エンコード・保存 |
| `src/main/java/com/bigmoon77/maidmind/integration/tlm/CombatSequenceDemonstrationRecorder.java` | 既存TLM戦闘AIの行動を観測するデモ収集 |
| `src/main/java/com/bigmoon77/maidmind/integration/tlm/UnifiedCombatInferenceRuntime.java` | 個体ごとの観測・推論スケジュール |
| `src/main/java/com/bigmoon77/maidmind/integration/tlm/UnifiedCombatSequenceExecutor.java` | 生成系列の実ゲーム実行 |

> 注意：既存のDemonstrationRecorderはTLM標準AIの移動・攻撃を記録する機能であり、任意のCommandを理解する教師ではない。Command付き教師ラベルを別途生成・保存する拡張が必要。上表以外の新規ファイルは実装時に追加する。

## 1. Command Schema v1

Commandは自然言語で保存せず、固定語彙と数値フィールドからなるJSONオブジェクトとして保存する。推論時・学習時で同じスキーマを使用し、`command_schema_version` を必ず記録する。

最初の実験では以下に限定する。

| フィールド | 型・候補 | 意味 |
|---|---|---|
| `role` | `none`, `assault`, `flanker`, `guard` | 個体の役割 |
| `objective` | `none`, `attack_target`, `move_to_point`, `protect_ally` | 達成目標 |
| `target_kind` | `none`, `hostile`, `ally`, `position` | 対象種別 |
| `target_slot` | int、対象なしは -1 | 現在の観測スロット。観測ごとに再解決する |
| `goal_dx`, `goal_dz` | float、個体基準 | 相対目標位置。ワールド絶対座標を入力しない |
| `approach` | `direct`, `left_flank`, `right_flank`, `retreat`, `hold` | 移動方針 |
| `engagement` | `free`, `ranged_preferred`, `melee_only`, `avoid_combat` | 交戦規定 |
| `allow_melee` | bool | 近接攻撃の許可 |
| `retreat_health_ratio` | 0.0〜1.0 | この体力比率以下で離脱を優先 |
| `priority` | 0.0〜1.0 | 指示優先度 |
| `duration_ticks` | 正整数 | 指示の有効期間 |

例：

```json
{
  "command_schema_version": 1,
  "role": "flanker",
  "objective": "attack_target",
  "target_kind": "hostile",
  "target_slot": 4,
  "goal_dx": 6.0,
  "goal_dz": 3.0,
  "approach": "right_flank",
  "engagement": "ranged_preferred",
  "allow_melee": false,
  "retreat_health_ratio": 0.35,
  "priority": 0.9,
  "duration_ticks": 200
}
```

- target_slotは固定IDではない。Javaランタイムでは発行時のEntity UUIDを保持し、各観測のnearbyEntitiesで現在slotへ再解決する。対象消失・死亡・対象種別不一致時はCommandを無効化し、実行中系列も停止する。
- 指示の期限切れは残りtickへ変換し、期限到達時は実行中系列も停止する。目標地点は発行時の絶対座標を保持し、各観測時にメイド位置との差分へ変換する。新しい指示による置換は次の系列境界で反映する。
- 初期教師は `move_to_point`、`attack_target`、`retreat`、`left_flank`、`right_flank`、`hold + ranged_preferred` の6ファミリーを生成する。
## 2. Command Token 条件付け

### 推奨構造

既存モデルは `tools/training/unified_combat_policy.py` の `UnifiedCombatPolicy`。現在は環境トークンをEncoderで融合し、自己回帰Decoderが行動系列を生成する。Commandは観測のfloat配列へ雑に連結せず、Encoder入力に専用トークンとして追加する。

1. 列挙値（role/objective/approach/engagement/target_kind）は専用Embeddingでmodel_widthへ変換する。
2. goal_dx/dz、priority、retreat_health_ratio、残り有効tickは小さなLinear projectionでmodel_widthへ変換する。
3. 必要なフィールドをまとめ、固定長のCommand Token列（例：ROLE、OBJECTIVE、TARGET、MOVEMENT、RULES）を構成する。
4. Command Tokenを既存環境トークン列へ追加し、同じEnvironment Encoderで融合する。
5. 既存DecoderはEncoder出力をCross-Attentionで参照し、従来通りAction Typeと引数を生成する。
6. Command条件付きモデルでは、5個のCommand Tokenのpooled contextをDecoder入力にも加算し、長い環境memoryの中でCommand Tokenが無視される問題を抑える。

最初はCommand Token方式を採用する。別個のCross-Attentionブロックを追加する必要はない。Command専用Cross-Attentionは、後でCommand長や複数指示が増えてから比較する。

### 実装済みCommand Tokenのテンソル契約

- categorical IDs: `[batch, 7]`（role、objective、target_kind、target_slot、approach、engagement、allow_melee）
- normalized numeric values: `[batch, 5]`（goal_dx、goal_dz、retreat_health_ratio、priority、duration_ticks）
- Encoderに追加する固定5トークン：ROLE、OBJECTIVE、TARGET、MOVEMENT、RULES
- 目標相対オフセットは±16ブロックで正規化し、duration_ticksは最大72,000 tickで正規化する。
- Commandなしは明示的なneutral commandで表現する。Command非対応の旧checkpointに非neutral commandを送ると推論workerが拒否する。
- Pythonは未知フィールドを拒否し、Javaは型付きCommand recordにより未知フィールドを生成できない。neutral判定はSchema検証・正規化後にcanonical neutralと完全一致する場合だけ成立する。
- Command Schema v1は未知フィールドを拒否する。Javaは型付きrecordから既知フィールドのみを送信し、Pythonは入力辞書の余剰キーを拒否する。neutral判定は検証・正規化後に全フィールドがcanonical neutral値と一致する場合のみ成立する。

### 実装上の注意

- `UnifiedCombatPolicy.__init__`、`encode_environment`、`forward`、生成処理、学習バッチを一貫して拡張する。
- Commandなし入力の互換性を保つ場合は、明示的なNULL_COMMANDトークンを使う。旧checkpointを新モデルへ読み込む際は、追加パラメータの初期化・移行規則を定義し、旧モデル出力の回帰テストを行う。
- checkpoint metadataにCommand Schema versionとモデル形式versionを追加する。既存の `tools/training/checkpoint_metadata.py` の検証経路を利用し、旧checkpointを黙って新形式として扱わない。
- Javaの推論要求にもCommandを含める。主な接続箇所は `UnifiedCombatInferenceRuntime.java` と `inference_worker.py`。Java側のCommand値検証とPython側の同一語彙検証を行う。
- Command更新時は次の推論要求から新Commandを使う。進行中の系列を途中で別指示にすり替えない。必要なら既存Executorのキャンセル境界で切り替える。
- 実行層は移動・攻撃の単一系列生成を維持する。別の経路探索器や戦闘ルールでモデル出力を上書きしない。

## 3. ルールベース教師データ生成

### 教師の役割

実装：tools/dataset/generate_command_teacher.py。入力の観測JSONLを読み、既存recordを破壊せず、Commandをtop-level commandに付けた新しい教師JSONLを生成する。無効ラベルは.invalid.jsonl、集計は.report.jsonに分離する。変換は py tools/dataset/generate_command_teacher.py --input <recorded.jsonl> --schema <combat_feature_schema.json> --output <command_teacher.jsonl> で行う。

教師は「最適な戦術」を発見する必要はない。Commandと現在観測から、Commandに適合する正解行動系列を決定論的に作る。まずMinecraft内で安全に再現できる単純な3指示を扱う。

| Command | 教師ラベルの方針 |
|---|---|
| `move_to_point` | 目標相対位置へ、17x17地形グリッド上の安全な隣接セル列を出す |
| `attack_target` | 指定された有効な敵を選び、必要なら接近してATTACK_TARGET |
| `hold + ranged_preferred` | 射程条件を満たす位置を維持し、近接禁止なら接近攻撃を出さない |
| `retreat` | 対象との相対位置から安全な離脱セルを選び、移動系列を出す |
| `left_flank` / `right_flank` | 対象の相対位置から左右の側面目標を計算し、地形グリッドで経路を作る |

- 教師は既存の行動語彙（MOVE_TO_CELL、ATTACK_TARGET、WAIT、END_SEQUENCE等）だけを使用する。
- 毎サンプルにCommand、観測、教師系列、Command有効性、教師ルールversionを保存する。
- 無効・矛盾したCommand、対象不在、到達不能目標は黙って成功扱いにせず、invalid理由を.invalid.jsonlとreportへ記録し、学習対象から除外する。
- hostile判定は現在のserialized observationに敵対属性が含まれないため、教師は既知のvanilla hostile entity IDだけを採用する。未知のmodded entity IDは推測せずinvalidにする。modded hostileを教師化するには観測schemaへhostile属性を追加する必要がある。
- hold + ranged_preferredは遠隔武器装備と弾薬を両方確認した場合だけ教師化する。今回の989観測サンプルでは条件成立が0件であり、ranged教師データは未収集。
- 同じ観測に複数Commandを割り当てるペアを作り、Commandが違うと行動も変わる教師データを確保する。
- 学習・検証・テストは同一tickや同一エピソードが分割をまたがないように分離する。

### 保存・変換

Commandデータは既存の系列データ契約を拡張する。現在は独立したCommand付きJSONLを出力し、既存JSONLを上書きしない。prepare_sequence_dataset.pyはtop-level commandを検証してNPZへ格納する。実装時は `CombatSequenceExperience.java`、`CombatSequenceExperienceStorage.java`、`CombatSequenceRecorder.java` と `tools/dataset/prepare_sequence_dataset.py` を合わせて変更する。既存JSONLを破壊的に書き換えず、新しいrecord schema/versionまたは独立したCommand付きデータセットを用意する。

現在の `CombatSequenceDemonstrationRecorder.java` は標準TLM AIの観測記録用である。Commandを受け取って教師系列を生成する機能とは区別する。教師ロジックは新規の専用クラス（例：`CommandFollowingTeacher.java`）に分離し、ゲーム状態アクセスは論理サーバースレッド上で行う。
## 4. 指示条件付き Behavior Cloning

1. Command付きJSONLを検証し、観測・Command Token・行動系列・maskをNPZへ変換する。
2. `SequenceDataset` にCommandフィールドを追加し、shape・語彙・数値範囲・NULL_COMMAND・対象slotを検証する。
3. `UnifiedCombatPolicy` のforward/生成/teacher-forced lossにCommand入力を渡す。既存の行動タイプと条件付き引数headの損失設計を維持する。
4. train/validationをエピソード単位で分離し、6 Commandファミリー別のteacher-forced lossとAction Type token accuracyを出す。訓練データ上の精度を汎化性能と呼ばない。
5. まず3種類のCommandでBCを行い、Commandなしベースラインと比較する。
6. BC checkpointを別ファイルへ出力し、既存の本番checkpointを直接上書きしない。metadata・schema fingerprint・Command versionを検証してから候補として扱う。

既存のBC実装・CLIは `tools/training/unified_combat_policy.py`。現在の基本設定はmodel width 192、encoder/decoder各3層、attention heads 4。既存CLIの `--dataset`、`--output`、`--epochs`、`--batch-size`、`--device` 等を拡張して利用する。データ変換は `py tools/dataset/prepare_sequence_dataset.py --input <jsonl> --output <npz>` を基準にする。

### 学習順序

- Stage A：Command理解BC。目標移動・攻撃・距離維持の3種。まず指示追従を測る。
- Stage B：複合Command BC。迂回＋攻撃、護衛＋交戦制約などを追加する。
- Stage C：BC checkpointを初期値に、既存 `tools/training/reinforcement_trainer.py` で指示条件付きREINFORCEを行う。Command遵守と目標進展を報酬に含める。
- Stage D：実行失敗・OOD Command・分布外状態を収集し、教師ラベルを追加する（DAgger的な反復）。

BCが合格する前にRLを混ぜない。RLは指示を学ぶための代替手段ではなく、指示に従う能力を保ったまま戦闘性能を改善する段階とする。

## 5. Command Swap Test

同一の固定観測を複製し、Commandだけを差し替えて推論する。乱数seed・装備・敵・地形・履歴・モデルcheckpointを固定する。

最低限の組み合わせ：

| 同じ観測 | Command A | Command B | 期待する差 |
|---|---|---|---|
| 敵が近距離にいる | attack_target | retreat | 攻撃・接近と離脱の差 |
| 敵が射程内にいる | free | ranged_preferred + allow_melee=false | 近接攻撃の抑制 |
| 目標地点が左右にある | left_flank | right_flank | 移動方向の差 |

記録する項目：
- 行動タイプ分布、最初の行動、引数（移動セル・対象slot）
- Commandごとの目標方向への進展量、敵との距離変化
- 禁止行動数、無効Command率、END_SEQUENCE率
- deterministic推論と複数seedのstochastic推論を分けた結果

実装：tools/training/command_swap_test.py。同じ観測・seedに対し、最大31手の生成でattack/retreat、free/ranged_preferred、left/right flankの3ペアを比較する。validation splitからunique gameTimeごとに最大32観測を選び、Command variantsによる件数水増しを防ぐ。最初の行動・系列の変化に加え、全生成stepのAction Typeと条件付きhead（移動セル等）の確率分布の最大絶対差も記録する。materialな分布差の閾値は0.01。同じ行動が出たという理由だけで即失敗としない。環境上その行動しか安全に有効でないケースがあるため、教師の期待行動と実行可能な行動集合を併記する。Commandを変えたとき、Command関連の行動分布・状態進展が期待方向に変化するかを評価する。

## 6. 合格基準

以下は初回実験の暫定ゲート。最低100件/Commandの独立したheld-outケースで測り、可能なら複数seedで再確認する。

| 指標 | 初期合格目標 |
|---|---:|
| 指定位置への到達成功率 | 90%以上 |
| 交戦規定遵守率 | 90%以上 |
| 明示的制約違反率 | 5%未満 |
| Command Swap Test | 3指示すべてで期待差を確認 |
| 無効Commandの安全処理 | 100%（誤実行なし） |

- Goal CompletionとCommand Complianceを別々に集計する。命令を無視して敵を倒したケースは遵守成功にしない。
- 制約違反はMinecraft環境の事実（攻撃対象、距離、移動、対象状態）から決定論的に判定する。JevK5/Laya等のゼロショット判定器を初期ゲートの唯一の根拠にしない。
- 報酬に入れる場合、行動回数ではなく状態遷移を使う。距離・目標進展はPotential-Based shaping `F(s,s') = gamma * Phi(s') - Phi(s)` を候補にし、往復運動・旋回・安全地点への固着で報酬を稼げないかテストする。
- 明示的な禁止行動は外部評価器で検出する。指示遵守スコアを実行ポリシー自身に自己申告させない。
- 報酬係数は小さく始め、各項目の寄与・クリップ・分布をログに残す。遵守報酬だけで目標達成を犠牲にしていないか確認する。

## 7. 実装順序チェックリスト

> 初回評価（修正前、2026-12-12）：Phase 0〜3の実装、実ゲーム由来477系列のBC学習、99エピソードのtrain/validation分離、validationから32 unique gameTime観測を使ったoffline Swap Testまで完了。validationはattack 100%、move 98.8%、retreat 73.7%、left flank 82.4%、right flank 84.3%。ranged-preferredは抽出した元データに装備条件を満たす観測がなく教師0件。Swap Testは96比較中96で確率分布差0.01以上。行動系列の変化率はattack/retreat 56.3%、free/ranged_preferred 34.4%（ranged側は教師なしのOOD条件）、left/right flank 0%。Command感度は確認できたが左右flankの行動系列が分岐せず、行動追従ゲート未達。独立test split、ゲーム内closed-loop評価、Commandなしベースライン比較は未実施。Phase 4は未着手。

### Phase 0：契約と互換性
- [x] Command Schema v1とenum語彙を確定する。
- [x] NULL_COMMAND、期限切れ、対象UUID再解決、対象消失、Command置換時の動作を定義・実装する。
- [x] 既存checkpoint/JSONLを保護し、新しいschema/versionを決める。

### Phase 1：Commandをモデルへ渡す
- [x] CommandのJava表現・JSON検証を実装する。
- [x] 推論要求にCommandを追加する（`UnifiedCombatInferenceRuntime.java` → `inference_worker.py`）。
- [x] Command Embedding/Tokenを `UnifiedCombatPolicy` Encoder入力へ追加する。
- [x] BC学習・推論の入力順序とshapeを一致させる（既存の汎用評価CLIはCommand対応前に入口で拒否する）。
- [x] checkpoint metadataと旧checkpoint互換テストを追加する。

### Phase 2：教師データ
- [x] 6ファミリー（move/attack/retreat/left/right/hold-ranged）のルールベース教師を実装する。
- [x] Command付き系列を独立JSONLのtop-level commandとして保存し、既存JSONLを保護する。
- [x] dataset converterと `SequenceDataset` を拡張する。
- [x] invalid/矛盾Commandと教師生成失敗を.invalid.jsonl/reportへ記録する。
- [x] train/validationをgameTime gap単位で分離し、同一tickのCommand variantsを同じsplitへ置く（99 episodes）。
- [ ] 独立test splitを用意する。

### Phase 3：BCと評価
- [x] Command条件付きteacher-forced lossをBC train/evaluateへ接続する。
- [x] 6 Commandファミリー別のvalidation loss/Action Type token accuracyをログ・checkpointへ保存する。
- [x] deterministic Command Swap Testを自動化し、action sequenceと確率分布差をJSON reportへ保存する。
- [ ] held-out実データを使ったoffline測定は実施済み。ゲーム内closed-loopで合格基準を測定する。
- [ ] 旧モデル・Commandなし・Command条件付きモデルを比較する。

### Phase 4：RL（BC合格後のみ）
- [ ] REINFORCEにCommand入力を渡す。
- [ ] Goal CompletionとComplianceを別々に算出する。
- [ ] 制約違反を外部評価器で記録・罰則化する。
- [ ] 報酬ハッキング検証とOODフォールバックを追加する。

### 検証コマンド

```powershell
py -m unittest discover -s tools/dataset -p "test_*.py"
py -m unittest discover -s tools/training -p "test_*.py"
```

Java側を変更した場合は、リポジトリの検証方針に従い `./gradlew build` も実行する。データ変換・モデル・推論workerの各テストにCommandあり／なし両方のケースを追加する。

## 8. 最小実験の完了条件

最初のPRではPhase 0〜3のうち、Command Schema、Token条件付け、ルール教師データ、BC、Command Swap Testまでを対象とする。複数個体指揮、ChatGPT蒸留、Jev評価器、RL報酬改修は含めない。

**完了条件：** 同一観測に対してCommandを差し替えたとき、個体の行動が指示の意味に沿って変化し、held-outケースで上記ゲートを通過すること。ここまで確認できてからCommand条件付きRLと指揮モデル蒸留へ進む。


## 9. Phase 3 残課題の再検証（2026-12-12）

### 左右フランクの系列分岐

- 左右の教師は同一観測から別々の目標・経路を生成している。初回Swap Testの生成上限8手では、経路の共通prefixが長いケースを途中で切るため、後段の分岐を観測できなかった。Swap Testの生成上限を31手へ拡張し、教師経路全体を比較する。
- 追加調査で、敵が観測グリッド外にいるとき、敵位置へ左右オフセットを足した座標を各軸で独立clampし、左右目標が同じグリッド角へ潰れる教師ペアが28/975組あることを確認した。
- 教師ルールを `command_teacher_v2` に更新し、`command_schema.py` に共有 `flank_goal` を追加。敵方向のradial成分を最大5ブロックに制限し、左右3ブロックのlateral成分を加える。17x17グリッド内に左右別々の目標を保持し、教師生成とSwap Testで同じ幾何を使う。
- 修正後の再生成データは左右教師ペア975組、同一教師系列0組、左右目標の一致0組。遠方敵に対する左右目標の潰れを回帰テストで防止する。
- 修正後のCommand Swap Testはvalidation splitの32 unique gameTime観測で実施。left/rightは系列変化32/32（100%）、方向追従32/32（100%）、条件付き移動head分布変化32/32（100%）。最初の行動だけが変わったのは19/32であり、残りは共通prefix後に分岐する。平均directional margin 5.048、最小1.854。合格閾値は系列変化率95%以上、方向追従率90%以上。
- 同じSwap Testでattack/retreatは系列変化32/32、最初の行動変化32/32。ranged-preferredは教師例0件のため32件すべて評価対象外。

### ranged-preferred教師データの扱い

- v8の元観測ログ39,568件を全件走査。`holding_ranged_weapon`あり0件、`ranged_ammo_count`あり24,389件、武器と弾薬の両方あり0件。
- 989件の時間間隔サンプルでも遠隔武器所持0件、弾薬所持633件、条件成立0件。ranged-preferred教師は0件。
- 装備不足は不正レコードとして扱わず、`ranged_preferred_eligibility.ineligible_reasons`へ理由別に計上して教師化をスキップする。弾薬所持だけから武器所持・発射行動を推定しない。現在の状態は `not_evaluable_no_observed_ranged_equipment`。
- Swap Testでも学習側にranged-preferred教師がない場合は比較を実行せず、`not_evaluable_no_ranged_teacher_examples`として明示する。

### Phase 3の判定と制限

- 修正後のoffline validation Swap Test：評価対象64ペア中64ペアで系列変化、64ペアでAction Type分布変化。left/rightの系列・方向追従・条件付き移動head感度はすべて基準達成。
- `behavioral_acceptance_passed=true`、`material_distribution_sensitivity_passed=true`、`flank_conditional_head_sensitivity_passed=true`。`ranged_preferred_teacher_coverage_passed=false`は装備観測不足による評価不能を示す。
- これはofflineのvalidation split評価であり、独立test splitやMinecraft実ゲームのclosed-loop成功率を証明しない。実ゲーム評価は未実施。
- Phase 4（RL・蒸留）は未着手のまま終了する。
