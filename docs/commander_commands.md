# Commander コマンド機能表

前提: 権限レベル2（`/maidmind` 配下の Commander 系コマンドすべて）。
メイドを対象にするコマンドは、実行者から64ブロック以内にいる生存中（削除済みでない）の最寄りメイドを対象にする。該当がいない場合は失敗メッセージ「近くにメイドがいない」を返す。
`spawn` / `arena` / `status` / `auto` / `holdfire` など対象メイドを明示しないものは下記の個別説明を参照。

## コマンド一覧

| コマンド | 構文・引数 | 既定値 | 効果 | 例 |
|---|---|---|---|---|
| spawn | `/maidmind commander spawn` | 引数なし | 実行者位置の X/Z +0.5 にデバッグ用メイドを1体生成する。固定オーナーUUID（`00000000-0000-0000-0000-000000000001`）、ホームモードON、永続化、MaidWorldData登録。装備はメインハンドに `resurrecttf:tempered_sword`（フォールバックは鉄の剣）、オフハンドに盾、防具に `resurrecttf:army_helmet` / `army_chestplate` / `army_leggings` / `army_boots`、インベントリに既定の遠距離武器 `resurrecttf:beam_rifle` と通常弾武器 `resurrecttf:ak47`、両方の弾薬（`resurrecttf:boxenergy` は合計32個、`resurrecttf:boxrifle` は16スタック/16個）、`resurrecttf:vantage` 8個、金のリンゴ4。生成したメイドのUUIDと位置を表示する。 | `/maidmind commander spawn` |
| move | `/maidmind commander move <dx> <dy> <dz> [durationTicks]` | `durationTicks` = 200 | 最寄りメイドへ、現在位置からの相対座標 `(dx, dy, dz)` を目的地とする MOVE 命令を出す。目的地は発行時点の絶対座標に固定。`durationTicks` は 1〜72000 の整数。速度倍率1.0、到達判定距離1.0。 | `/maidmind commander move 5 0 0 100` |
| hold | `/maidmind commander hold` | 期限200ティック | 最寄りメイドへ HOLD 命令を出す。このコマンドが設定した移動目標だけを解除して Navigation を停止する。既存AIの生存判断は止めず、後から既存AIが移動を書き込む場合はそのまま動く。 | `/maidmind commander hold` |
| defend | `/maidmind commander defend` | 期限200ティック | 最寄りメイドへ DEFEND 命令を出す。移動を止め、指定対象（なければ16ブロック以内の最寄り敵）の方を向き、既定の近接武器（`resurrecttf:tempered_sword`、フォールバックは鉄の剣）を持って盾を使用状態にする。 | `/maidmind commander defend` |
| guard | `/maidmind commander guard` | 期限1200ティック | 最寄りメイドへ GUARD 命令を出す。発行時点のメイド位置を「持ち場」として固定する。持ち場から10ブロック以内に敵が入ると近づいて近接攻撃し、敵がいなくなったら持ち場へ戻る（持ち場から1.5ブロック超で移動）。 | `/maidmind commander guard` |
| heal | `/maidmind commander heal` | 期限600ティック | 最寄りメイドへ HEAL 命令を出す。移動を止め、まず ResurrectTF のバンデージ（`resurrecttf:vantage` / `vantage_aid` / `aidvantage`）をメインハンドへ移して使用し、無ければ食べ物（金のリンゴ）へフォールバックする。体力が満タンになるか、回復アイテムがなくなると COMPLETED になる。 | `/maidmind commander heal` |
| holdfire on | `/maidmind commander holdfire on` | 有効 | 最寄りメイドに現在の命令がある場合、その命令を「手を出さない」状態に複製して出し直す。ATTACK は対象への接近・照準・移動を続けるが攻撃しない。GUARD は敵へ近づくが攻撃しない。DEFEND / HEAL / MOVE / HOLD の動作自体は変えない。命令がなければ「命令がない」で失敗する。 | `/maidmind commander holdfire on` |
| holdfire off | `/maidmind commander holdfire off` | 無効 | 同じく現在の命令の「手を出さない」状態を解除する。 | `/maidmind commander holdfire off` |
| clear | `/maidmind commander clear` | 引数なし | 最寄りメイドの命令を CLEAR で置き換える。所有している移動目標を解除し、状態は CLEARED になる。 | `/maidmind commander clear` |
| status | `/maidmind commander status` | 引数なし | CommanderController が保持している全メイドの命令状態を1行ずつ表示する。メイドUUID、命令種別、状態、期限ティック（`expires`）、既存AIに移動目標を上書きされた回数（`interruptions`）。終了済み（COMPLETED/CLEARED/EXPIRED/TARGET_LOST/MAID_UNAVAILABLE）も保持されている限り表示される。無ければ `[Commander] orders: none`。 | `/maidmind commander status` |
| auto on | `/maidmind commander auto on` | 引数なし | NN自動命令を切り止め、ルール自動命令を開始する。アリーナが動作中なら全アリーナの個別ルール命令を有効化し、アリーナが無ければグローバルな RuleCommander を有効化する。40ティックごとに判断し、命令の期限は80ティック。 | `/maidmind commander auto on` |
| auto off | `/maidmind commander auto off` | 引数なし | ルール自動命令を停止する。アリーナ動作中なら全アリーナの個別ルール命令を、無ければグローバルな RuleCommander を無効化する。NN自動命令はこのコマンドでは止まらず、`auto on` 実行時に無効化される。 | `/maidmind commander auto off` |
| auto nn | `/maidmind commander auto nn` | 引数なし | グローバルなルール自動命令を無効化し、NeuralCommander を有効化する。サーバー作業ディレクトリの `commander_weights.json` を読み込む。読み込み失敗時は有効化されず失敗を返す。40ティックごとに判断し、命令の期限は80ティック。 | `/maidmind commander auto nn` |
| auto nn2 | `/maidmind commander auto nn2 [decisionTicks] [weightsFile]` | `decisionTicks` = 40, `weightsFile` = `commander_weights2.json` | ルール／旧NN自動命令を無効化し、NeuralCommander2 を有効化する。アリーナ動作中は全アリーナの個別NN2を有効化。`commander_weights2.json`（旧 v3 85特徴）または `commander_weights2_v4.json`（v4 101特徴・履歴付き）を読み込み、指定間隔（1〜200ティック）ごとに判断する。命令期限は従来どおり80ティックで、同一role・同一target・2ブロック以内の同一目的地の場合は既存命令を保持して期限だけ延長する。アリーナ定義には `commanderType`（`rule`/`nn2`）、`nn2DecisionTicks`、`nn2WeightsFile` を保存する。 | `/maidmind commander auto nn2 10 commander_weights2_v4.json` |
| arena | `/maidmind commander arena [enemy] [count] [weaponItemId]` | `enemy` = `minecraft:zombie`、`count` = 2、`weaponItemId` = なし（`resurrecttf:beam_rifle`） | 実行者位置を中心に1つのアリーナを建設・開始する。`enemy` は `resource:path` 形式（`minecraft:` 省略可）、登録済みエンティティ種別のみ。`count` は 1〜16。`weaponItemId` は登録済みアイテムID（`minecraft:` 省略可、省略時は `resurrecttf:beam_rifle`。`minecraft:bow` も選択可能）。指定した武器が主武器になり、もう一方のクラスの既定武器（ビーム主武器なら `resurrecttf:ak47`、非ビーム主武器なら `resurrecttf:beam_rifle`）が副武器としても配布される。同一天体・同座標に既存アリーナがあれば置き換える。夜（時刻13000）に設定。 | `/maidmind commander arena minecraft:zombie 4 minecraft:bow` |
| arena stop | `/maidmind commander arena stop` | 引数なし | 全アリーナのエピソードループと各アリーナの命令を停止し、強制読み込みチャンクを解放してアリーナ一覧を空にし、保存ファイル `commander_arenas.json` を更新する。停止時の合計エピソード数を表示する。 | `/maidmind commander arena stop` |
| arena row | `/maidmind commander arena row [weaponItemId]` | 武器省略時は `resurrecttf:beam_rifle` | ResurrectTF の非ボス敵モブ全33種（`tm04` / `tm05` / `tm07` / `tm11` / `tm18` / `tm26a` / `tm26b` / `tm26c` / `tm45a` / `assalt_wolf` / `cheingirl` / `heli` / `heli2` / `launcher_spider` / `meca_cannon` / `meca_fencer` / `meca_sword` / `roflauncher` / `t_s_f1` / `t_s_f2` / `t_s_f3` / `t_s_f_sky1` / `t_s_f_sky2` / `t_s_f_sky3` / `t_s_ffloat` / `t_s_fkinzhal` / `t_s_ftake2` / `t_s_ftake3` / `t_s_ftank` / `t_s_fwada` / `takao` / `tank1` / `tank2`）それぞれのアリーナを実行者位置から +X 方向へ並べて作成する。ボス7種（`savinya1` / `t_s_ftaihun` / `t_s_ftake1` / `t_s_fwada2` / `t_s_fzui` / `t_s_ftyrannus` / `t_s_ftyrannus_end`）は除外する。各アリーナは一辺81の外壁、間隔9ブロック（中心間ストライド90ブロック）、メイド3体対敵2体、個別のルール自動命令・エピソードループ・保存対象を持ち、行全体のチャンク強制読み込み参照カウントは共通管理される。登録欠落やスポーン不足は失敗一覧として報告する。武器IDを指定すると全アリーナのメイドの主武器がその武器になり、副武器としてもう一方のクラスの既定武器も配布される。 | `/maidmind commander arena row minecraft:bow` |
| arena row5 | `/maidmind commander arena row5 [weaponItemId]` | 武器省略時は `resurrecttf:beam_rifle` | 従来のTF敵5種 `resurrecttf:tm11` / `tm18` / `tm26a` / `tm26b` / `tm26c` のみで構成する短縮行。アリーナ仕様・保存/復元・武器・`arena stop` は `arena row` と同じ。 | `/maidmind commander arena row5 minecraft:bow` |
| arena move | `/maidmind commander arena move [terrain]` | terrain = `flat` | 移動専用81x81x60アリーナ（terrain: `flat` / `cover` / `steps` / `natural` / `nether` / `end`）を建設し、メイド3体・敵0体でエピソードを開始する。各メイドにランダムな目的地へのMOVE命令（role `move`）を順次3回発行し、到達時間・低進捗のスタック・落下/ダメージを記録、エピソードごとにメイドを再生成する。 | `/maidmind commander arena move natural` |
| arena move row | `/maidmind commander arena move row` | 引数なし | 6地形の移動専用アリーナを +X 方向へストライド90で並べて建設・開始する。保存/復元、チャンク強制読み込み、`arena stop` は通常アリーナと共通。 | `/maidmind commander arena move row` |

補足: `/maidmind commander attack` というサブコマンドは存在しない。ATTACK 命令はルール自動命令（`auto on`）が内部で発行するもので、`defend` / `guard` / `heal` / `holdfire` は手動コマンドとして存在する。

## アリーナの詳細

- サイズ: 一辺81ブロック（中心から半径40）、壁と天井の高さ60ブロック。石の床、ガラス壁・天井、中央対称の石レンガの物陰（壁と柱）。内部の空気を除去して建設する。
- エピソード: アリーナごとにメイド3体と敵 `count` 体をスポーンする。アリーナ登録メイドは `resurrecttf:tempered_sword`、盾、TFアーミー防具一式（`army_helmet` / `army_chestplate` / `army_leggings` / `army_boots`）、遠距離武器の主武器（省略時は `resurrecttf:beam_rifle`）と副武器（ビーム主武器なら `resurrecttf:ak47`、非ビーム主武器なら `resurrecttf:beam_rifle`）、両方の対応弾薬（最大スタック数1の `resurrecttf:boxenergy` は16個、`resurrecttf:boxrifle` や矢は4スタック）、`resurrecttf:vantage` バンデージ8個、金のリンゴ4を持つ。登録外のメイド・敵・矢・墓石はアリーナ範囲内から除去される。
- エピソード終了: 最低100ティック経過後、20ティックごとの確認で登録メイドまたは登録敵が0になると終了し、60ティック後に新しいエピソードを開始する。メイド・敵は毎回新しくスポーンし直す。
- ストール対策: コマンダー有効中、登録メイドから登録敵へのダメージが400ティック無いまま敵とメイドが生存していれば、全メイドに最寄りの生存登録敵への `engage-ranged`（使用可能な遠距離武器が無ければ `engage`）攻撃を一度だけ強制する。射撃目的地は敵への見通しがある到達可能な非端セルへスナップし、見通しセルが無ければ通常の到達可能な非端セルへスナップする。強制命令は80ティック実行してその間のコマンダー判断を抑制する。その再配置後さらに400ティック無ダメージなら、勝敗とは別の `stalemate` としてログとエピソードログに記録し、エピソードをリセットする。`commander_stats.json` に `stallBreaks` と `episodeStalemates` を数える。
- 保存: アリーナ定義は `commander_arenas.json` に保存され、サーバー起動後の最初のティックで復元される。武器ID、エピソード番号、命令有効状態も保存される。
- 武器（weaponItemId）: 省略時は `resurrecttf:beam_rifle`（TF jar が無い場合は弓）。`minecraft:bow` も明示指定できる。指定時はインベントリ先頭にその武器を主武器として入れ、続けて副武器（もう一方のクラスの既定武器）と両方の対応弾薬を追加する（`resurrecttf:boxenergy` は合計32個、それ以外は16スタックずつ、1個スタックの `resurrecttf:boxrifle` は16個）。バンデージ8個と金のリンゴ4を予約スロットに入れる。ルール自動命令は主武器で射撃し、主武器のマガジンが0かつ対応弾薬アイテムも残っていない場合は副武器へ自動で持ち替える（持ち替えは `weaponSwitchesByMaid` に記録される）。武器IDが未登録なら失敗する。

## 自動命令の判断内容

### ルール自動命令（`auto on`）

- 対象はグローバルではメイド全体、アリーナではそのアリーナに登録されたメイドと敵のみ。
- 40ティックごとに、メイド重心から32ブロック以内の最寄り敵（または登録敵）を対象に判断し、命令は80ティックで期限切れ。判断内容はサーバー作業ディレクトリの `commander_trajectory.jsonl` に追記される（`schemaVersion=2`、各メイドの命令、目的地、状態、判定用のマスクと候補セル、アリーナ時は敵特徴量を含む）。
- 敵がいて体力が最大値の35%未満: 敵から水平に10ブロック離れる方向へ MOVE（role `retreat`、表示色オレンジ）。
- 敵がいて後退条件に当たらない: ATTACK（role `engage`）。ただしクリーパー、最大体力100以上の敵、体力60%未満、またはアリーナで武器指定ありの場合は、敵から12ブロックの輪上の射撃位置へ移動して射撃する ATTACK（role `engage-ranged`）。それ以外は近接攻撃の ATTACK（role `engage`）。
- 敵がいない: メイド重心の周囲2ブロックの輪へ整列する MOVE、既に1.5ブロック以内なら HOLD（role `rally`、表示色緑）。

### NN自動命令（`auto nn`）

- `commander_weights.json` の重みを使い、40ティックごとに判断して80ティック期限の命令を出す。
- 出力は MOVE または HOLD のみで、role は `rally` / `engage` / `retreat` のいずれか。ATTACK 命令そのものは発行しない。
- 目的地はメイド重心からの相対オフセットで決まり、整列（rally）で既に目的地から1.5ブロック以内なら HOLD、それ以外は MOVE。
- モデル重みの読み込みに失敗した場合は有効化されない。


### NN2?????`auto nn2`?

- `commander_weights2.json` ???????40???????????80?????????????
- ??????????????????????????????????????85?????????`CommanderNn2Features`?`commander_nn2_v3`??????role ???????????????????????????
- role ????????????: `engage` / `engage-ranged` ??????? ATTACK?ranged ???????????????`retreat` / `rally` ? MOVE?`rally` ?1.5???????? HOLD??`defend` / `guard` / `heal` ? DEFEND / GUARD / HEAL?
- ????????? role ??????????????????????? role ???????????????????? `rally` ???????????????? engage ???????????????
- ???????????????????????????????????????????? NN2 ?????????

- Adopted stall-break candidate A (2026-12-27): weights
  `commander_weights2_stall_break_a_s101.json` (tracked copy under
  `tools/commander/`; copy it into `run/` before use). Activate with
  `/maidmind commander auto nn2 40 commander_weights2_stall_break_a_s101.json`,
  or copy it over `run/commander_weights2.json` so plain
  `/maidmind commander auto nn2` uses it. The `stall_break_engage` flag in
  the weights file enables the bounded melee burst after two consecutive
  zero-damage decisions while `engage-ranged` is chosen; no config change
  is needed (`commander_stall_breaker_enabled` is the separate arena
  reposition/stalemate breaker).

### Candidate A 起動手順（Stage 0 確認済み 2027-01-01）

1. 候補A重みを確認する: `run/commander_weights2.json` が
   `run/domain_tweak_a_s101.json` と同一（SHA256
   `F9F93155869FE4CC4789C19142C02E0F843152AAE6F13EBA541A964B03199720`）
   であること。または `tools/commander/commander_weights2_stall_break_a_s101.json`
   を `run/` にコピーして `auto nn2 40 commander_weights2_stall_break_a_s101.json`
   で明示指定する。
2. 専用サーバの `run/world/serverconfig/maidmind-server.toml` で
   `commander_stall_breaker_enabled = true`（アリーナの膠着タイムアウト用）と
   `commander_arena_loadout = "tier1"` を設定する。評価後は元の値に戻す。
   コマンダー単体検証では `enable_unified_combat_policy` を一時的に `false`
   にしてよい（本ワークスペースの旧 `world` は 46 GB の
   `combat_action_sequences_v8.jsonl` を持ち、起動時スキャンで
   ServerHangWatchdog に掛かるため。検証には新しい小さい world を使う）。
3. `JAVA_HOME=C:\code\jdk17` で `gradlew.bat runServer --offline` を起動し、
   RCON (`run/server.properties` の `rcon.port` / `rcon.password`) 接続後:
   - `execute positioned 0 -60 200000 run maidmind commander arena row tier1`
   - `maidmind commander auto nn2 40 commander_weights2.json`
4. サーバログで次を確認する:
   - `[NeuralCommander2] weights loaded: ... schema=commander_nn2_v5 ... stallBreakEngage=true stallMode=zero_damage_while_ranged stallStagnation=2 stallBurst=5 stallCooldown=6 stallEpisodeCap=15`
   - `weights load failed` / `NoSuchFileException` / weights 未発見エラーが無いこと
   - 数分内に `[NeuralCommander2] stallBreak burst start ... reason=...` が出ること
5. 終了は `maidmind commander arena stop`、`save-all`、`stop`。設定ファイルを
   バックアップから復元する。


### Optional learned stall detector (Stage 1, rejected for adoption)

`stall_break_engage.detector` is an optional JSON object in a weights file.
When omitted or `{"type":"rule"}` the original candidate-A rule path is
used unchanged. A `{"type":"learned"}` object replaces only the stagnation
detection decision with a standardized linear probability while keeping all
safety checks, burst length, cooldown, per-episode cap and abort behavior.
Its fields are `feature_indices`, `mean`, `std`, `weights`, `bias` and
`threshold`; the arrays must have the same length as `feature_indices` and
indices must be within the weights file input feature count. Adding
`stall_break_engage.training_log` (an absolute or run-relative file path) logs
one trigger-check JSONL sample per eligible decision for teacher collection.
Stage 1 evaluated three seeded learned detectors and rejected adoption
(see `docs/commander-inference-stage01-report.md`); candidate A's rule remains
the default. `stall_break_engage.engage_logit_scale` (optional, default `1.0`)
multiplies the engage logit after the stall-break bonus during an allowed
burst; Stage 3 used `0.5` as a pre-registered engage-weight suppression arm.
`stall_break_engage.engage_logit_penalty` (optional, default `0.0`, finite
non-negative) is subtracted from the engage logit after the bonus and before
the optional scale; Stage 4 uses it as an additive suppression arm.
`weapon_availability_mask_mode` (optional, `"legacy"` default or
`"armed_no_retreat"`) selects the improved Stage 4 Arm A mask: ranged is
banned only on true ammo-out/unarmed states (ignoring range/cooldown), engage
keeps the legacy melee-ready requirement, and retreat is not used as the
immediate fallback when the mask blocks the top attack role while another
non-retreat role is allowed.
Optional `"adaptive_cell_refinement": true` (default false) adaptively
subdivides NN2 observation candidate cells on occlusion boundaries into
1-block sub-cells with a 25-candidate cap; absent/false keeps the legacy
candidate list and feature values unchanged.
Optional `"ogppo"` (NN2 OG-PPO) adds a K-option head (`num_options`, default 4;
`Wo`, `bo`) and a zero-initialized scalar `gate` scaling an option-specific
low-rank correction (`E` K x rank, `U` rank x 3*roleCount; `rank`, default 2)
added to role logits and destination offsets. `gate=0` is numerically identical
to the legacy weights. `option_epsilon` selects uniform option exploration
during rollouts (0 = greedy argmax option); trajectory rows record
`ogppoOption`, `ogppoOptionLogprob` and `ogppoOptionEpsilon`, and
`policy_data_log` rows record the chosen `option` and `option_probs`.

## 命令の種類と状態

| 種別 | 意味 | 実行層の処理 |
|---|---|---|
| MOVE | 目的地へ移動 | 発行時に絶対座標へ固定、または追跡対象の現在位置を毎ティック解決。WALK_TARGETを橋渡ししつつ Navigation を直接駆動。到達（1.5ブロック以内）で COMPLETED |
| ATTACK | 敵を攻撃 | TLMのattackタスクと ATTACK_TARGET を設定。近接は2ブロックまで追跡し15ティックごとに攻撃、射撃は射撃位置へ移動し見通しがある20ブロック以内で射撃（TF銃は武器の間隔、弓は25ティック）。`holdfire` 中は攻撃・射撃を止める |
| DEFEND | 盾を構えて相手を向く | 移動停止、最寄りまたは指定対象を向き、盾を使用 |
| GUARD | 持ち場を守る | 持ち場10ブロック以内の敵へ近接、いなければ持ち場へ帰還。`holdfire` 中は攻撃しない |
| HEAL | 食べ物で回復 | 移動停止、インベントリの食べ物を使用。満タンまたは食料切れで COMPLETED |
| HOLD | その場で待機 | 所有分の移動目標を解除して Navigation 停止。既存AIの移動は妨げない |
| CLEAR | 命令解除 | 所有分の移動目標を解除し状態を CLEARED にする |

状態: `ACCEPTED` / `EXECUTING` / `COMPLETED` / `EXPIRED` / `CLEARED` / `INTERRUPTED`（既存AIによる WALK_TARGET 上書きを検出して再主張した回数を記録）/ `TARGET_LOST` / `MAID_UNAVAILABLE`。

## role と描画色（Jキー）

Jキーのコマンド表示がONのとき、終了済み（COMPLETED / CLEARED / EXPIRED）以外の命令を描画する。

| role | 意味 | 描画 |
|---|---|---|
| engage / engage-ranged | 敵への攻撃 | 対象ごとの色でメイドと敵を枠表示し、線で接続。射撃時は射撃位置の枠・ビーム・メイドからの線も表示 |
| retreat | 後退 | メイドと目的地をオレンジ |
| rally | 集合 | 目的地マーカー緑 |
| manual | 手動命令 | MOVE目的地は白 |
| defend | 盾構え | メイドを水色の枠 |
| heal | 回復 | メイドを薄緑の枠 |
| guard | 持ち場 | メイドと持ち場を黄色の枠・ビーム・線 |

単一プレイヤー（統合サーバー）では CommanderController を直接読む。専用サーバーでの同期は未実装。

## キーバインド

| キー | 機能 | 既定 | 補足 |
|---|---|---|---|
| J | Commander 命令オーバーレイの表示切替 | ON | 上記の命令描画と、Nキーで選んだセル表示を切り替える。ログに `Commander order rendering enabled/disabled` |
| N | セルオーバーレイの表示モード切替 | 1（見られ度） | `1: rangedExposure（見られ度）` → `2: distance（敵との距離）` → `0: off` の順に循環。見られ度は低いほど緑、高いほど赤。敵距離は近いほど赤、32ブロックで青。歩行不可セルは灰色＋斜線。セルの元データは直近のルール自動命令の判断材料 |
| K | 地形グリッドのデバッグ表示切替 | OFF | プレイヤー周囲32ブロックのメイドについて10ティックごとに地形セルを再取得し、地面・物陰/遮蔽・水・溶岩・高低差などを色分け表示。ログにも集計を出力 |
| L | 視線（見通し）デバッグログ切替 | OFF | メイドと16ブロック以内の生存エンティティ間の見通し判定を10ティックごとに更新し、遮蔽ブロックと座標をログ出力 |

キーはMinecraftの「操作設定」で変更可能（カテゴリ: その他）。


## Transformer commander (`auto tf`)

- `/maidmind commander auto tf [decisionTicks] [weightsFile]` disables rule/legacy-NN/NN2 commanders and enables the Transformer commander globally, or every combat arena's scoped Transformer commander when arenas are active. Defaults: `decisionTicks = 40`, `weightsFile = commander_transformer_weights.json`.
- The arena save stores `commanderType` (`rule` / `nn2` / `tf`), `tfDecisionTicks`, and `tfWeightsFile`; existing saves remain loadable and restore the selected commander when weights load successfully (falling back to the rule commander on load failure).
- The commander-layer stall breaker is gated by server config `commander_stall_breaker_enabled` and defaults to `false` (OFF), so no forced stall reposition or stalemate timeout runs unless explicitly enabled.

## Transformer commander Python sidecar

The Transformer commander can send its numeric token tensors to a persistent Python sidecar instead of running the forward pass in the JVM. Enable it in the server config (`world/serverconfig/maidmind-server.toml`):

```toml
commander_sidecar_enabled = true
commander_sidecar_host = "127.0.0.1"
commander_sidecar_port = 47113
commander_sidecar_auto_start = true
commander_sidecar_python = "py"
commander_sidecar_script = ""
commander_sidecar_timeout_ms = 1000
commander_sidecar_fallback = "java"   # or "skip"
commander_sidecar_batch_delay_ms = 5
```

Then use `/maidmind commander auto tf` as before. With `commander_sidecar_auto_start = true`, Java starts `tools/commander/tf_sidecar.py` with `ProcessBuilder` using the configured Python executable and weights file; output is appended to `run/commander_sidecar.log`. The sidecar loads the weights once and accepts length-prefixed JSON batches on localhost TCP. Requests are asynchronous: the server thread polls for results and never blocks on the socket. If the sidecar is down, fails, or exceeds the timeout, `commander_sidecar_fallback = "java"` runs the existing JVM model for that decision, while `"skip"` issues no new order that interval. Disabling the Transformer commander logs the sidecar compute and roundtrip averages alongside the existing timing summary.

To run the sidecar manually, start it before enabling `auto tf` and set `commander_sidecar_auto_start = false`:

```powershell
py tools/commander/tf_sidecar.py --weights run/commander_transformer_weights.json --host 127.0.0.1 --port 47113
```

`commander_sidecar_script` may stay empty to discover `tools/commander/tf_sidecar.py` from the server working directory and its parents. The sidecar only receives numeric token tensors and returns logits/value; Minecraft world access, action masks, and order issuance remain in Java on the logical server thread. Fixed-fixture parity is checked with:

```powershell
py tools/commander/check_sidecar_parity.py --weights run/commander_transformer_weights.json
```

## Tier-1 arena loadout (`commander_arena_loadout`, `arena ... tier1`)

- Server config `commander_arena_loadout` (`world/serverconfig/maidmind-server.toml`) selects `tier1` (default) or `default`. `tier1` gives arena/debug maids `resurrecttf:m16a1` primary + `resurrecttf:m1911` secondary (lowest gun-workbench recipe tier, normal-bullet `resurrecttf:boxrifle` ammo), with the unchanged tempered sword, shield, full army armor, 8 `resurrecttf:vantage` bandages, ammo and 4 golden apples. No beam rifle or `resurrecttf:boxenergy` is carried in `tier1`.
- Command tokens can override the preset for one arena/row: `/maidmind commander arena row tier1`, `/maidmind commander arena row default`, `/maidmind commander arena <enemy> <count> tier1` (or `default`). An explicit item id remains accepted as a primary override; `arena row` with no argument uses the configured loadout.
- Arena persistence stores `loadout`, `weapon` (primary), and `secondary` in `commander_arenas.json`; older saves without `loadout` restore as `default`. `commander_stats.json` includes cumulative `roleDestinationSpread` per-role destination offset statistics for watching movement variety.
