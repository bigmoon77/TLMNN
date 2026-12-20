# Commander コマンド機能表

前提: 権限レベル2。対象メイド指定が無いコマンドは、実行位置から64ブロック以内の最寄りメイドが対象。
描画トグルはJキー（既定ON）。

| コマンド | 機能 | 備考 |
|---|---|---|
| `/maidmind commander move <dx> <dy> <dz> [durationTicks]` | 最寄りメイドへ相対座標のMOVE命令 | 既定200ティック。目的地は発行時点で絶対座標に固定 |
| `/maidmind commander hold` | 最寄りメイドへHOLD命令 | 自分の所有する移動目標だけ解除しnavigation停止。既存AIの生存判断は止めない |
| `/maidmind commander clear` | 最寄りメイドの命令を解除 | 状態はCLEARED |
| `/maidmind commander status` | 全命令の状態表示 | 種別・状態・期限・中断回数。状態: ACCEPTED/EXECUTING/COMPLETED/EXPIRED/CLEARED/INTERRUPTED/TARGET_LOST/MAID_UNAVAILABLE |
| `/maidmind commander spawn` | 実行位置にデバッグ用メイドを生成 | 固定オーナーUUID・ホームモードON・永続化・MaidWorldData登録 |
| `/maidmind commander arena` | 囲いアリーナ初期化 | 81x81石床＋高さ60ガラス壁・ガラス天井、メイド3体vsゾンビ2体、夜に設定 |
| `/maidmind commander arena row [weaponItemId]` | TF敵種別ごとのアリーナ行を作成 (+X方向に90ブロック間隔) | tm11/tm18/tm26a/tm26b/tm26c の5種、各メイド3体vs敵2体、個別の指揮官・エピソードループ・永続化。`auto on`で全件有効、`arena stop`で全停止 |
| `/maidmind commander auto on` | ルール指揮官を開始 | 40ティックごとに判断。敵32ブロック以内でATTACK、体力35%未満は退避、敵なしはrally隊形。判断はrun/commander_trajectory.jsonlへ記録 |
| `/maidmind commander auto nn` | NN指揮官を開始 | run/commander_weights.jsonの重みで推論。現状は移動指示のみ（ATTACKは出せない） |
| `/maidmind commander auto off` | 自動指揮を停止 | ルール／NN両方止まる |

## 命令の種類（内部）

| 種別 | 意味 | 実行層の処理 |
|---|---|---|
| MOVE | 目的地へ移動 | WALK_TARGET橋渡し＋navigation直接駆動。既存AI上書き時は中断記録して再主張 |
| ATTACK | 指定対象を攻撃 | TLM attackタスク＋ATTACK_TARGET設定、追跡移動と打撃を直接駆動 |
| HOLD | その場で待機 | 所有分の移動目標解除＋navigation停止 |
| CLEAR | 命令解除 | 所有分のみ解除 |

## 役割（role、描画色に使用）

| role | 意味 | 描画 |
|---|---|---|
| engage | 交戦 | 目標と担当メイドを同色枠＋ray |
| retreat | 後退 | メイドと目的地をオレンジ |
| rally | 集合 | 目的地マーカー緑 |
| manual | 手動命令 | 白 |
