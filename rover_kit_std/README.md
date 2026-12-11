# ライトローバー（通常版・Raspberry Pi 4搭載）フィジカルAI講座 検証キット v0.2-std

このキットは通常版ライトローバー用です。ライトローバーE32を使う場合は、E32版キット（rover_kit_v0.1）を使ってください。
E32版との違い：robot_params.yaml の寸法（車輪60mm・後部キャスター1個）、make_world.py のキャスター構成、
course_config.yaml の ros_network 欄。スクリプトの使い方は同じです（ROS2のトピック経由で動くため）。

このキットは「通常版 検証キット実行手順書」と一緒に使います。手順書の順番どおりに進めてください。

## フォルダの中身

| フォルダ | 置き場所 | 中身 |
|---|---|---|
| `course/` | 各PCの `~/course` にコピー（発展：ロボットのRaspberry Piにもコピー可） | 受講者が使うスクリプト一式、設定、共通モジュール |
| `course/rl_common/` | （`course` と一緒に） | 学習と実機で共有する「観測の作り方」とロボットの寸法・仕様 |
| `course/tools/` | （`course` と一緒に） | 運営用の計測ツール（LiDARの仕様・向きを測る） |
| `training/` | 運営PCの `~/rover_kit/training` | 学習用スクリプト、Gazeboワールド生成、Dockerfile |
| `gas_proxy/` | Google Apps Script に貼り付け | Claude API の中継 |

## 主なファイル

| ファイル | 役割 | 使う場面 |
|---|---|---|
| course/scan_reader.py | 正面の距離を表示 | ミッション2 |
| course/place_recorder.py | 場所の名前と座標を記録 | ミッション4 |
| course/go_to_place.py | 場所の名前で走らせる | ミッション4 |
| course/llm_navigator.py | 言葉で走らせる（--offline / --no-move あり） | ミッション5 |
| course/rl_drive.py | 学習済みAIで走らせる（--dry-run あり） | ミッション7・8 |
| course/course_config.yaml | PCごとの設定（チーム名・中継URL・合言葉） | 全体 |
| course/rl_common/robot_params.yaml | ロボットの寸法・LiDAR仕様・行動（8択）の速さ・安全装置の値【要実測】 | 学習と実機 |
| course/rl_common/safety.py | 安全装置と脱出動作（v4〜。学習と実機で同じものを使う） | 学習と実機 |
| course/tools/measure_scan.py | LiDARの仕様を測る | 段階1 |
| course/tools/find_lidar_direction.py | LiDARの取り付け向きを調べる | 段階1 |
| training/train.py | 学習 | 段階3 |
| training/evaluate.py | 評価・成長動画・学習曲線 | 段階3 |
| training/sim_video.py | シミュレーション動画（sim_final.gif / .mp4、4種類の部屋） | 段階3 |
| training/run_job.py | DOKでの実行入口（学習→評価→まとめ） | 段階3 |
| training/make_world.py | Gazeboワールドを生成 | 段階3 |
| training/Dockerfile | 学習用イメージ | 段階3 |
| training/configs/*.json | チームの報酬設定の例 | 段階3 |
| gas_proxy/Code.gs | Claude API 中継 | 段階1 |

## 検証状況（v0.1）

- 簡易シミュレーター環境・評価・動画生成・LLMのオフライン解釈：作成者の環境で動作確認済み
- ROS2 / Gazebo / DOK / 実機に関わる部分：構文確認のみ。手順書の段階1〜4で実地検証する
