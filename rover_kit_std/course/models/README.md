# 学習済みAI（`final.zip`）

`rl_drive.py` は、何も指定しなければ このフォルダの `final.zip` を使います。

## いま入っている AI：`official01`

| 項目 | 内容 |
|---|---|
| ブランチ | `official-params`（`robot_params.yaml` をヴイストン公式の値に直した版。docs/06） |
| 学習に使った設定 | `official01/robot_params_used.yaml`（`rl_common/robot_params.yaml` と同じ）、`official01/team_config.json`（`configs/standard.json`） |
| 主な値 | LiDAR 10Hz・向き −90°、車輪の間隔 0.143m、行動3つ（前進・その場で左旋回・右旋回 0.2rad/s）、衝突判定 0.15m |
| 学習 | Gazebo Harmonic、4並列、30万ステップ（約65分、CPU 4コア・GPUなし） |
| 学習中の成功率（最後の100回） | 75%（カリキュラム段階2まで到達） |
| 評価：学習と同じ種類の部屋（最終段階・障害物3個、50回） | **成功 26・衝突 22・時間切れ 2（52%）** |
| 評価：一度も見ていない種類の部屋（細長い・障害物7個、50回） | 成功 1・衝突 49（2%） |
| ROS2 経由の確認（`tools/sim_robot_ros.py`、LiDAR −90°取り付け、`rl_drive.py`） | 8回中 **ゴール到達 6・時間切れ 2・衝突 0**（時間切れ1回は、安全装置が働き続けて動けなくなった） |
| ファイルの SHA-256（先頭16文字） | `3731fb98a1d7b881` |

学習曲線：`official01/learning_curve.png`、完成時の走り：`official01/growth_3_final.gif`

## 注意

- **`rl_common/robot_params.yaml` を変えたら、この AI は使えません**（観測や行動の意味が変わるため）。学習し直してください。
  例外は、実機でしか使わない `lidar.yaw_offset_deg` と `lidar.reverse` です。
- 未知の部屋（狭い・障害物が多い）はほとんど成功しません。実機では、まず **障害物のない広い場所・近いゴール** から試してください。
- 別の AI を使うときは `python3 ~/course/rl_drive.py --goal 前 左 --model 別のAI.zip` のように指定します。
