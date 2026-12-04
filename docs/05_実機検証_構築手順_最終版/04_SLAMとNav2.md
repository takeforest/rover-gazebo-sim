# 04. SLAM と Nav2（ミッション3・4 相当）

## 重要：公式 launch は PC/実機の分離構成では使えません

Vstone の `lightrover_slam.launch.py` は、**LiDAR ドライバ本体を内包**しています。

```python
return LaunchDescription([
    driver_node,        # ← ydlidar_ros2_driver_node（実機のハードウェア）
    tf2_node,
    static_tf_base_to_footprint,
    slam_node,          # slam_toolbox
    rviz2_node,
])
```

これは **全ノードを Raspberry Pi 上で動かす Vstone 標準の設計**です。
講座の「PC が画面表示・地図作成、ロボットがドライバ」という分担では、そのままでは使えません。

**分離して使います。**

| 動かす場所 | 起動するもの |
|---|---|
| ロボット | `lightrover_ros nav_base.launch.py`（LiDAR + 車輪 + オドメトリ） |
| PC | `lightrover_navigation online_sync_launch.py`（slam_toolbox のみ）+ RViz |

`online_sync_launch.py` は slam_toolbox 単体を起動するので、分離構成にそのまま使えます。

## ミッション3：SLAM で地図を作る

### 起動（ターミナル3枚）

**ターミナル① — SLAM と RViz（開いたまま）**

```bash
ros2 launch lightrover_navigation online_sync_launch.py &
sleep 10
rviz2 -d <修正済みの slam.rviz>
```

**ターミナル② — 走らせる（開いたまま）**

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard \
  --ros-args -p speed:=0.08 -p turn:=0.5
```

**ターミナル③ — 地図を保存**

```bash
mkdir -p ~/maps
ros2 run nav2_map_server map_saver_cli -f ~/maps/arena
```

### SLAM が依存する TF（起動前に確認）

```bash
ros2 run tf2_ros tf2_echo odom base_link
ros2 run tf2_ros tf2_echo base_footprint base_link
ros2 run tf2_ros tf2_echo map odom        # SLAM 起動後に出る
```

3つとも変換が取得できれば正常です。

### 地図をきれいに作るコツ

- **とにかくゆっくり走らせる**
- **まずスタート地点でその場を左右に旋回**し、開始位置の周囲を確実に記録する
- 壁に沿って一周し、**スタート位置へ戻る**
- 曲がる前に一度止まる
- 灰色（未知）が残っている所へ寄り道する
- **3m × 4m 程度**の範囲を目標にする

### 警告メッセージについて

```
maximum laser range setting (30.0 m) exceeds the capabilities of the used Lidar (12.0 m)
```

Vstone の SLAM 設定が 30m 想定ですが、YDLiDAR X2 の実力は 12m です。
slam_toolbox が自動的に制限するため、**動作に影響はありません。**

## 地図を作り直す方法

**slam_toolbox には地図をリセットするサービスがありません**
（`clear_changes` / `clear_queue` は対話補正とスキャン待ち行列用で、地図の全消去ではありません）。
ノードを再起動します。

1. ロボットを**スタート位置に同じ向きで**置く
2. ターミナル① を `Ctrl + C`
3. **ロボット側のドライバも再起動**してオドメトリを 0 に戻す
4. SLAM を起動し直す

### なぜドライバまで再起動するのか

SLAM の地図原点は「起動時点のロボット位置」に置かれます。オドメトリを引き継いだまま
SLAM だけ再起動すると、**地図の原点が前回の走行分ずれた位置**に作られます。

## 地図の検査 ← 必ず実施してください

保存した地図が Nav2 に使えるか、**Nav2 を起動する前に**確認します。

```bash
cat ~/maps/arena.yaml
```

```yaml
image: arena.pgm
resolution: 0.050
origin: [0.369, -1.535, 0]    # 地図の左下隅の座標
```

地図の有効範囲は次式で求まります。

```
x の範囲 = origin_x  〜  origin_x + 幅セル数  × 0.05
y の範囲 = origin_y  〜  origin_y + 高さセル数 × 0.05
```

### 不合格となる条件

| 条件 | 理由 |
|---|---|
| **実寸が 2m 四方未満** | Nav2 で指定できる目的地がほとんど無い |
| **原点 (0,0) が地図の範囲外** | ロボットの開始位置が地図に無く、`2D Pose Estimate` を指定できない |
| **未知領域が 35% 超** | 経路計画が通らない |

**本検証での失敗例：**

```
サイズ    : 23 x 37 セル = 1.15 m x 1.85 m
x の範囲  : 0.369 〜 1.519 m     ← 原点 0.0 が範囲外
空間/壁/未知 : 57.8% / 16.5% / 25.7%
```

狭すぎるうえに、**ロボットの開始位置が地図の外**にありました。これは
「スタート地点の周囲を記録せずに走り出した」ことが原因です。作り直しが必要でした。

### 地図を画像で確認する

```bash
python3 - <<'PY'
from PIL import Image
im = Image.open('/home/<user>/maps/arena.pgm').convert('L')
w, h = im.size
im.resize((w*20, h*20), Image.NEAREST).save('/mnt/c/Users/<user>/Downloads/arena_map.png')
print(f"{w} x {h} セル = {w*0.05:.2f} m x {h*0.05:.2f} m")
PY
```

白 = 通れる空間 / 黒 = 壁 / 灰 = 未知

## ミッション4：Nav2 で自律走行

### 起動 ← `launch_base:=false` が必須です

```bash
ros2 launch lightrover_navigation lightrover_navigation.launch.py \
    map:=$HOME/maps/arena.yaml launch_base:=false launch_rviz:=false &
sleep 15
rviz2 -d <修正済みの nav2.rviz>
```

**`launch_base:=false` を指定しないと、PC 側で LiDAR とモーター制御を起動しようとして失敗します。**
この引数は公式 launch に用意されているため、カスタム launch を作る必要はありません。

### 操作手順 ← 順序が重要です

1. RViz 上部の **`2D Pose Estimate`** を押す
2. 地図上のロボットの実際の位置をクリックし、**向いている方向へドラッグして離す**
3. **赤い LiDAR の点が地図の黒い線と重なることを確認**
4. RViz 上部の **`Nav2 Goal`** で行き先を指定

**1〜3 を飛ばすと、4 を押しても何も起きません。**

### 「Nav2 Goal を押しても動かない」ときの診断

まず **TF ツリーに `map` フレームがあるか**を確認します。

```bash
ros2 run tf2_ros tf2_monitor
```

```
Frames:
  base_footprint
  base_link
  laser_frame
                  ← map が無い = AMCL が自己位置を確定していない
```

`map` が無い場合、`2D Pose Estimate` が未実施か失敗しています。

```bash
ros2 run tf2_ros tf2_echo map base_footprint
```

これで変換が取得できれば、自己位置は確定しています。

### 起動時のメッセージについて

```
Timed out waiting for transform from base_footprint to map to become available,
tf error: Invalid frame ID "map" ... frame does not exist
```

**これは正常です。** `2D Pose Estimate` で初期位置を与えるまで `map` フレームは確定しません。

### Nav2 の速度指令の経路

Nav2 の出力は **`/cmd_vel` ではなく `/rover_twist`** に出ます。remapping がこうなっているためです。

```
controller_server : cmd_vel → cmd_vel_nav
velocity_smoother : 入力 cmd_vel_nav → 出力 cmd_vel_smoothed → /rover_twist
```

`pos_controller` は両方を購読しているため、配線としては正常です。
**デバッグ時に `/cmd_vel` の publisher が 0 でも異常ではありません。**

### Nav2 のパラメータ（確認済み・調整不要）

| 項目 | 値 |
|---|---|
| `max_vel_x` | 0.13 m/s |
| `max_speed_xy` | 0.11 m/s |
| `robot_radius` | 0.09 m |
| フレーム | `map` / `odom` / `base_footprint` |

このローバー用に適切に調整されています。
