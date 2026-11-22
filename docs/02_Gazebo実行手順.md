# 02 Gazebo 実行手順（検証済みの順番）

「01_環境構築手順.md」で環境を作ったあと、この順番で進めます。各ステップに「こうなればOK」を書いています。
コマンドはすべて検証環境で実行し、結果を確認したものです（数値は検証環境：CPU 4コア・GPUなし）。

最初に、環境を有効にしておきます（方法Bの場合）。

```bash
gzenv
```

方法Aの場合は `source ~/venvs/gz/bin/activate` です。

| ステップ | やること | 目安の時間 |
|---|---|---|
| 1 | 簡易シミュレーターで学習の仕組みを確認 | 1分 |
| 2 | Gazeboのワールドを作って起動する | 1分 |
| 3 | ロボットを手で動かし、傾き・LiDARを確認 | 2分 |
| 4 | 学習環境（GzRoverEnv）の動作確認 | 2分 |
| 5 | Gazeboで学習・評価 | 5分〜 |
| 6 | DOKの入口（run_job.py）で一括実行 | 3分〜 |
| 7 | GUIでAIの走りを見る | 2分 |
| 8 | 並列学習の様子を動画にする | 20分〜 |

---

## ステップ1：簡易シミュレーターで学習の仕組みを確認

Gazeboを使わない2Dの簡易シミュレーターで、学習→評価→動画作成の流れが動くかを確かめます。

```bash
cd ~/rover-gazebo-sim/rover_kit_std/training
```

```bash
python train.py --config configs/standard.json --backend kinematic --total-steps 30000 --out outputs/test
```

**こうなればOK：** `[学習] 2000 ステップ 成功率 …` が流れ、最後に `[学習] 完了。保存先: outputs/test`（検証時 約20秒）。

```bash
python evaluate.py --run outputs/test --backend kinematic --episodes 20
```

**こうなればOK：** `success_rate_training_rooms` などが表示され、`outputs/test` に `growth_1_early.gif` 〜 `growth_3_final.gif`、`learning_curve.png`、`summary.json` ができる。
30,000ステップはお試しなので、成功率が低くて正常です。

---

## ステップ2：Gazeboのワールドを作って起動する

```bash
python make_world.py
```

```bash
gz sdf -k world.sdf
```

**こうなればOK：** `作成しました: …/world.sdf` と `Valid.`
（修正前のキットでは `Non-unique names detected` が出ます → エラー記録 E3）

画面なしで起動し、LiDARが届くか確認します。

```bash
timeout 40 gz sim -s --headless-rendering -r -v 3 world.sdf > /tmp/gz.log 2>&1 &
```

15秒ほど待ってから実行します。

```bash

```

```bash
gz topic -e -t /scan -n 1 | grep -E "count|angle_step"
```

**こうなればOK：** トピック一覧に `/scan`、`/cmd_vel`、`/odom`、`/model/rover/pose` があり、`/scan` は `count: 360`。

**うまくいかないとき：** `/scan` が出ない、Gazeboが `Segmentation fault` で終わる場合は描画の問題です。

```bash
grep -E "Err|fault" /tmp/gz.log
```

```bash
grep -iE "exception|error" ~/.gz/rendering/ogre2.log
```

`Unable to load Ogre Plugin` や `eglQueryDeviceStringEXT not found` が出ていたら、エラー記録 E4・E11 の対処をします。

---

## ステップ3：ロボットを手で動かし、傾き・LiDARの向きを確認

リポジトリ直下に移動します。

```bash
cd ~/rover-gazebo-sim
```

### 3-1. 傾きと床の誤検知

前進・停止・旋回をさせ、本体の傾きとLiDARが床を拾っていないかを見ます。

```bash
python tools/check_tilt.py rover_kit_std/training/world.sdf
```

**こうなればOK：** 最後に `最大傾き: 0.04°` のような2°未満の値。走行中に `LiDAR有効点` が0のまま（壁は遠くに置いてあるので何も見えないのが正しい）。
（修正前のキットでは停止のたびに約7.8°傾き、何もない前方0.7mに「物」が見えます → エラー記録 E5）

### 3-2. LiDARの向き（前・左・右・後ろ）

```bash
python tools/gz_direction_check.py
```

**こうなればOK：** 4方向すべて `OK`、最後に `結果: すべてOK`。距離は約0.39m（箱の手前の面までの距離0.40m）。

### 3-3. 壁・箱にぶつかると止まるか／壁が動かないか

```bash
python tools/check_contact.py
```

```bash
python tools/check_wall_drift.py
```

**こうなればOK：** 壁・箱とも `止まった（OK）`。壁の最大移動量が1cm未満（検証時 0.01cm）。
（修正前のキットでは壁が20秒で約3cm動きます → エラー記録 E12）

---

## ステップ4：学習環境（GzRoverEnv）の動作確認

学習で使う環境クラスを1つだけ作り、`reset` と `step` が回るかを見ます。

```bash
python tools/gz_env_smoke.py
```

**こうなればOK：** 3エピソード分の表示が出て、最後に `OK`。`step/s` が10以上（検証時 約24 step/s）。
（修正前のキットでは `reset` の後で止まります → エラー記録 E6〜E8）

---

## ステップ5：Gazeboで学習・評価

### 5-1. 短い学習（動作確認）

```bash
cd ~/rover-gazebo-sim/rover_kit_std/training
```

```bash
python train.py --config configs/standard.json --backend gz --total-steps 6000 --n-envs 2 --out outputs/gz_test
```

**こうなればOK：** `[学習] 2000 ステップ …` が約45秒ごとに出て、`[学習] 完了。`（検証時 2〜2.5分、最後の成功率 13〜21%）。
成功率は、並列で動くシミュレーターの処理順のわずかな違いで、実行ごとに多少変わります。

参考：4並列・4万ステップ学習したときの学習曲線（Gazebo）。破線はカリキュラムの段階が上がった時点です。

![Gazeboでの学習曲線](images/learning_curve_gz_40k.png)

`--n-envs` は同時に動かすGazeboの数です。CPUコア数を目安にします。検証時の速さは次のとおりです。

| 並列数 | 速さ（step/s） | 30万ステップの所要時間（見込み） |
|---|---|---|
| 1 | 約24 | 約3.5時間 |
| 2 | 約43 | 約2時間 |
| 4（4コアで） | 約55〜60 | 約1.5時間 |

### 5-2. Gazeboで評価

```bash
python evaluate.py --run outputs/gz_test --backend gz --episodes 10
```

**こうなればOK：** `summary.json`・成長動画3本・学習曲線ができる（検証時 約30秒）。

---

## ステップ6：DOKの入口（run_job.py）で一括実行

DOKでは `run_job.py` が「ワールド作成 → 学習 → 評価 → zip作成」をまとめて行います。環境変数で設定を渡します。

```bash
BACKEND=gz TOTAL_STEPS=4000 N_ENVS=2 EVAL_EPISODES=5 OUTPUT_DIR=$PWD/outputs/job CONFIG_JSON="$(cat configs/weak_collision_example.json)" python run_job.py
```

**こうなればOK：** `[ジョブ] 完了 2.0 分。結果: …/weak_collision_example_results.zip`。

Dockerで同じことをする場合は「01_環境構築手順.md」の C-3 を参照してください。

---

## ステップ7：GUIでAIの走りを見る

学習済みのAIを、Gazeboの画面で走らせて観察します。講座で「AIが仮想空間でどう走るか」を見せるのにも使えます。

```bash
cd ~/rover-gazebo-sim
```

```bash
python tools/gz_watch.py --run rover_kit_std/training/outputs/gz_test --episodes 3
```

**こうなればOK：** Gazeboの画面が開き、上から見た部屋（灰色の壁と白い箱）の中で青いロボットが動く。ターミナルに各エピソードの結果（成功／衝突／時間切れ）が出る。

![GazeboのGUIでAIの走りを観察](images/gazebo_gui.png)

壁は長さ3.2mの板を部屋の大きさに合わせて並べているので、部屋の外側にはみ出して「井」の字に見えます（内側の四角が部屋）。

赤い円がゴール（半径20cm）です。この目印はGUIにだけ表示され、LiDARには映りません（学習に影響しないことを確認済み）。

- 速く再生：`--speed 3`
- 見せたい部屋を指定：`--seeds 1053,1109,1110`（部屋の番号。同じ番号なら同じ部屋・同じスタートとゴール）
- 画面を動画で保存：`--record run.mp4`（`sudo apt-get install -y ffmpeg xdotool` が必要。conda の ffmpeg は画面の取り込みに対応していないため、システムの `/usr/bin/ffmpeg` を使う）
- 途中経過のAIを見る：`--model snap_early`（学習初期）、`--model snap_mid`（中盤）
- 画面のないサーバーで画像だけ保存する場合：

```bash
Xvfb :99 -screen 0 1280x800x24 &
```

```bash
DISPLAY=:99 python tools/gz_watch.py --run rover_kit_std/training/outputs/gz_test --episodes 2 --screenshot ~/shots
```

（`sudo apt-get install -y xvfb imagemagick` が必要）

画面のないサーバーで動画を作る例（検証時に作成した動画：[videos/gazebo_ai_run.mp4](videos/gazebo_ai_run.mp4)、100万ステップ学習したAIが3部屋ともゴールに到達）：

```bash
DISPLAY=:99 python tools/gz_watch.py --run rover_kit_std/training/outputs/kin1m_fix --seeds 1053,1109,1110 --record docs/videos/gazebo_ai_run.mp4
```

**うまくいかないとき：**

| 症状 | 原因 | 対処 |
|---|---|---|
| `Unknown input format: 'x11grab'` | conda 環境の ffmpeg が使われた | システムの ffmpeg を入れる（ツールは `/usr/bin/ffmpeg` を優先して使う） |
| 画面にツールチップが映り込む | マウスカーソルがボタンの上にある | `xdotool` を入れる（ツールが自動でカーソルを移動する） |
| 同じ部屋でも結果が前回と少し違う | GUI表示中のCPU負荷による処理タイミングの揺らぎ | 正常。成功率は `evaluate.py`（GUIなし）で測る |

**クラウドなど離れたマシンの画面をブラウザで見る方法（参考・未検証）**：仮想ディスプレイを VNC で中継する方法（`x11vnc` と `novnc`）があります。
ただし、マシン上のサービスをネットワークに公開することになるため、組織のセキュリティ方針を確認してから使ってください。今回の検証環境では権限の確認により実施していません。

---

## 補足：簡易シミュレーターとGazeboの差を確かめる（sim-to-sim）

同じAIを、簡易シミュレーターとGazeboで、同じ部屋・同じスタートとゴールで走らせて比べます。

```bash
python tools/sim2sim_eval.py rover_kit_std/training/outputs/test 30
```

検証時（すべての修正を入れた後）：

```
== 簡易シミュレーターで30万ステップ学習したAI
ドメインランダム化=なし:  kinematic 成功  6/30 衝突 24 時間切れ  0  |  gz 成功  6/30 衝突 24 時間切れ  0
ドメインランダム化=あり:  kinematic 成功  3/30 衝突 25 時間切れ  2  |  gz 成功  3/30 衝突 27 時間切れ  0
== Gazeboで4万ステップ学習したAI
ドメインランダム化=なし:  kinematic 成功  2/30 衝突 28 時間切れ  0  |  gz 成功  2/30 衝突 28 時間切れ  0
ドメインランダム化=あり:  kinematic 成功  1/30 衝突 29 時間切れ  0  |  gz 成功  1/30 衝突 29 時間切れ  0
```

エピソードごとの長さは1〜2ステップずつ違い（別々に計算している）、結果はほぼ一致しました。
学習の進み方も、4万ステップ時点で 簡易シミュレーター 52%（段階1）／Gazebo 55%（段階1）とほぼ同じでした。
**Gazeboのロボットモデルの動きは、簡易シミュレーターとよく一致している**と言えます。
（評価は最終段階＝箱6個で行うため、学習量が少ないAIの成功率は低く出ます。）

---

## ステップ8：並列学習の様子を動画にする

学習（`train.py`、Gazebo・4並列）を実際に動かしながら、4つのGazeboそれぞれの様子を2×2に並べて録画します。
上部には「学習ステップ数・成功率（直近100回）・カリキュラム段階」が表示され、AIが上達していく様子が分かります。
講座の「AIはクラウドの中で何十万回も試して育つ」の説明に使えます。

準備（初回のみ）：

```bash
sudo apt-get install -y xvfb ffmpeg fonts-noto-cjk
```

録画（リポジトリ直下で。画面は不要。仮想ディスプレイはツールが自動で用意します）：

```bash
python tools/record_parallel_training.py --n-envs 4 --total-steps 24000 --out parallel_training.mp4
```

**こうなればOK：** `[録画] 見つかった環境: {0: …, 1: …, 2: …, 3: …}`、`[録画] 開始`、学習ログ、`[録画] 保存しました` の順に出る。

早送り版（8倍速）を作る：

```bash
/usr/bin/ffmpeg -i parallel_training.mp4 -vf "setpts=PTS/8" -r 30 -an parallel_training_x8.mp4
```

しくみ：

- 学習用の Gazebo は環境ごとに別の通信区画（`GZ_PARTITION=rover_<プロセス番号>_<環境番号>`）で動いている。ツールはそれを探して、区画ごとに GUI をつなぐ。
- GUI は環境ごとに専用の仮想ディスプレイ（Xvfb）に1つずつ表示し、`ffmpeg` で全画面を同時に取り込んで合成する。
- ゴールの赤い円は、環境変数 `ROVER_SHOW_GOAL=1` のときだけ `gz_env.py` がGUIへ送る目印（ツールが自動で設定。LiDARには映らない）。
- 録画用の GUI 設定は `tools/gui_topview.config`（3D表示だけ・真上から見下ろす）。

検証時に作成した動画（4並列・24,000ステップ・録画22分。学習の成功率は 0% → 51%、17,328ステップでカリキュラム段階1に上がり障害物が登場）：

- [videos/parallel_training_x8.mp4](videos/parallel_training_x8.mp4)：学習全体の8倍速（約2分46秒）
- [videos/parallel_training_before_after.mp4](videos/parallel_training_before_after.mp4)：学習のはじめ30秒と終わり30秒（等速）

**注意：** GPUがない場合、GUIの描画にもCPUを使うため、学習は録画しないときの約半分の速さになります（検証時：4並列で約25 step/s。録画なしは約57 step/s）。

**うまくいかないとき（検証で出たもの）：**

| 症状 | 原因 | 対処（ツールに反映済み） |
|---|---|---|
| `見つかった環境: {}` で GUI が出ない | `gz` コマンド（Ruby製）は起動後にコマンドラインを1つの文字列に書き換えるため、引数ごとに区切って探すと見つからない | コマンドライン全体の文字列で `gz sim -s` を探す |
| 4つの GUI が左上に重なる | 仮想ディスプレイにはウィンドウマネージャーがなく、GUI設定の位置指定が効かない | 環境ごとに専用の仮想ディスプレイを使う |
| `xdotool` で並べ直すと GUI が黒くなる・元に戻る | 描画中のウィンドウを後から動かすと表示が不安定になる | 同上（ウィンドウを動かさない） |

