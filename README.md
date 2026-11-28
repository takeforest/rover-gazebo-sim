# ライトローバー（通常版）フィジカルAI講座 — Gazebo シミュレーション検証リポジトリ

講座の検証キット `rover_kit_std_v0.2` を、**Gazebo Harmonic で実際に動かして検証した記録と、修正済みのキット**です。
「どんなエラーが出て、どう対処したか」「どのコマンドで、どう確認したか」をすべて残し、実証済みの教材として使えるようにしています。

## 結論（2026年11月13日 時点）

- **Gazebo Harmonic での学習・評価・DOKの入口（run_job.py）・Dockerイメージでの実行まで、通しで動くことを確認しました。**
- ただし元のキットのままでは動きません。**キットの不具合を8件修正**しました（下の表）。DOK・WSL2でもそのまま影響する不具合なので、このリポジトリの修正版を使ってください。
- 学習の成功率は、標準設定のままでは運営基準（シミュレーターで80%以上）に**届きません**。報酬・カリキュラムの調整が必要です（`docs/04` の2章）。
- ロボット実機・ROS2・DOK・WSL2 は検証環境になかったため未検証です。

## 実機で動かす（`official-params` ブランチ）

| 文書 | 内容 |
|---|---|
| [07 PC環境構築と実機接続](docs/07_PC環境構築と実機接続.md) | **ここから読む。** PC の環境構築 → ロボットなしで練習 → 実機とつなぐ → 実機で AI を走らせる |
| [06 公式値での再学習](docs/06_公式値での再学習.md) | `robot_params.yaml` をヴイストン公式の値に直した内容と、衝突判定の距離（0.15m）の理由 |
| [05 実機での動かし方](docs/05_実機での動かし方.md) | AI をロボット（ラズベリーパイ）で動かす方式A と、PC で動かす方式B |

実機用に追加した道具：`rover_kit_std/course/tools/check_setup.py`（接続と設定をまとめて確認）、`tools/sim_robot_ros.py`（Gazebo を実機と同じ ROS2 トピックで動かす「にせの実機」）

## 修正した不具合（キット側）

| No. | 不具合 | 影響 | 修正したファイル |
|---|---|---|---|
| E3 | SDFで名前が重複（`gz sdf -k` がエラー） | 将来のGazeboで読めなくなるおそれ | `training/make_world.py` |
| E5 | 停止のたびにロボットが前に7.8°傾き、LiDARが床を「障害物」と検出 | 学習と実機のズレ（Sim2Real）の大きな原因 | `training/make_world.py`、`course/rl_common/robot_params.yaml` |
| E6 | 学習環境が `step` で止まる（10秒タイムアウトの繰り返し） | **Gazeboでの学習ができない** | `training/envs/gz_env.py` |
| E7 | 時間を進める要求が時々2秒待たされる | 学習が数倍遅くなる | `training/envs/gz_env.py` |
| E8 | 「実時間より速く」のはずが実時間と同じ速さ | 学習が約3.5倍遅い | `training/make_world.py` |
| E9 | 部屋の配置の最大23%が「障害物の中・直近からスタート」 | 学習・評価の成功率がゆがむ | `training/envs/base_env.py` |
| E12 | 重なった壁が押し合い、走行中に壁が数cm動く | 部屋の形が変わる | `training/make_world.py` |
| E13 | 高負荷時にGazeboの起動待ち（60秒）を超えて学習が止まる | DOKで並列数を増やすと起きうる | `training/envs/gz_env.py` |

変更箇所には、コード中に `【検証で変更】` とコメントを入れています。元のキットとの差分は次のコマンドで見られます。

```bash
git diff 8fe7aaa -- rover_kit_std
```

## フォルダ構成

```
rover-gazebo-sim/
├── README.md                     この文書
├── docs/
│   ├── 01_環境構築手順.md         Gazeboの入れ方（公式apt／conda-forge／Docker）
│   ├── 02_Gazebo実行手順.md       検証済みの実行手順（ステップ1〜7、「こうなればOK」付き）
│   ├── 03_エラーと対処の記録.md   出たエラーと対処（E1〜E12）
│   ├── 04_検証結果と要調整事項.md 合否・学習の成功率・速さ・実機パラメータの候補
│   └── original/                 元の手順書（受講者向け・運営向け、変更なし）
├── rover_kit_std/                検証キット（修正版）
│   ├── course/                   受講者PC用スクリプト（今回は未変更。robot_params.yaml に1項目追加）
│   ├── training/                 学習（Gazebo）。Dockerfile.conda を追加
│   └── gas_proxy/                Claude API 中継（未変更）
└── tools/                        検証用スクリプト（傾き、LiDARの向き、接触、壁のずれ、GUI観察 など）
```

## まず動かす（最短手順・conda-forge版）

詳しくは `docs/01` と `docs/02` を見てください。ここでは最短の流れだけ示します。

```bash
mkdir -p ~/mm && curl -sSL https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.9.0-0.tar.bz2 | tar -xj -C ~/mm bin/micromamba
```

```bash
export MAMBA_ROOT_PREFIX=~/mm/root && ~/mm/bin/micromamba create -y -n gz -c conda-forge python=3.12 gz-harmonic gz-sim8 gz-transport13 gz-msgs10 mesa-llvmpipe "pytorch=*=cpu*" "numpy<2.3" pyyaml matplotlib pillow
```

```bash
eval "$(~/mm/bin/micromamba shell hook -s bash)" && micromamba activate gz && export __EGL_VENDOR_LIBRARY_DIRS=$CONDA_PREFIX/share/glvnd/egl_vendor.d:/usr/share/glvnd/egl_vendor.d
```

```bash
pip install stable-baselines3==2.4.1 gymnasium==1.0.0
```

```bash
cd rover_kit_std/training && python make_world.py && python train.py --config configs/standard.json --backend gz --total-steps 6000 --n-envs 2 --out outputs/gz_test
```

`[学習] 完了。` と出れば、Gazebo上でAIの学習が回っています。

## 検証環境

| 項目 | 内容 |
|---|---|
| OS | Ubuntu 24.04.5 LTS（x86_64）、クラウド上のコンテナ |
| CPU / メモリ / GPU | 4コア / 16GB / なし（LiDARの描画はCPU：Mesa llvmpipe） |
| Gazebo | Harmonic（gz-sim 8.10.0、gz-transport 13.5.0、gz-msgs 10.3.2）conda-forge版 |
| Python | 3.12.16、PyTorch 2.14.1（CPU）、stable-baselines3 2.4.1、gymnasium 1.0.0、numpy 2.2.6 |
| Docker | 29.9.2 |

## 元の教材について

- `docs/original/` に、元の「受講者手順書（B-1・B-2）」「運営向け事前検証・環境構築手順書」（Markdown版）を変更せずに置いています。
- 元のzipに含まれていた `めも.docx` は、個人の連絡先やパスワードが書かれていたため、このリポジトリには入れていません。
  そこに残っていた実機のログ（LiDARの機種・周期・取り付け位置）は、`docs/04` の4章に必要な部分だけ整理しました。
