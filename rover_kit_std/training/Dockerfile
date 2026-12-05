# ============================================================
# 学習用 Docker イメージ（DOK で動かす）
#   作り方（キットの一番上のフォルダで実行）:
#     docker build -f training/Dockerfile -t rover-train:v1 .
#   中身: Ubuntu 24.04 + Gazebo Harmonic + Python学習ライブラリ + 学習スクリプト
#   ROS2 は入れない（学習には不要。Gazeboと直接通信する）
# ============================================================
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    GZ_RENDER=cpu \
    PYTHONUNBUFFERED=1

# 1) 基本ツールと日本語フォント（動画の文字用）
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl gnupg lsb-release \
      python3 python3-venv python3-pip \
      libegl1 libgl1 libgles2 \
      fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

# 2) Gazebo Harmonic（公式リポジトリから）とPython用の通信ライブラリ
RUN curl -fsSL https://packages.osrfoundation.org/gazebo.gpg -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" \
       > /etc/apt/sources.list.d/gazebo-stable.list \
    && apt-get update && apt-get install -y --no-install-recommends \
       gz-harmonic python3-gz-transport13 python3-gz-msgs10 \
    && rm -rf /var/lib/apt/lists/*

# 3) Python仮想環境（Gazeboの通信ライブラリを使えるよう --system-site-packages）
RUN python3 -m venv --system-site-packages /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY training/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# 結果の置き場所（高火力DOKがタスク終了後にダウンロードできるようにする場所）。
# DOK から SAKURA_ARTIFACT_DIR が空で渡されることがあり（SO-101 講座の実機検証で確認）、
# OUTPUT_DIR も入れ忘れると run_job.py は ./outputs に書き、結果を受け取れない。
# このフォルダがあれば run_job.py は /opt/artifact を使う。
# スクリプトを直すたびに作り直されないよう、COPY より前に置く。
RUN mkdir -p /opt/artifact

# 4) 学習スクリプトと共通モジュール
COPY course/rl_common /app/rl_common
COPY training /app/training
WORKDIR /app/training
ENV PYTHONPATH=/app:/app/training

CMD ["python", "run_job.py"]
