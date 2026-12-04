#!/bin/bash
# ミッション3: 地図を保存する   使い方: ./3-save-map.sh arena
source ~/rover/env.sh
NAME="${1:-arena}"
mkdir -p ~/maps
ros2 run nav2_map_server map_saver_cli -f ~/maps/"$NAME"
echo "--- saved ---"
ls -l ~/maps/"$NAME".pgm ~/maps/"$NAME".yaml 2>/dev/null || echo "保存に失敗しました(SLAMが動作中か確認)"
