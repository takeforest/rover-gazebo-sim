#!/bin/bash
# ミッション2: RVizでLiDARの点を見る
# 注意: YDLiDAR は BEST_EFFORT で配信するため、RViz既定(RELIABLE)のままだと
#       一切表示されない。~/rover/config/ の修正済み設定を使うこと。
source ~/rover/env.sh
echo "RViz起動中(CPU描画のため20-30秒)... 赤い点の輪が見えればOK"
exec rviz2 -d ~/rover/config/ydlidar.rviz
