#!/bin/bash
# ミッション4: Nav2で自律走行  使い方: ./4-nav2.sh [地図名]
# 注意1: launch_base:=false が必須。true だとPC側でLiDAR/モーターを起動しようとして失敗する。
# 注意2: Nav2の速度出力は remapping により /cmd_vel ではなく /rover_twist に出る。
# 注意3: AMCLに初期位置を与えるまで map->odom が出ず、ゴールを出しても何も起きない。
source ~/rover/env.sh
NAME="${1:-arena}"
MAP=~/maps/"$NAME".yaml
[ -f "$MAP" ] || { echo "地図がありません: $MAP"; ls ~/maps/ 2>/dev/null; exit 1; }

echo "=== 地図の事前チェック ==="
bash ~/rover/4-check-map.sh "$NAME" || exit 1
echo ""
read -p "この地図で続行しますか？ Enter で続行 / Ctrl+C で中止: "

echo "=== Nav2 起動 ==="
ros2 launch lightrover_navigation lightrover_navigation.launch.py \
    map:="$MAP" launch_base:=false launch_rviz:=false &
NAV=$!
trap "kill $NAV 2>/dev/null" EXIT INT TERM
sleep 18

echo ""
echo "=============================================="
echo " RViz を起動します。必ずこの順番で操作してください"
echo ""
echo " 1) [2D Pose Estimate] をクリック"
echo "    → 地図上のロボットの実際の位置をクリックし、"
echo "      向いている方向へドラッグして離す"
echo "    → 赤いLiDARの点が地図の黒い線と重なればOK"
echo ""
echo " 2) それから [Nav2 Goal] で行き先を指定"
echo ""
echo " ※ 1 を飛ばすと、2 を押しても何も起きません"
echo "=============================================="
rviz2 -d ~/rover/config/nav2.rviz
