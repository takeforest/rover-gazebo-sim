#!/bin/bash
# ミッション3: SLAMで地図を作る (slam_toolbox + RViz)
# ローバー側ドライバが起動済みであること (rover-start.sh)
source ~/rover/env.sh
echo "slam_toolbox と RViz を起動します。"
echo "別ターミナルで ~/rover/teleop.sh を実行し、ゆっくり壁沿いに一周してください。"
ros2 launch lightrover_navigation online_sync_launch.py &
SLAM=$!
trap "kill $SLAM 2>/dev/null" EXIT INT TERM
sleep 10
rviz2 -d ~/rover/config/slam.rviz
