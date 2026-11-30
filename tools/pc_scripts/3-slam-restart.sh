#!/bin/bash
# ミッション3: 地図を作り直す
# slam_toolbox には地図リセットのサービスが無いため、ノードごと作り直す。
# オドメトリも 0 に戻すため、ローバー側ドライバも再起動する。
source ~/rover/env.sh

echo "=============================================="
echo " 地図を作り直します"
echo " ローバーをスタート位置に、同じ向きで置いてください"
echo "=============================================="
read -p " 置けたら Enter（中止は Ctrl+C）: "

echo "[1/4] 走行停止 + SLAM/RViz 終了"
for i in 1 2 3; do
  timeout 5 ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist \
    '{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}' >/dev/null 2>&1
done
pkill -f sync_slam_toolbox_node 2>/dev/null
pkill -f online_sync_launch 2>/dev/null
pkill -x rviz2 2>/dev/null
sleep 3

echo "[2/4] ローバー側ドライバ再起動（オドメトリを0に戻す）"
bash ~/rover/rover-start.sh

echo "[3/4] 探索の再構築"
ros2 daemon stop >/dev/null 2>&1; sleep 2; ros2 daemon start >/dev/null 2>&1; sleep 14
timeout 30 ros2 topic list 2>&1 | grep -E "^/scan$|^/odom$|^/cmd_vel$" || echo "  !! トピックが見えません"

echo "[4/4] SLAM + RViz 起動"
echo "  別ターミナルで ~/rover/teleop.sh を実行して、ゆっくり走らせてください"
exec bash ~/rover/3-slam.sh
