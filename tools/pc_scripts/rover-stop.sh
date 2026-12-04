#!/bin/bash
# ローバーを停止させる(速度0を送ってからノードを落とす)
source ~/rover/env.sh
echo "sending stop..."
for i in 1 2 3; do
  timeout 5 ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist \
    '{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}' >/dev/null 2>&1
done
ssh $SSHOPT $ROVER 'bash -s' <<'REMOTE'
pkill -f "install/ydlidar_ros2_driver/lib/" 2>/dev/null
pkill -f "install/lightrover_ros/lib/lightrover_ros/" 2>/dev/null
pkill -f "ros2 launch lightrover_ros" 2>/dev/null
pkill -x static_transform_publisher 2>/dev/null
sleep 2
echo "残存:"
ps -eo args --no-headers | grep -E "install/(ydlidar_ros2_driver|lightrover_ros)/lib" | grep -v grep | head -3 || echo "  (なし)"
REMOTE
echo "rover nodes stopped."
