#!/bin/bash
# ローバー側のドライバ(LiDAR + 車輪 + オドメトリ)を起動する
source ~/rover/env.sh
echo "starting nav_base.launch.py on rover..."
ssh $SSHOPT $ROVER 'bash -s' <<'REMOTE'
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

# プロセス名は15文字までなので pkill -x では長い名前にマッチしない。
# インストールパスで指定する（この文字列は ssh の引数に現れないので自己マッチしない）。
pkill -f "install/ydlidar_ros2_driver/lib/" 2>/dev/null
pkill -f "install/lightrover_ros/lib/lightrover_ros/" 2>/dev/null
pkill -f "ros2 launch lightrover_ros" 2>/dev/null
pkill -x static_transform_publisher 2>/dev/null
sleep 4

setsid nohup ros2 launch lightrover_ros nav_base.launch.py >/tmp/base.log 2>&1 </dev/null &
disown
sleep 16

echo "--- 起動したノード ---"
ps -eo pid,args --no-headers \
  | grep -E "install/(ydlidar_ros2_driver|lightrover_ros)/lib" | grep -v grep \
  | sed 's/ --ros-args.*//' | head -8
N=$(ps -eo args --no-headers | grep "install/ydlidar_ros2_driver/lib/" | grep -vc grep)
echo "--- ydlidar プロセス数: $N (1 であること) ---"
[ "$N" -gt 1 ] && echo "  !! 重複しています" || true
echo "--- エラー ---"
grep -iE "error|exception|died" /tmp/base.log 2>/dev/null | grep -v baseplate | head -5 || echo "(none)"
REMOTE
echo "done. (PC側の探索に10-20秒かかります)"
