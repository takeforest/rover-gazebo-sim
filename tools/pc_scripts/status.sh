#!/bin/bash
# 全体の状態を確認する
# 注意: ping は Wi-Fi の省電力等で落ちることがある。到達判定には TCP(22) を使う。
source ~/rover/env.sh

echo "=== ローバー疎通 (TCP 22) ==="
if timeout 8 bash -c 'exec 3<>/dev/tcp/192.168.32.206/22' 2>/dev/null; then
  echo "  到達OK"
else
  echo "  到達NG ← 電源とWi-Fiを確認してください"
  exit 1
fi

echo "=== ローバー側ノード ==="
ssh $SSHOPT $ROVER 'ps -eo pid,args --no-headers | grep -E "ydlidar_ros2_driver_node|lightrover_ros/(i2c_controller|odom_manager|pos_controller)" | grep -v grep | sed "s/ --ros-args.*//" | head -6' 2>/dev/null || echo "  (ssh失敗)"

echo "=== 探索の再構築 ==="
ros2 daemon stop >/dev/null 2>&1; sleep 2; ros2 daemon start >/dev/null 2>&1; sleep 14

echo "=== トピック ==="
timeout 30 ros2 topic list 2>&1 | head -15

echo "=== 実データ ==="
echo -n "  /scan : "; timeout 10 ros2 topic hz /scan 2>&1 | grep -m1 "average rate" || echo "来ていません"
echo -n "  /odom : "; timeout 10 ros2 topic hz /odom 2>&1 | grep -m1 "average rate" || echo "来ていません"
