#!/bin/bash
# AMCLが自己位置を確定したか確認する (2D Pose Estimate の後に実行)
source ~/rover/env.sh
echo "=== TF ツリーに map フレームがあるか ==="
timeout 18 ros2 run tf2_ros tf2_monitor 2>&1 | grep -E "^Frame:" | head -8
echo ""
echo "=== map -> base_footprint ==="
R=$(timeout 15 ros2 run tf2_ros tf2_echo map base_footprint 2>&1 | grep -A1 "^- Translation" | head -2)
if [ -n "$R" ]; then
  echo "$R"
  echo ""
  echo "  → 自己位置は確定しています。Nav2 Goal を押せます"
else
  echo "  取得できません"
  echo ""
  echo "  → AMCL が自己位置を確定していません。"
  echo "     RVizで [2D Pose Estimate] を押し、ロボットの位置をクリックしてください"
fi
