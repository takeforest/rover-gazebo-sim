#!/bin/bash
# キーボード操作 (安全な低速に制限)
# i:前進  ,:後退  j:左旋回  l:右旋回  k:停止  q/z:速度調整
source ~/rover/env.sh
echo "=== 安全のため speed=0.08 turn=0.5 に制限しています ==="
echo "=== 停止は k / 終了は Ctrl+C / それでも止まらなければ本体を持ち上げる ==="
exec ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.08 -p turn:=0.5
