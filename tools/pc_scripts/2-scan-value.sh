#!/bin/bash
# ミッション2: 前方の距離を数値で読む / 更新レートを測る
source ~/rover/env.sh
echo "=== /scan 更新レート (Ctrl+C で終了) ==="
ros2 topic hz /scan
