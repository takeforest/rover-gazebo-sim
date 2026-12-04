#!/bin/bash
# 送信されている速度指令を見る (手順書ミッション1・手順5)
source ~/rover/env.sh
ros2 topic echo /cmd_vel
