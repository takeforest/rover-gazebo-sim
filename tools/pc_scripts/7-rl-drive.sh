#!/bin/bash
# ミッション7: 学習済みAIで地図なし自律走行
#   お試し : ~/rover/7-rl-drive.sh 2.5 1.0 --dry-run
#   実走行 : ~/rover/7-rl-drive.sh 2.5 1.0
# 第1引数=前に何m  第2引数=左に何m(右はマイナス)
# 注意: 停止キー(スペース/q)を効かせるため、必ず実ターミナルで実行すること
source /opt/ros/jazzy/setup.bash
source ~/venvs/rl/bin/activate
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
FWD="${1:?前方向の距離(m)を指定してください}"
LEFT="${2:?左方向の距離(m)を指定してください}"
shift 2
cd ~/course
exec python rl_drive.py --goal "$FWD" "$LEFT" "$@"
