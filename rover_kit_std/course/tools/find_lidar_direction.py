"""
段階1（運営用）：LiDARの取り付け向き（yaw_offset_deg と reverse）を決めるためのツール。

使い方:
  1. ロボットの周り50cm以内に何も置かない状態にする
  2. 箱を1つ、ロボットの「真正面」20〜30cmに置いて実行
       python3 ~/course/tools/find_lidar_direction.py
     → 表示された「補正後の角度」が 0° 付近ならOK。
       ずれていれば、表示される yaw_offset_deg の提案値を robot_params.yaml に書く
  3. 箱をロボットの「真左」に移して、もう一度実行
     → 補正後の角度が +90° 付近ならOK。-90° 付近なら reverse: true にする
"""
import math
import os
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common_io import load_config  # noqa: E402
from rl_common import core  # noqa: E402


class Finder(Node):
    def __init__(self):
        super().__init__("find_lidar_direction")
        self.msg = None
        self.create_subscription(LaserScan, load_config()["topics"]["scan"], self.cb, qos_profile_sensor_data)

    def cb(self, msg):
        self.msg = msg


def main():
    rclpy.init()
    node = Finder()
    end = time.time() + 10
    while rclpy.ok() and node.msg is None and time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    if node.msg is None:
        print("NG: /scan が届きません。")
        return
    m = node.msg
    p = core.load_params()["lidar"]
    best_i, best_r = None, None
    for i, r in enumerate(m.ranges):
        if math.isfinite(r) and r > max(0.0, m.range_min) and (best_r is None or r < best_r):
            best_i, best_r = i, r
    raw = math.degrees(m.angle_min + best_i * m.angle_increment)
    a = -raw if p.get("reverse", False) else raw
    corrected = (a + p.get("yaw_offset_deg", 0.0) + 180) % 360 - 180
    print(f"いちばん近い物：距離 {best_r:.2f} m")
    print(f"  LiDARの生の角度   : {raw:7.1f}°")
    print(f"  補正後の角度      : {corrected:7.1f}°   （0°=正面, +90°=左, -90°=右 になっていれば正しい）")
    print(f"  箱を真正面に置いている場合の yaw_offset_deg の提案値: {(-a + 180) % 360 - 180:.1f}")
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
