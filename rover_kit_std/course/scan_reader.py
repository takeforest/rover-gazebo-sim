"""
ミッション2：LiDARの値を読む。

ロボットの正面にある物までの距離を、1秒に2回表示します。
  python3 ~/course/scan_reader.py
終了は Ctrl + C。

【やってみよう】下の FRONT_HALF_DEG や DIRECTION_DEG を変えると、見る範囲や方向が変わります。
  DIRECTION_DEG = 0    → 正面
  DIRECTION_DEG = 90   → 左
  DIRECTION_DEG = -90  → 右
"""
import math
import os
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_io import load_config  # noqa: E402
from rl_common import core  # noqa: E402

DIRECTION_DEG = 0     # 見る方向（度）
FRONT_HALF_DEG = 15   # その方向の左右何度までを見るか


class ScanReader(Node):
    def __init__(self):
        super().__init__("scan_reader")
        cfg = load_config()
        self.params = core.load_params()
        self.latest = None
        self.create_subscription(LaserScan, cfg["topics"]["scan"], self.on_scan, qos_profile_sensor_data)
        self.create_timer(0.5, self.report)

    def on_scan(self, msg):
        self.latest = msg

    def report(self):
        if self.latest is None:
            print("LiDARのデータがまだ届いていません（エージェントは起動していますか？）")
            return
        m = self.latest
        lp = self.params["lidar"]
        best = None
        for i, r in enumerate(m.ranges):
            if not math.isfinite(r) or r < m.range_min or r > m.range_max or r <= 0.0:
                continue
            a = m.angle_min + i * m.angle_increment
            if lp.get("reverse", False):
                a = -a
            a = math.degrees(a) + lp.get("yaw_offset_deg", 0.0)
            diff = (a - DIRECTION_DEG + 180.0) % 360.0 - 180.0
            if abs(diff) <= FRONT_HALF_DEG and (best is None or r < best):
                best = r
        if best is None:
            print(f"方向 {DIRECTION_DEG}° ±{FRONT_HALF_DEG}°：何も見えていません（遠すぎる、または近すぎる）")
        else:
            print(f"方向 {DIRECTION_DEG}° ±{FRONT_HALF_DEG}° の距離：{best:.2f} m")


def main():
    rclpy.init()
    node = ScanReader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
