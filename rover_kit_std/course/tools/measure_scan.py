"""
段階1（運営用）：LiDARの仕様を測って、robot_params.yaml に書く値を表示します。

  python3 ~/course/tools/measure_scan.py
約10秒間 /scan を受信し、更新レート・点数・距離の範囲・角度の範囲を表示します。
表示された値を ~/course/rl_common/robot_params.yaml の【要実測】欄に書き写してください。
"""
import math
import os
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common_io import load_config  # noqa: E402

DURATION = 10.0


class Measure(Node):
    def __init__(self):
        super().__init__("measure_scan")
        self.msgs = []
        self.t0 = None
        topic = load_config()["topics"]["scan"]
        self.create_subscription(LaserScan, topic, self.cb, qos_profile_sensor_data)

    def cb(self, msg):
        if self.t0 is None:
            self.t0 = time.time()
        self.msgs.append((time.time(), msg))


def main():
    rclpy.init()
    node = Measure()
    print(f"{DURATION:.0f}秒間 /scan を受信します。ロボットは置いたまま動かさないでください...")
    end = time.time() + DURATION + 5
    while rclpy.ok() and time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
        if node.t0 and time.time() - node.t0 > DURATION:
            break
    if len(node.msgs) < 2:
        print("NG: /scan がほとんど届きません。エージェントとロボットの接続を確認してください。")
        return
    span = node.msgs[-1][0] - node.msgs[0][0]
    hz = (len(node.msgs) - 1) / span
    m = node.msgs[-1][1]
    valid = [r for r in m.ranges if math.isfinite(r) and r > 0.0]
    zeros = sum(1 for r in m.ranges if r == 0.0)
    infs = sum(1 for r in m.ranges if not math.isfinite(r))
    print("\n===== 計測結果（robot_params.yaml に書き写す値）=====")
    print(f"  lidar.control_hz : {hz:.1f}        （1秒あたりの受信回数）")
    print(f"  lidar.num_beams  : {len(m.ranges)}")
    print(f"  lidar.range_min_m: {m.range_min:.3f}")
    print(f"  lidar.range_max_m: {m.range_max:.3f}")
    print("===== 参考情報 =====")
    print(f"  frame_id         : {m.header.frame_id}   （RVizの Fixed Frame に使う）")
    print(f"  angle_min / max  : {math.degrees(m.angle_min):.1f}° / {math.degrees(m.angle_max):.1f}°")
    print(f"  angle_increment  : {math.degrees(m.angle_increment):.3f}°")
    print(f"  有効な点 / 0の点 / infの点: {len(valid)} / {zeros} / {infs}")
    if valid:
        print(f"  いま見えている最短 / 最長: {min(valid):.2f} m / {max(valid):.2f} m")
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
