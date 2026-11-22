"""
Gazebo上のロボットの傾き（ロール・ピッチ）と、LiDARの最短距離を時系列で表示する検証ツール。
  使い方: python tools/check_tilt.py rover_kit_std/training/world.sdf
前進→停止→旋回→停止 の順に動かし、本体が前後に傾いて床をLiDARが拾っていないかを確認する。
"""
import math
import os
import subprocess
import sys
import threading
import time

os.environ.setdefault("GZ_PARTITION", f"tilt_{os.getpid()}")
from gz.msgs10.laserscan_pb2 import LaserScan
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.twist_pb2 import Twist
from gz.transport13 import Node

world = sys.argv[1]
proc = subprocess.Popen(["gz", "sim", "-s", "-r", "--headless-rendering", "-v", "1", world],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
lock = threading.Lock()
state = {"pose": None, "scan_min": None, "n_scan": 0}


def on_pose(m):
    q = m.orientation
    roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1, min(1, 2 * (q.w * q.y - q.z * q.x))))
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    with lock:
        state["pose"] = (m.position.x, m.position.y, m.position.z, roll, pitch, yaw)


def on_scan(m):
    r = [x for x in m.ranges if math.isfinite(x)]
    with lock:
        state["scan_min"] = min(r) if r else float("inf")
        state["n_scan"] = len(r)


node = Node()
node.subscribe(Pose, "/model/rover/pose", on_pose)
node.subscribe(LaserScan, "/scan", on_scan)
pub = node.advertise("/cmd_vel", Twist)
time.sleep(8)

plan = [("forward", 0.10, 0.0, 3), ("stop", 0, 0, 1.5), ("spin_left", 0.0, 1.2, 3),
        ("stop", 0, 0, 1.5), ("left_fwd", 0.07, 0.8, 3), ("stop", 0, 0, 1.5)]
max_tilt = 0.0
for name, v, w, sec in plan:
    t_end = time.time() + sec
    while time.time() < t_end:
        msg = Twist()
        msg.linear.x, msg.angular.z = v, w
        pub.publish(msg)
        time.sleep(0.25)
        with lock:
            p, smin, n = state["pose"], state["scan_min"], state["n_scan"]
        if p:
            tilt = math.degrees(max(abs(p[3]), abs(p[4])))
            max_tilt = max(max_tilt, tilt)
            print(f"{name:10s} x={p[0]:+.3f} y={p[1]:+.3f} z={p[2]:+.4f} "
                  f"roll={math.degrees(p[3]):+6.2f}° pitch={math.degrees(p[4]):+6.2f}° "
                  f"yaw={math.degrees(p[5]):+7.1f}°  LiDAR有効点={n:3d} 最短={smin:.3f}m", flush=True)
print(f"\n最大傾き: {max_tilt:.2f}°  （目安: 2°未満なら問題なし）")
proc.terminate()
proc.wait()
