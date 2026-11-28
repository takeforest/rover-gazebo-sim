"""
ミッション7・8：学習済みAIを実機で走らせる。

  お試しモード（ロボットは動かない。判断だけ表示）
    python3 ~/course/rl_drive.py --goal 2.5 1.0 --dry-run
  実際に走らせる
    python3 ~/course/rl_drive.py --goal 2.5 1.0

  --goal 前 左   スタート時のロボットの向きから見て、前に何m・左に何m（右はマイナス）
  --model パス   使うAI（省略時は ~/course/models/final.zip）

止め方：スペースキー（または q）。Ctrl + C でも止まります。

このスクリプトの観測の作り方は、学習時と同じ rl_common/core.py を使っています。
安全装置：正面が近すぎるとき、AIが前進を選んでも止めます（その場旋回は許可）。
"""
import argparse
import os
import select
import sys
import termios
import threading
import time
import tty

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_io import COURSE_DIR, load_config  # noqa: E402
from rl_common import core  # noqa: E402



def action_name(v, w):
    """行動の名前を [前進速度, 回転速度] から作る（robot_params.yaml の actions の数や順番が変わっても正しく表示するため）。"""
    if v > 0 and abs(w) < 1e-6:
        return "前進"
    if v > 0:
        return "左前へ" if w > 0 else "右前へ"
    if abs(v) < 1e-6 and abs(w) > 1e-6:
        return "その場で左旋回" if w > 0 else "その場で右旋回"
    if v < 0:
        return "後退"
    return "停止"


ACTION_NAMES = [action_name(float(v), float(w)) for v, w in core.load_params()["actions"]]


def yaw_from_quat(q):
    import math
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class RLDriver(Node):
    def __init__(self, model, goal_fwd, goal_left, dry_run, timeout):
        super().__init__("rl_drive")
        self.cfg = load_config()
        self.p = core.load_params()
        self.model = model
        self.goal_fwd, self.goal_left = goal_fwd, goal_left
        self.dry_run = dry_run
        self.timeout = timeout
        self.odom = None
        self.goal = None
        self.prev_action = 0
        self.stopped = False
        self.finished = False
        self.t_start = None
        self.last_print = 0.0
        t = self.cfg["topics"]
        self.pub = self.create_publisher(Twist, t["cmd_vel"], 10)
        self.create_subscription(Odometry, t["odom"], self.on_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, t["scan"], self.on_scan, qos_profile_sensor_data)
        print("LiDARとオドメトリの受信を待っています…")

    def on_odom(self, msg):
        pp = msg.pose.pose
        self.odom = (pp.position.x, pp.position.y, yaw_from_quat(pp.orientation))

    def send(self, v, w):
        if self.dry_run:
            return
        m = Twist()
        m.linear.x = float(v)
        m.angular.z = float(w)
        self.pub.publish(m)

    def stop(self, reason):
        if not self.finished:
            print(f"\n■ 停止：{reason}")
        self.stopped = True
        self.finished = True
        for _ in range(5):
            self.send(0.0, 0.0)
            time.sleep(0.02)

    def on_scan(self, msg):
        if self.finished or self.odom is None:
            return
        x, y, yaw = self.odom
        if self.goal is None:
            self.goal = core.goal_in_odom(x, y, yaw, self.goal_fwd, self.goal_left)
            self.t_start = time.time()
            print(f"スタート地点を記録しました。ゴール：前に {self.goal_fwd} m、左に {self.goal_left} m")
            print("（スペースキーで停止）\n")

        sectors = core.scan_to_sectors(msg.ranges, msg.angle_min, msg.angle_increment, self.p,
                                       range_min=msg.range_min, range_max=msg.range_max)
        dist, bearing = core.goal_relative(x, y, yaw, *self.goal)
        if dist < self.p["task"]["goal_radius_m"]:
            self.stop(f"ゴール到達（{time.time() - self.t_start:.1f} 秒）")
            return
        if time.time() - self.t_start > self.timeout:
            self.stop(f"時間切れ（{self.timeout:.0f} 秒）")
            return

        obs = core.build_obs(sectors, dist, bearing, self.prev_action, self.p)
        action, _ = self.model.predict(obs, deterministic=True)
        action = int(action)
        self.prev_action = action
        v, w = core.action_to_cmd(action, self.p)

        sf = self.cfg["safety"]
        front = core.min_front_distance(sectors, self.p, sf["front_half_width_deg"])
        guard = ""
        if front < sf["front_stop_m"] and v > 0.0:
            v, w = 0.0, 0.0
            guard = "  ※安全装置：正面が近いので前進を止めました"
        self.send(v, w)

        if time.time() - self.last_print > 0.5:
            self.last_print = time.time()
            mode = "［お試し］" if self.dry_run else ""
            print(f"{mode}選んだ行動：{ACTION_NAMES[action]:<8} ゴールまで {dist:4.2f} m  "
                  f"方向 {bearing * 57.3:+5.0f}°  正面の距離 {front:4.2f} m{guard}")


def key_watcher(driver):
    """スペースキーか q で停止する。"""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while not driver.finished:
            r, _, _ = select.select([sys.stdin], [], [], 0.1)
            if r:
                c = sys.stdin.read(1)
                if c in (" ", "q"):
                    driver.stop("キー入力で停止しました")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal", nargs=2, type=float, required=True, metavar=("前", "左"))
    ap.add_argument("--model", default=os.path.join(COURSE_DIR, "models", "final.zip"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--timeout", type=float, default=None)
    a = ap.parse_args()

    if not os.path.exists(a.model):
        print(f"AIのファイルが見つかりません：{a.model}")
        return
    print("AIを読み込んでいます…")
    from stable_baselines3 import PPO
    model = PPO.load(a.model, device="cpu")
    timeout = a.timeout or core.load_params()["task"]["eval_seconds"]

    rclpy.init()
    driver = RLDriver(model, a.goal[0], a.goal[1], a.dry_run, timeout)
    threading.Thread(target=key_watcher, args=(driver,), daemon=True).start()
    try:
        while rclpy.ok() and not driver.finished:
            rclpy.spin_once(driver, timeout_sec=0.1)
    except KeyboardInterrupt:
        driver.stop("Ctrl + C")
    driver.stop("終了")
    driver.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
