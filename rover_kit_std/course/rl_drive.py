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
安全装置と脱出動作：学習時と同じ rl_common/safety.py を使います（値は robot_params.yaml の safety:）。
  ・前・曲がる側・後ろの通り道に物があれば、その動きを止める
  ・前進が約1秒続けて止められたら、空いている側へ回り、障害物の横を抜けきってから AI に戻す
"""
import argparse
import os
import select
import sys
import termios
import threading
import time
import tty

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_io import COURSE_DIR, load_config  # noqa: E402
from rl_common import core  # noqa: E402
from rl_common.safety import MODE_PASS, MODE_STOP, MODE_TURN, SafetyGuard  # noqa: E402

def _action_names(params):
    """robot_params.yaml の actions から表示名を作る。
    固定リストだと、actions をコメントアウトしたときに表示がずれる。"""
    names = []
    for v, w in params["actions"]:
        if v > 0 and abs(w) < 1e-9:
            names.append("前進")
        elif v > 0 and w > 0:
            names.append("左前へ")
        elif v > 0 and w < 0:
            names.append("右前へ")
        elif v < 0 and abs(w) < 1e-9:
            names.append("後進")
        elif v < 0 and w > 0:
            names.append("左後ろへ")
        elif v < 0 and w < 0:
            names.append("右後ろへ")
        elif abs(v) < 1e-9 and w > 0:
            names.append("その場で左旋回")
        elif abs(v) < 1e-9 and w < 0:
            names.append("その場で右旋回")
        else:
            names.append(f"v={v} w={w}")
    return names


def yaw_from_quat(q):
    import math
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))



def front_blocked_ratio(msg, half_width_deg, range_min):
    """正面の扇形のうち「無効な測定値」が占める割合を返す。

    LiDAR は range_min(0.10m)より近い物を測れず、その点は無効値(0やinf)になる。
    core.scan_to_sectors は無効値を clip(3.0m)=「何も無い」として扱うため、
    壁に密着すると「正面はクリア」と誤認して前進し続ける。
    正面の大半が無効値なら「密着している」とみなすための指標。
    """
    import numpy as _np
    import math as _math
    r = _np.asarray(msg.ranges, dtype=_np.float64)
    n = r.shape[0]
    ang = msg.angle_min + msg.angle_increment * _np.arange(n)
    if PARAMS_FOR_GUARD["lidar"].get("reverse", False):
        ang = -ang
    ang = ang + _math.radians(float(PARAMS_FOR_GUARD["lidar"].get("yaw_offset_deg", 0.0)))
    ang = (ang + _math.pi) % (2.0 * _math.pi) - _math.pi
    sel = _np.abs(ang) <= _math.radians(half_width_deg)
    if sel.sum() == 0:
        return 0.0
    rr = r[sel]
    invalid = ~(_np.isfinite(rr) & (rr >= range_min) & (rr <= msg.range_max))
    return float(invalid.mean())


PARAMS_FOR_GUARD = None


class RLDriver(Node):
    def __init__(self, model, goal_fwd, goal_left, dry_run, timeout):
        super().__init__("rl_drive")
        self.cfg = load_config()
        self.p = core.load_params()
        globals()["PARAMS_FOR_GUARD"] = self.p
        self.action_names = _action_names(self.p)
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
        # 安全装置と脱出動作（学習時と同じもの）
        self.guard = SafetyGuard(self.p)
        self.prev_mode = ""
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

        # 安全装置と脱出動作（学習時と同じ rl_common/safety.py）
        # 密着して測れない（range_min より近い物は無効値になり「何もない」と誤認される）ときの備えとして、
        # 正面 ±40° のうち測れなかった点の割合も渡す（学習では 0）。
        invalid = front_blocked_ratio(msg, 40.0, float(self.p["lidar"]["range_min_m"]))
        v, w = self.guard.filter(v, w, sectors, front_invalid=invalid)
        front = core.min_front_distance(sectors, self.p, 40.0)
        mode = self.guard.last_mode
        guard = {MODE_STOP: "  ※安全装置：ぶつかりそうなので、その動きを止めました",
                 MODE_TURN: "  ※脱出動作：空いている側へ回っています",
                 MODE_PASS: "  ※脱出動作：障害物の横をまっすぐ抜けています"}.get(mode, "")
        if mode == MODE_TURN and self.prev_mode != MODE_TURN:
            side = "左" if w > 0 else "右"
            print(f"\n■ 立ち往生を検知 → 空いている{side}へ回り、障害物の横を抜けてから AI に戻します")
        self.prev_mode = mode

        self.send(v, w)

        if time.time() - self.last_print > 0.5:
            self.last_print = time.time()
            mode = "［お試し］" if self.dry_run else ""
            print(f"{mode}選んだ行動：{self.action_names[action]:<8} ゴールまで {dist:4.2f} m  "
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
    params = core.load_params()
    n_model = int(getattr(model.action_space, "n", -1))
    n_kit = len(params["actions"])
    if n_model != n_kit:
        print(f"AIの行動の数（{n_model}）と、キットの行動の数（{n_kit}）が違います。")
        print("このAIは、別の版の学習用イメージで学習したものです。今のキットに合ったイメージで学習し直してください。")
        return
    if model.observation_space.shape[0] != core.obs_size(params):
        print(f"AIの観測の大きさ（{model.observation_space.shape[0]}）と、キットの観測の大きさ（{core.obs_size(params)}）が違います。")
        print("robot_params.yaml の observation を学習時と同じにするか、学習し直してください。")
        return
    timeout = a.timeout or params["task"]["eval_seconds"]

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
