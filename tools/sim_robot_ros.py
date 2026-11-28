"""
Gazebo を「にせの実機」にして、実機と同じ ROS2 トピック（/scan・/odom・/cmd_vel）で動かすツール。

  ・Gazebo を実時間で動かし、部屋・障害物・ロボットを置く（学習と同じ部屋の作り方）
  ・LiDAR を実機と同じ向き（robot_params.yaml の yaw_offset_deg。公式値は −90°）に取り付ける
  ・Gazebo と ROS2 のトピックを、このスクリプトの中でつなぐ（ros_gz_bridge は使わない）
      Gazebo /scan → ROS2 /scan（sensor_msgs/LaserScan。実機と同じく、測れない点は 0）
      Gazebo /odom → ROS2 /odom（nav_msgs/Odometry）
      ROS2 /cmd_vel → Gazebo /cmd_vel（実機の pos_controller と同じく、0.5秒命令が来ないと止まる）
  → 実機がなくても、check_setup.py・rl_drive.py を実機と同じ手順で試せる

  必要なもの：ROS2 Jazzy（rclpy）、Gazebo Harmonic、Python から使える gz-transport13（python3-gz-transport13）

  使い方（リポジトリ直下で）:
    python3 tools/sim_robot_ros.py --seed 1 --level 1
  表示された「rl_drive.py のゴール指定」を使って、別のターミナルで:
    python3 ~/course/rl_drive.py --goal 前 左
  止めるときは Ctrl + C。

  オプション:
    --level N    障害物の多さ（カリキュラムの段階。0 から）
    --seed N     部屋の番号（同じ番号なら同じ部屋）
    --gui        Gazebo の画面も開く（ゴールを赤い円で表示）
    --gz-cmd "…" Gazebo を起動するコマンド（既定 "gz"。別の環境の Gazebo を使うときに指定）
"""
import argparse
import math
import os
import shlex
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "rover_kit_std", "training")
sys.path[:0] = [TRAIN, os.path.join(ROOT, "rover_kit_std", "course")]

from rl_common import core  # noqa: E402
import make_world  # noqa: E402
from envs.base_env import BOX_SIZES  # noqa: E402
from envs.kinematic_env import KinematicRoverEnv  # noqa: E402

WORLD = make_world.WORLD_NAME
CMD_TIMEOUT = 0.5  # 実機の pos_controller の cmd_timeout と同じ


def build_real_world(params):
    """学習用ワールドを、実機の確認用に作り替える（実時間で動かす、LiDAR を実機の向きに付ける）。"""
    sdf = make_world.build_world(params)
    sdf = sdf.replace("<real_time_factor>0</real_time_factor>", "<real_time_factor>1.0</real_time_factor>")
    lh = params["robot"]["lidar_height_m"]
    # core.scan_to_sectors は「ロボットから見た角度 = LiDAR の角度 + yaw_offset_deg」で計算する。
    # したがって LiDAR を yaw_offset_deg だけ回して取り付ければ、実機と同じデータになる。
    yaw = math.radians(float(params["lidar"].get("yaw_offset_deg", 0.0)))
    old = f'<link name="lidar_link">\n        <pose>0 0 {lh} 0 0 0</pose>'
    assert old in sdf, "make_world.py の LiDAR の書き方が想定と違います"
    return sdf.replace(old, f'<link name="lidar_link">\n        <pose>0 0 {lh} 0 0 {yaw}</pose>')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--gz-cmd", default="gz")
    a = ap.parse_args()

    params = core.load_params()
    if params["lidar"].get("reverse", False):
        sys.exit("reverse: true には対応していません（Gazebo の LiDAR は左回りのため）")
    world = os.path.join(TRAIN, "world_ros.sdf")
    with open(world, "w", encoding="utf-8") as f:
        f.write(build_real_world(params))

    # 部屋の配置は学習と同じ作り方（base_env）で作る
    env = KinematicRoverEnv({"reward": {}, "curriculum": True}, params=params, seed=a.seed)
    env.set_level(a.level)
    lay = env._make_layout()
    sx, sy, syaw = lay["start"]
    gx, gy = lay["goal_world"]
    dx, dy = gx - sx, gy - sy
    fwd = dx * math.cos(syaw) + dy * math.sin(syaw)
    left = -dx * math.sin(syaw) + dy * math.cos(syaw)

    part = os.environ.setdefault("GZ_PARTITION", f"simrobot_{os.getpid()}")
    gz = shlex.split(a.gz_cmd)
    procs = [subprocess.Popen(gz + ["sim", "-s", "-r", "--headless-rendering", "-v", "1", world])]
    try:
        import rclpy
        from geometry_msgs.msg import Twist as RTwist
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.empty_pb2 import Empty
        from gz.msgs10.laserscan_pb2 import LaserScan as GScan
        from gz.msgs10.marker_pb2 import Marker
        from gz.msgs10.odometry_pb2 import Odometry as GOdom
        from gz.msgs10.pose_pb2 import Pose
        from gz.msgs10.twist_pb2 import Twist as GTwist
        from gz.transport13 import Node as GNode
        from nav_msgs.msg import Odometry as ROdom
        from rclpy.node import Node as RNode
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import LaserScan as RScan

        gnode = GNode()

        def set_pose(name, x, y, z, yaw=0.0):
            req = Pose()
            req.name = name
            req.position.x, req.position.y, req.position.z = x, y, z
            req.orientation.w, req.orientation.z = math.cos(yaw / 2), math.sin(yaw / 2)
            for _ in range(60):
                if gnode.request(f"/world/{WORLD}/set_pose", req, Pose, Boolean, 300)[0]:
                    return
                time.sleep(0.5)
            raise RuntimeError(f"{name} を置けません（Gazebo が起動していない）")

        # 部屋を組み立てる
        w, h = lay["w"], lay["h"]
        set_pose("wall_s", 0.0, -h / 2 - 0.01, 0.15)
        set_pose("wall_n", 0.0, h / 2 + 0.01, 0.15)
        set_pose("wall_w", -w / 2 - 0.01, 0.0, 0.15)
        set_pose("wall_e", w / 2 + 0.01, 0.0, 0.15)
        used = {b[3]: b for b in lay["boxes"]}
        for i in range(len(BOX_SIZES)):
            if i in used:
                set_pose(f"box_{i}", used[i][0], used[i][1], 0.15)
        set_pose("rover", sx, sy, 0.0, syaw)

        # ---- Gazebo と ROS2 をつなぐ ----
        rclpy.init()
        rnode = RNode("sim_robot_bridge")
        scan_pub = rnode.create_publisher(RScan, "/scan", qos_profile_sensor_data)
        odom_pub = rnode.create_publisher(ROdom, "/odom", qos_profile_sensor_data)
        gcmd = gnode.advertise("/cmd_vel", GTwist)
        last_cmd = [0.0, False]  # 最後に命令を受けた時刻、止めたかどうか
        stats = {"scan": 0, "odom": 0, "cmd": 0}

        def on_gz_scan(m):
            out = RScan()
            out.header.stamp = rnode.get_clock().now().to_msg()
            out.header.frame_id = "laser_frame"
            out.angle_min, out.angle_max, out.angle_increment = m.angle_min, m.angle_max, m.angle_step
            out.scan_time = 1.0 / float(params["lidar"]["control_hz"])
            out.range_min, out.range_max = m.range_min, m.range_max
            out.ranges = [0.0 if (r != r or math.isinf(r)) else float(r) for r in m.ranges]  # 実機の X2 と同じく無効は 0
            scan_pub.publish(out)
            stats["scan"] += 1

        def on_gz_odom(m):
            out = ROdom()
            out.header.stamp = rnode.get_clock().now().to_msg()
            out.header.frame_id, out.child_frame_id = "odom", "base_footprint"
            p, q = m.pose.position, m.pose.orientation
            out.pose.pose.position.x, out.pose.pose.position.y, out.pose.pose.position.z = p.x, p.y, p.z
            o = out.pose.pose.orientation
            o.x, o.y, o.z, o.w = q.x, q.y, q.z, q.w
            out.twist.twist.linear.x = m.twist.linear.x
            out.twist.twist.angular.z = m.twist.angular.z
            odom_pub.publish(out)
            stats["odom"] += 1

        def on_ros_cmd(m):
            g = GTwist()
            g.linear.x, g.angular.z = m.linear.x, m.angular.z
            gcmd.publish(g)
            last_cmd[0], last_cmd[1] = time.time(), False
            stats["cmd"] += 1

        gnode.subscribe(GScan, "/scan", on_gz_scan)
        gnode.subscribe(GOdom, "/odom", on_gz_odom)
        rnode.create_subscription(RTwist, "/cmd_vel", on_ros_cmd, 10)

        def watchdog():  # 実機の pos_controller と同じ：0.5秒命令が来なければ止める
            while rclpy.ok():
                if last_cmd[0] and not last_cmd[1] and time.time() - last_cmd[0] > CMD_TIMEOUT:
                    gcmd.publish(GTwist())
                    last_cmd[1] = True
                time.sleep(0.05)
        threading.Thread(target=watchdog, daemon=True).start()

        if a.gui:
            procs.append(subprocess.Popen(gz + ["sim", "-g", "-v", "1"]))
            time.sleep(10)
        mk = Marker()
        mk.ns, mk.id, mk.action, mk.type = "goal", 1, Marker.ADD_MODIFY, Marker.CYLINDER
        mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = gx, gy, 0.003
        mk.scale.x = mk.scale.y = 2 * float(params["task"]["goal_radius_m"])
        mk.scale.z = 0.004
        for c in (mk.material.ambient, mk.material.diffuse):
            c.r, c.g, c.b, c.a = 1.0, 0.2, 0.2, 0.8
        gnode.request("/marker", mk, Marker, Empty, 300)

        print("\n================ にせの実機（Gazebo）を起動しました ================")
        print(f"部屋 {w:.2f} x {h:.2f} m、障害物 {len(lay['boxes'])} 個、LiDAR の向き {params['lidar'].get('yaw_offset_deg', 0)}°")
        print(f"ROS2 のトピック：/scan /odom /cmd_vel（ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')}、GZ_PARTITION={part}）")
        print(f"rl_drive.py のゴール指定：--goal {fwd:.2f} {left:.2f}")
        print("止めるときは Ctrl + C\n", flush=True)

        t_print = time.time()
        while rclpy.ok() and procs[0].poll() is None:
            rclpy.spin_once(rnode, timeout_sec=0.1)
            if time.time() - t_print > 10:
                t_print = time.time()
                print(f"[中継] これまでに /scan {stats['scan']} 回、/odom {stats['odom']} 回、/cmd_vel {stats['cmd']} 回", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()
        try:
            import rclpy
            rclpy.try_shutdown()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
