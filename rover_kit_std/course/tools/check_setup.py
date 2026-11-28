"""
実機で学習済みAIを動かす前の確認ツール（PC でもロボットのラズベリーパイでも使える）。

  python3 ~/course/tools/check_setup.py
  python3 ~/course/tools/check_setup.py --model ~/course/models/final.zip

確かめること（上から順に。NG があれば、その行の「対処」を見る）:
  1. Python のライブラリ（rclpy・torch・stable-baselines3・numpy 1系）
  2. ROS2 の設定（ROS_DISTRO・ROS_DOMAIN_ID・ROS_STATIC_PEERS）
  3. AI のファイル（final.zip）と robot_params.yaml が対応しているか（観測の数・行動の数）
  4. ロボットのトピック（/scan・/odom が届くか、/cmd_vel を受け取る相手がいるか）
  5. LiDAR の周期・点数・距離の範囲が robot_params.yaml と合っているか
  6. 正面の距離（箱を正面に置くと小さくなるか、を見るための表示）

ロボットは動かしません（/cmd_vel には何も書きません）。
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

RESULTS = []


def report(ok, item, detail="", fix=""):
    mark = {True: "OK ", False: "NG ", None: "注意"}[ok]
    RESULTS.append(ok)
    print(f"[{mark}] {item}" + (f"：{detail}" if detail else ""))
    if ok is not True and fix:
        print(f"        → 対処：{fix}")


def check_python():
    print("\n== 1. Python のライブラリ ==")
    ok_all = True
    for mod, fix in [("rclpy", "source /opt/ros/jazzy/setup.bash を実行してから、--system-site-packages 付きの仮想環境で実行する"),
                     ("yaml", "pip install pyyaml"),
                     ("torch", "pip install torch（PC は --index-url https://download.pytorch.org/whl/cpu）"),
                     ("stable_baselines3", "pip install stable-baselines3==2.4.1 gymnasium==1.0.0")]:
        try:
            m = __import__(mod)
            report(True, mod, getattr(m, "__version__", ""))
        except Exception as e:  # noqa: BLE001
            report(False, mod, f"読み込めない（{type(e).__name__}: {e}）", fix)
            ok_all = False
    try:
        import numpy
        major = int(numpy.__version__.split(".")[0])
        report(major < 2, "numpy", numpy.__version__,
               'ROS2 Jazzy は numpy 1系が前提。pip install "numpy<2"')
    except Exception as e:  # noqa: BLE001
        report(False, "numpy", str(e), 'pip install "numpy<2"')
        ok_all = False
    return ok_all


def check_ros_env():
    print("\n== 2. ROS2 の設定 ==")
    distro = os.environ.get("ROS_DISTRO", "")
    report(distro == "jazzy", "ROS_DISTRO", distro or "（未設定）", "source /opt/ros/jazzy/setup.bash")
    dom = os.environ.get("ROS_DOMAIN_ID", "")
    report(True if dom else None, "ROS_DOMAIN_ID", dom or "（未設定＝0）",
           "ロボットと同じ番号にする（例：export ROS_DOMAIN_ID=1 を ~/.bashrc に）")
    peers = os.environ.get("ROS_STATIC_PEERS", "")
    report(True if peers else None, "ROS_STATIC_PEERS", peers or "（未設定）",
           "PC で動かすときは相手（ロボット）の IP を書く。ロボット上で動かすときは不要")


def check_model(model_path, params):
    print("\n== 3. AI のファイルと robot_params.yaml ==")
    from rl_common import core
    p = params
    print(f"    robot_params.yaml：LiDAR {p['lidar']['control_hz']}Hz、向き {p['lidar'].get('yaw_offset_deg', 0)}°、"
          f"reverse={p['lidar'].get('reverse', False)}、行動 {len(p['actions'])} 個、衝突判定 {p['task']['collision_dist_m']} m")
    if not os.path.exists(model_path):
        report(False, "AI のファイル", f"{model_path} がない", "学習した final.zip を ~/course/models/final.zip に置く")
        return
    try:
        from stable_baselines3 import PPO
        model = PPO.load(model_path, device="cpu")
    except Exception as e:  # noqa: BLE001
        report(False, "AI のファイル", f"読み込めない（{e}）", "ファイルが壊れていないか、stable-baselines3 の版（2.4.1）を確認")
        return
    n_obs = int(model.observation_space.shape[0])
    n_act = int(model.action_space.n)
    report(n_obs == core.obs_size(p), "観測の数", f"AI={n_obs}、robot_params.yaml={core.obs_size(p)}",
           "学習に使った robot_params.yaml と同じものを ~/course/rl_common/ に置く")
    report(n_act == len(p["actions"]), "行動の数", f"AI={n_act}、robot_params.yaml={len(p['actions'])}",
           "学習に使った robot_params.yaml と同じものを ~/course/rl_common/ に置く")
    team = os.path.join(os.path.dirname(model_path), "team_config.json")
    if os.path.exists(team):
        print(f"    （参考）学習時の設定 team_config.json も同じフォルダにあります")


def check_topics(params, cfg, seconds):
    print(f"\n== 4. ロボットのトピック（{seconds:.0f}秒間受信） ==")
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    from rl_common import core

    t = cfg["topics"]
    rclpy.init()
    node = Node("check_setup")
    scans, odoms = [], []
    node.create_subscription(LaserScan, t["scan"], lambda m: scans.append((time.time(), m)), qos_profile_sensor_data)
    node.create_subscription(Odometry, t["odom"], lambda m: odoms.append((time.time(), m)), qos_profile_sensor_data)
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    n_cmd = node.count_subscribers(t["cmd_vel"])

    if not scans:
        report(False, t["scan"], "届かない",
               "ロボットでドライバ（ros2 launch lightrover_ros nav_base.launch.py）が動いているか。"
               "PC なら ros2 topic list で見えるか、ROS_DOMAIN_ID・ROS_STATIC_PEERS・WSL2 のミラーモードを確認")
    else:
        hz = (len(scans) - 1) / max(1e-6, scans[-1][0] - scans[0][0]) if len(scans) > 1 else 0.0
        report(True, t["scan"], f"{len(scans)} 回受信（{hz:.1f} Hz）")
    if not odoms:
        report(False, t["odom"], "届かない", "ドライバの odom_manager が動いているか確認")
    else:
        o = odoms[-1][1].pose.pose.position
        report(True, t["odom"], f"{len(odoms)} 回受信（x={o.x:.3f}, y={o.y:.3f}）")
    report(n_cmd > 0, t["cmd_vel"], f"受け取る相手 {n_cmd} 個",
           "ドライバの pos_controller が動いているか確認（0 だと AI の命令が車輪に届かない）")

    if scans:
        print("\n== 5. LiDAR の仕様（robot_params.yaml と比べる） ==")
        m = scans[-1][1]
        lp = params["lidar"]
        hz = (len(scans) - 1) / max(1e-6, scans[-1][0] - scans[0][0]) if len(scans) > 1 else 0.0
        want = float(lp["control_hz"])
        report(abs(hz - want) <= 0.2 * want if hz else None, "更新レート", f"実測 {hz:.1f} Hz、設定 {want} Hz",
               "robot_params.yaml の control_hz を実測に合わせ、**学習し直す**（AI が1秒に判断する回数が変わるため）")
        report(True, "1周の点数", f"{len(m.ranges)} 点（設定 {lp['num_beams']}。観測は方向ごとにまとめるので一致は不要）")
        report(None if m.range_min > float(params["task"]["collision_dist_m"]) else True,
               "測れる最短距離", f"{m.range_min:.3f} m（衝突判定 {params['task']['collision_dist_m']} m）",
               "衝突判定の距離が、LiDAR の測れる最短距離より短いと衝突が判定されない（docs/06 の2章）")
        span = math.degrees(m.angle_max - m.angle_min)
        report(span > 300, "角度の範囲", f"{math.degrees(m.angle_min):.0f}° 〜 {math.degrees(m.angle_max):.0f}°",
               "1周（360°近く）見えていない。LiDAR の設定を確認")

        print("\n== 6. 正面の距離（robot_params.yaml の向きの設定で計算） ==")
        sectors = core.scan_to_sectors(m.ranges, m.angle_min, m.angle_increment, params,
                                       range_min=m.range_min, range_max=m.range_max)
        front = core.min_front_distance(sectors, params, cfg["safety"]["front_half_width_deg"])
        n = len(sectors)
        width = 360.0 / n
        near_i = min(range(n), key=lambda i: sectors[i])
        near_deg = -180 + width * (near_i + 0.5)
        side = "正面" if abs(near_deg) <= 30 else ("左" if near_deg > 0 else "右")
        if abs(near_deg) > 150:
            side = "後ろ"
        print(f"    正面（±{cfg['safety']['front_half_width_deg']}°）の最短距離：{front:.2f} m")
        print(f"    いちばん近い物の方向：{near_deg:+.0f}°（{side}）、距離 {sectors[near_i]:.2f} m")
        print("    → 箱をロボットの真正面 20〜30cm に置いて実行し、「正面」と表示されれば向きの設定は正しい。")
        print("      「左」「右」「後ろ」と出る場合は robot_params.yaml の yaw_offset_deg・reverse を直す"
              "（find_lidar_direction.py を使う）。")
    node.destroy_node()
    rclpy.try_shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "models", "final.zip"))
    ap.add_argument("--seconds", type=float, default=5.0, help="トピックを受信する秒数")
    ap.add_argument("--no-ros", action="store_true", help="トピックの確認をしない（ライブラリと AI のファイルだけ確認）")
    a = ap.parse_args()

    print("ライトローバー 実機確認ツール（ロボットは動かしません）")
    libs_ok = check_python()
    check_ros_env()
    try:
        from common_io import load_config
        from rl_common import core
        params, cfg = core.load_params(), load_config()
    except Exception as e:  # noqa: BLE001
        report(False, "設定ファイル", str(e), "~/course に course フォルダ一式があるか確認")
        return
    if libs_ok:
        check_model(os.path.expanduser(a.model), params)
    if not a.no_ros and libs_ok:
        check_topics(params, cfg, a.seconds)
    n_ng = sum(1 for r in RESULTS if r is False)
    n_warn = sum(1 for r in RESULTS if r is None)
    print(f"\n結果：NG {n_ng} 件、注意 {n_warn} 件" + ("　→ 実機で動かす準備ができています" if n_ng == 0 else ""))


if __name__ == "__main__":
    main()
