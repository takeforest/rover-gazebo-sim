"""
学習済みAIを Gazebo の画面（GUI）で走らせて観察するツール。

学習と同じ GzRoverEnv（画面なしの Gazebo サーバー）を動かし、
同じ通信区画（GZ_PARTITION）に Gazebo の GUI をつないで様子を表示する。

  使い方（リポジトリ直下で）:
    python tools/gz_watch.py --run rover_kit_std/training/outputs/test --episodes 3
  オプション:
    --model NAME     final / snap_mid / snap_early（既定 final）
    --speed X        再生速度（1.0 = 実時間。既定 1.0）
    --no-gui         GUI を開かずに走らせる（結果だけ表示）
    --screenshot DIR 各エピソードの途中と最後に画面を保存（Xvfb などで使う。ImageMagick が必要）
    --seeds A,B,C    走らせる部屋の番号を指定（例：成功する部屋だけを見せたいとき）
    --record FILE    画面全体を動画（mp4）に保存（ffmpeg が必要。画面のない環境では Xvfb と併用）
    --max-seconds S  1エピソードの表示を S 秒（シミュレーション時間）で打ち切る
                     （既定なし＝学習と同じ制限時間。打ち切った場合は「時間切れ」と表示）
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "rover_kit_std", "training")
sys.path[:0] = [TRAIN, os.path.join(ROOT, "rover_kit_std", "course")]


def move_camera(node, T, x, y, z, pitch):
    """GUI のカメラを部屋の真上あたりへ動かす。"""
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.gui_camera_pb2 import GUICamera
    req = GUICamera()
    req.pose.position.x, req.pose.position.y, req.pose.position.z = x, y, z
    # ピッチだけ回す（下向き）
    req.pose.orientation.w = math.cos(pitch / 2)
    req.pose.orientation.y = math.sin(pitch / 2)
    for _ in range(20):
        ok, _ = node.request("/gui/move_to/pose", req, GUICamera, Boolean, 300)
        if ok:
            return True
        time.sleep(0.5)
    return False


def show_goal(node, gx, gy, radius):
    """GUI にだけゴールの目印（床に置いた赤い円）を表示する。
    GUI の目印は /marker、センサー（LiDAR）の描画は /sensors/marker と別系統なので、学習やLiDARには影響しない。"""
    from gz.msgs10.empty_pb2 import Empty
    from gz.msgs10.marker_pb2 import Marker
    m = Marker()
    m.ns, m.id = "goal", 1
    m.action = Marker.ADD_MODIFY
    m.type = Marker.CYLINDER
    m.pose.position.x, m.pose.position.y, m.pose.position.z = gx, gy, 0.003
    m.scale.x = m.scale.y = 2 * radius
    m.scale.z = 0.004
    for c in (m.material.ambient, m.material.diffuse):
        c.r, c.g, c.b, c.a = 1.0, 0.2, 0.2, 0.8
    node.request("/marker", m, Marker, Empty, 300)


def screenshot(path):
    try:
        subprocess.run(["import", "-window", "root", path], check=True, timeout=20)
        print(f"   画面を保存: {path}")
    except Exception as e:  # noqa: BLE001
        print(f"   画面の保存に失敗: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="final.zip と team_config.json のあるフォルダ")
    ap.add_argument("--model", default="final")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--screenshot", default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--record", default=None)
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="1エピソードの表示を打ち切る秒数（シミュレーション時間）")
    a = ap.parse_args()
    seeds = ([int(x) for x in a.seeds.split(",")] if a.seeds
             else [a.seed + i for i in range(a.episodes)])

    from stable_baselines3 import PPO
    from envs.base_env import FINAL_LEVEL
    from envs.gz_env import GzRoverEnv

    cfg = json.load(open(os.path.join(a.run, "team_config.json"), encoding="utf-8"))
    cfg = dict(cfg, curriculum=False)
    model = PPO.load(os.path.join(a.run, a.model + ".zip"), device="cpu")
    env = GzRoverEnv(cfg, world_path=os.path.join(TRAIN, "world.sdf"), rank=0, seed=a.seed)
    env.level = FINAL_LEVEL
    print(f"Gazebo の通信区画: GZ_PARTITION={env.partition}")

    gui = None
    if not a.no_gui:
        gui = subprocess.Popen(["gz", "sim", "-g", "-v", "1"],
                               env=dict(os.environ, GZ_PARTITION=env.partition),
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(8)  # GUI の起動待ち
        moved = move_camera(env.node, env._T, -0.1, 0.0, 1.6, 1.53)
        # マウスのツールチップが映り込まないよう、カーソルを3D表示の右下（何もない所）へ
        subprocess.run(["xdotool", "mousemove", "560", "600"], capture_output=True)
        print("GUI を起動しました" + ("（カメラを部屋の上へ移動）" if moved else "（カメラ移動は失敗。マウスで調整してください）"))

    if a.screenshot:
        os.makedirs(a.screenshot, exist_ok=True)
    rec = None
    if a.record:
        size = subprocess.run(["xdpyinfo"], capture_output=True, text=True).stdout
        dim = next((ln.split()[1] for ln in size.splitlines() if "dimensions:" in ln), "1280x800")
        # conda 環境の ffmpeg は画面取り込み（x11grab）に対応していないため、システムの ffmpeg を優先する
        ffmpeg = "/usr/bin/ffmpeg" if os.path.exists("/usr/bin/ffmpeg") else "ffmpeg"
        rec = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "x11grab", "-framerate", "15",
                                "-video_size", dim, "-i", os.environ.get("DISPLAY", ":0"),
                                "-vf", "crop=iw*0.455:ih*0.94:0:ih*0.06,scale=trunc(iw/2)*2:trunc(ih/2)*2",
                                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28", a.record],
                               stdin=subprocess.PIPE)
        print(f"録画を開始しました: {a.record}")
    try:
        for ep, seed in enumerate(seeds):
            obs, info = env.reset(seed=seed)
            lay = env.layout
            if gui is not None:
                show_goal(env.node, *lay["goal_world"], env.p["task"]["goal_radius_m"])
                time.sleep(0.8)  # 新しい部屋とゴールを見せる
            print(f"\n[{ep + 1}] 部屋 {lay['w']:.2f} x {lay['h']:.2f} m  箱 {len(lay['boxes'])} 個  "
                  f"ゴール：前に {env.goal_fwd:+.2f} m・左に {env.goal_left:+.2f} m")
            done, n = False, 0
            while not done:
                act, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(int(act))
                n += 1
                done = term or trunc
                # 表示用の制限時間（学習の制限時間より短く打ち切りたいとき）
                if a.max_seconds is not None and n * env.dt >= a.max_seconds:
                    done = True
                if gui is not None:
                    time.sleep(max(0.0, env.dt / a.speed - 0.01))
                if a.screenshot and n == 15:
                    screenshot(os.path.join(a.screenshot, f"ep{ep + 1}_step015.png"))
            res = "成功" if info["is_success"] else ("衝突" if info["collision"] else "時間切れ")
            print(f"    → {res}（{n} 判断・{n * env.dt:.1f} 秒）  ゴールまで {info['goal_dist']:.2f} m")
            if a.screenshot:
                screenshot(os.path.join(a.screenshot, f"ep{ep + 1}_end.png"))
            if gui is not None:
                time.sleep(1.5)
    finally:
        if rec is not None:
            if rec.poll() is None:
                rec.communicate(b"q", timeout=30)  # ffmpeg に q を送って正しく終了させる
            if os.path.exists(a.record) and os.path.getsize(a.record) > 0:
                print(f"録画を保存しました: {a.record}")
            else:
                print("録画に失敗しました（ffmpeg が x11grab に対応しているか確認してください）")
        env.close()
        if gui is not None:
            gui.terminate()


if __name__ == "__main__":
    main()
