"""
学習済みAIを Gazebo の画面（GUI）で走らせて観察するツール。

学習と同じ GzRoverEnv（画面なしの Gazebo サーバー）を動かし、
同じ通信区画（GZ_PARTITION）に Gazebo の GUI をつないで様子を表示する。

  使い方（リポジトリ直下で）:
    python tools/gz_watch.py --run rover_kit_std/training/outputs/test --episodes 3
  オプション:
    --model NAME     final / snap_mid / snap_early / checkpoint / interrupted（既定 final）
    --episodes N     走らせる回数（既定 3）
    --seed N         最初の部屋の番号（省略すると毎回ランダム。使った番号は画面に表示）【変更】
    --seeds A,B,C    走らせる部屋の番号を指定（例：成功する部屋だけを見せたいとき）
    --speed X        再生速度（1.0 = 実時間。既定 1.0）
    --no-gui         GUI を開かずに走らせる（結果だけ表示）
    --screenshot DIR 各エピソードの途中と最後に画面を保存（Xvfb などで使う。ImageMagick が必要）
    --record FILE    画面全体を動画（mp4）に保存（ffmpeg が必要。画面のない環境では Xvfb と併用）
    --max-seconds S  1エピソードの表示を S 秒（シミュレーション時間）で打ち切る
                     （既定なし＝学習と同じ制限時間。打ち切った場合は「時間切れ」と表示）
"""
import argparse
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "rover_kit_std", "training")
sys.path[:0] = [TRAIN, os.path.join(ROOT, "rover_kit_std", "course")]

GUI_WAIT_SEC = 8.0       # GUI の起動待ち（秒）
CAMERA_POSE = (-0.1, 0.0, 1.6, 1.53)  # GUI のカメラ位置 x, y, z と下向きの角度（rad）
SHOW_ROOM_SEC = 0.8      # 新しい部屋とゴールを見せる時間（秒）
AFTER_EPISODE_SEC = 1.5  # エピソードの終わりに止める時間（秒）
SCREENSHOT_STEP = 15     # 途中の画面を保存するステップ


def move_camera(node, x, y, z, pitch):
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


def stop_process_group(proc, timeout=10):
    """【追加】GUI を子プロセスごと止める（gz sim -g は内部で別のプロセスを起動するため）。"""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=timeout)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="final.zip と team_config.json のあるフォルダ")
    ap.add_argument("--model", default="final")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=None,
                    help="最初の部屋の番号（省略すると毎回ランダム）")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--screenshot", default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--record", default=None)
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="1エピソードの表示を打ち切る秒数（シミュレーション時間）")
    a = ap.parse_args()
    if a.seed is None:  # 【変更】番号を指定しなければ毎回ちがう部屋にする
        a.seed = random.SystemRandom().randrange(1_000_000)
        if not a.seeds:
            print(f"部屋の番号をランダムに選びました: {a.seed} から（同じ部屋を見直すには --seed {a.seed}）")
    return a


def start_recording(path):
    size = subprocess.run(["xdpyinfo"], capture_output=True, text=True).stdout
    dim = next((ln.split()[1] for ln in size.splitlines() if "dimensions:" in ln), "1280x800")
    # conda 環境の ffmpeg は画面取り込み（x11grab）に対応していないため、システムの ffmpeg を優先する
    ffmpeg = "/usr/bin/ffmpeg" if os.path.exists("/usr/bin/ffmpeg") else "ffmpeg"
    rec = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "x11grab", "-framerate", "15",
                            "-video_size", dim, "-i", os.environ.get("DISPLAY", ":0"),
                            "-vf", "crop=iw*0.455:ih*0.94:0:ih*0.06,scale=trunc(iw/2)*2:trunc(ih/2)*2",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28", path],
                           stdin=subprocess.PIPE)
    print(f"録画を開始しました: {path}")
    return rec


def stop_recording(rec, path):
    if rec is None:
        return
    if rec.poll() is None:
        try:
            rec.communicate(b"q", timeout=30)  # ffmpeg に q を送って正しく終了させる
        except subprocess.TimeoutExpired:
            rec.kill()
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"録画を保存しました: {path}")
    else:
        print("録画に失敗しました（ffmpeg が x11grab に対応しているか確認してください）")


def main():
    a = parse_args()
    seeds = ([int(x) for x in a.seeds.split(",")] if a.seeds
             else [a.seed + i for i in range(a.episodes)])

    from stable_baselines3 import PPO
    from envs.base_env import FINAL_LEVEL
    from envs.gz_env import GzRoverEnv

    with open(os.path.join(a.run, "team_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    cfg = dict(cfg, curriculum=False)
    model = PPO.load(os.path.join(a.run, a.model + ".zip"), device="cpu")
    env = GzRoverEnv(cfg, world_path=os.path.join(TRAIN, "world.sdf"), rank=0, seed=a.seed)
    env.level = FINAL_LEVEL
    print(f"Gazebo の通信区画: GZ_PARTITION={env.partition}")

    gui = None
    rec = None
    try:
        if not a.no_gui:
            gui = subprocess.Popen(["gz", "sim", "-g", "-v", "1"],
                                   env=dict(os.environ, GZ_PARTITION=env.partition),
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   start_new_session=True)
            time.sleep(GUI_WAIT_SEC)
            moved = move_camera(env.node, *CAMERA_POSE)
            # マウスのツールチップが映り込まないよう、カーソルを3D表示の右下（何もない所）へ
            # 【変更】見た目だけの処理なので、xdotool が入っていなければ飛ばす
            if shutil.which("xdotool"):
                subprocess.run(["xdotool", "mousemove", "560", "600"], capture_output=True)
            print("GUI を起動しました" + ("（カメラを部屋の上へ移動）" if moved
                                         else "（カメラ移動は失敗。マウスで調整してください）"))

        if a.screenshot:
            os.makedirs(a.screenshot, exist_ok=True)
        if a.record:
            rec = start_recording(a.record)

        results = []
        for ep, seed in enumerate(seeds):
            obs, info = env.reset(seed=seed)
            lay = env.layout
            if gui is not None:
                show_goal(env.node, *lay["goal_world"], env.p["task"]["goal_radius_m"])
                time.sleep(SHOW_ROOM_SEC)  # 新しい部屋とゴールを見せる
            print(f"\n[{ep + 1}] 部屋番号 {seed}  部屋 {lay['w']:.2f} x {lay['h']:.2f} m  "
                  f"箱 {len(lay['boxes'])} 個  "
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
                if a.screenshot and n == SCREENSHOT_STEP:
                    screenshot(os.path.join(a.screenshot, f"ep{ep + 1}_step{SCREENSHOT_STEP:03d}.png"))
            if info["is_success"]:
                res = "成功"
            elif info["collision"]:
                res = "衝突"
            elif info.get("no_progress"):
                res = "進まず終了"  # 【追加】base_env の進んでいない判定
            else:
                res = "時間切れ"
            results.append((seed, res))
            print(f"    → {res}（{n} 判断・{n * env.dt:.1f} 秒）  ゴールまで {info['goal_dist']:.2f} m")
            if a.screenshot:
                screenshot(os.path.join(a.screenshot, f"ep{ep + 1}_end.png"))
            if gui is not None:
                time.sleep(AFTER_EPISODE_SEC)

        # 【追加】最後にまとめを表示（見直したい部屋を --seeds で指定しやすくする）
        if results:
            n_ok = sum(1 for _, r in results if r == "成功")
            print(f"\n[まとめ] 成功 {n_ok}/{len(results)}")
            for res in ("成功", "衝突", "進まず終了", "時間切れ"):
                ids = [str(s) for s, r in results if r == res]
                if ids:
                    print(f"  {res}: --seeds {','.join(ids)}")
    except KeyboardInterrupt:
        print("\n途中で止めました")
    finally:
        stop_recording(rec, a.record)
        env.close()
        stop_process_group(gui)


if __name__ == "__main__":
    main()
