"""
Gazebo上で、LiDARの向きと観測（rl_common.core.scan_to_sectors）の対応が正しいかを確かめる。
ロボットを原点・東向き(yaw=0)に置き、箱を「前」「左」「右」「後ろ」に1つずつ置いて、
いちばん近いセクターの向きが合っているかを表示する。
  使い方（リポジトリ直下で）: python tools/gz_direction_check.py
"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "rover_kit_std", "training")
sys.path[:0] = [TRAIN, os.path.join(ROOT, "rover_kit_std", "course")]
from envs.gz_env import GzRoverEnv  # noqa: E402
from rl_common import core  # noqa: E402

cfg = json.load(open(os.path.join(TRAIN, "configs", "standard_no_dr.json"), encoding="utf-8"))
env = GzRoverEnv(cfg, world_path=os.path.join(TRAIN, "world.sdf"), rank=0, seed=0)
n_sec = int(env.p["observation"]["num_sectors"])
centers = [-180 + 360 / n_sec * (i + 0.5) for i in range(n_sec)]
cases = {"前(+x)": (0.5, 0.0, 0), "左(+y)": (0.0, 0.5, 90), "右(-y)": (0.0, -0.5, -90), "後ろ(-x)": (-0.5, 0.0, 180)}
ok_all = True
for name, (bx, by, expect) in cases.items():
    layout = {"w": 3.0, "h": 3.0, "boxes": [(bx, by, 0.20, 2)],
              "start": (0.0, 0.0, 0.0), "goal_world": (1.0, 0.0)}
    obs, info = env.reset(options={"layout": layout})
    s = info["sectors"]
    i = min(range(n_sec), key=lambda k: s[k])
    got = centers[i]
    diff = abs((got - expect + 180) % 360 - 180)
    ok = diff <= 360 / n_sec
    ok_all &= ok
    print(f"箱を{name:7s}に置く → 最短セクター {i:2d}（中心 {got:+6.1f}°）距離 {s[i]:.2f}m  期待 {expect:+4d}°  {'OK' if ok else 'NG'}")
    print(f"   min_front_distance(正面±40°) = {core.min_front_distance(s, env.p):.2f}m")
env.close()
print("\n結果:", "すべてOK" if ok_all else "NGあり（LiDARの向き設定を確認）")
