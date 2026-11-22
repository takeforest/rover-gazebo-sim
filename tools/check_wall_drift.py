"""
リセット直後と、一定時間進めた後の壁・箱の位置を比べ、物理演算で動いてしまっていないかを確かめる。
  使い方（リポジトリ直下で）: python tools/check_wall_drift.py
"""
import json
import math
import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "rover_kit_std", "training")
sys.path[:0] = [TRAIN, os.path.join(ROOT, "rover_kit_std", "course")]
from envs.base_env import FINAL_LEVEL  # noqa: E402
from envs.gz_env import GzRoverEnv  # noqa: E402
from gz.msgs10.pose_v_pb2 import Pose_V  # noqa: E402

cfg = json.load(open(os.path.join(TRAIN, "configs", "standard_no_dr.json"), encoding="utf-8"))
env = GzRoverEnv(dict(cfg, curriculum=False), world_path=os.path.join(TRAIN, "world.sdf"), rank=0, seed=3)
env.level = FINAL_LEVEL
lock = threading.Lock()
poses = {}


def on_poses(msg):
    with lock:
        for p in msg.pose:
            if p.name.startswith(("wall_", "box_")):
                poses[p.name] = (p.position.x, p.position.y, p.position.z)


env.node.subscribe(Pose_V, "/world/arena/pose/info", on_poses)
worst_all = 0.0
for ep in range(3):
    env.reset(seed=100 + ep)
    env._advance_and_wait(env.k_steps)
    with lock:
        p0 = dict(poses)
    for _ in range(140):  # 約20秒ぶん。ロボットはその場で回転させる（何にも触れない）
        env._sim_apply(0.0, 0.0, env.dt)
    with lock:
        p1 = dict(poses)
    worst = max((math.dist(p0[k], p1[k]), k) for k in p0 if p0[k][0] < 50)
    worst_all = max(worst_all, worst[0])
    print(f"[ep{ep}] 部屋 {env.layout['w']:.2f}x{env.layout['h']:.2f}m  約20秒後に一番動いた物: {worst[1]} {worst[0] * 100:.2f} cm")
env.close()
print(f"\n最大の移動量: {worst_all * 100:.2f} cm （目安: 1cm未満なら問題なし）")
