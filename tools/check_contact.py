"""
ロボットが壁・箱をすり抜けないか（物理的な衝突が効いているか）を確かめる。
前方0.5mに壁または箱がある状態で12秒間前進させ、ロボットの位置が止まるかを見る。
  使い方（リポジトリ直下で）: python tools/check_contact.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "rover_kit_std", "training")
sys.path[:0] = [TRAIN, os.path.join(ROOT, "rover_kit_std", "course")]
from envs.gz_env import GzRoverEnv  # noqa: E402

cfg = json.load(open(os.path.join(TRAIN, "configs", "standard_no_dr.json"), encoding="utf-8"))
env = GzRoverEnv(cfg, world_path=os.path.join(TRAIN, "world.sdf"), rank=0, seed=0)
cases = {
    "東の壁（x=+0.6）": {"w": 1.2, "h": 3.0, "boxes": [], "start": (0.0, 0.0, 0.0), "goal_world": (-1.0, 0.0)},
    "箱（中心x=+0.6, 一辺0.3）": {"w": 3.0, "h": 3.0, "boxes": [(0.6, 0.0, 0.30, 4)], "start": (0.0, 0.0, 0.0), "goal_world": (-1.0, 0.0)},
}
for name, lay in cases.items():
    env.reset(options={"layout": lay})
    for _ in range(84):  # 12秒
        env._sim_apply(0.10, 0.0, env.dt)
    x, y, _ = env._sim_pose()
    front = 0.6 - 0.01 if "壁" in name else 0.6 - 0.15
    half = env.p["robot"]["chassis_size_m"][0] / 2  # 本体の前端までの距離（robot_params.yaml の奥行の半分）
    stop_x = front - half  # 本体の前端が当たる位置
    print(f"{name}: 12秒前進後のロボット中心 x={x:.3f} m（本体前端が当たる位置 x≈{stop_x:.3f}）"
          f" → {'止まった（OK）' if x < stop_x + 0.02 else 'すり抜けた（NG）'}")
env.close()
