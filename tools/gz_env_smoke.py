"""
GzRoverEnv（Gazebo版の学習環境）を1つだけ作り、reset と step が動くかを確認する。
  使い方（リポジトリ直下で）: python tools/gz_env_smoke.py
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "rover_kit_std", "training")
sys.path.insert(0, TRAIN)
sys.path.insert(0, os.path.join(ROOT, "rover_kit_std", "course"))

from envs.gz_env import GzRoverEnv  # noqa: E402

cfg = json.load(open(os.path.join(TRAIN, "configs", "standard.json"), encoding="utf-8"))
t0 = time.time()
env = GzRoverEnv(cfg, world_path=os.path.join(TRAIN, "world.sdf"), rank=0, seed=1)
print(f"起動 {time.time() - t0:.1f} 秒  step間隔 {env.dt:.3f}s = 物理 {env.k_steps} ステップ")
for ep in range(3):
    t0 = time.time()
    obs, info = env.reset(seed=ep)
    lay = env.layout
    print(f"\n[ep{ep}] 部屋 {lay['w']:.2f}x{lay['h']:.2f}m 箱{len(lay['boxes'])}個  "
          f"ゴール 前{env.goal_fwd:+.2f} 左{env.goal_left:+.2f}  距離 {info['goal_dist']:.2f}m  "
          f"最短 {info['min_range']:.2f}m  obs形状 {obs.shape}  reset {time.time() - t0:.2f}s")
    n, t1 = 0, time.time()
    done = False
    while not done and n < 60:
        # 前進（0番）を7回、最後の行動（その場で旋回）を3回のくり返し。行動の数は robot_params.yaml による
        obs, r, term, trunc, info = env.step(0 if n % 10 < 7 else env.action_space.n - 1)
        n += 1
        done = term or trunc
    x, y, yaw = env._sim_pose()
    print(f"   {n} step / {time.time() - t1:.2f}s ({n / (time.time() - t1):.1f} step/s)  "
          f"位置 ({x:+.2f},{y:+.2f})  成功={info['is_success']} 衝突={info['collision']} 最短={info['min_range']:.2f}")
env.close()
print("\nOK")
