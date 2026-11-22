"""
同じ学習済みAIを、簡易シミュレーター（kinematic）と Gazebo の両方で、
同じ部屋・同じスタートとゴール（同じseed）で走らせて成功率を比べる（sim-to-sim チェック）。
差が小さければ、Gazeboのロボットモデルと簡易シミュレーターの動きが近いと言える。
  使い方: python tools/sim2sim_eval.py <final.zipのあるフォルダ> [エピソード数]
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "rover_kit_std", "training")
sys.path[:0] = [TRAIN, os.path.join(ROOT, "rover_kit_std", "course")]
from stable_baselines3 import PPO  # noqa: E402
import evaluate  # noqa: E402

run = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
cfg = json.load(open(os.path.join(run, "team_config.json"), encoding="utf-8"))
model = PPO.load(os.path.join(run, "final.zip"), device="cpu")
world = os.path.join(TRAIN, "world.sdf")
for dr in (False, True):
    row = []
    for backend in ("kinematic", "gz"):
        env = evaluate.make_env(backend, cfg, seed=10000, unseen=False, dr_override=dr, world_path=world)
        r = evaluate.run_episodes(model, env, n, seed0=30000)
        if hasattr(env, "close"):
            env.close()
        row.append(f"{backend:9s} 成功 {r['success']:2d}/{n} 衝突 {r['collision']:2d} 時間切れ {r['timeout']:2d}")
    print(f"ドメインランダム化={'あり' if dr else 'なし'}:  " + "  |  ".join(row), flush=True)
