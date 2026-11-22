"""
学習で使う部屋の配置について、「衝突せずにスタートからゴールへ行ける道があるか」を数える。
ロボットの中心は、壁・箱から collision_dist_m（既定0.15m）より離れた場所しか通れないとみなし、
2cm格子で幅優先探索する。到達できない配置が多いと、どんなに学習しても成功率は上がらない。
  使い方: python tools/layout_feasibility.py [配置数]
"""
import json
import math
import os
import sys
from collections import deque

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "rover_kit_std", "training")
sys.path[:0] = [TRAIN, os.path.join(ROOT, "rover_kit_std", "course")]
from envs.kinematic_env import KinematicRoverEnv  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
cfg = json.load(open(os.path.join(TRAIN, "configs", "standard_no_dr.json"), encoding="utf-8"))
RES = 0.02


def reachable(L, clear):
    w, h = L["w"], L["h"]
    xs = np.arange(-w / 2, w / 2 + 1e-9, RES)
    ys = np.arange(-h / 2, h / 2 + 1e-9, RES)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    ok = (np.abs(X) <= w / 2 - clear) & (np.abs(Y) <= h / 2 - clear)
    for bx, by, s, _ in L["boxes"]:
        dx = np.maximum(np.abs(X - bx) - s / 2, 0)
        dy = np.maximum(np.abs(Y - by) - s / 2, 0)
        ok &= np.hypot(dx, dy) > clear
    def idx(x, y):
        return int(round((x + w / 2) / RES)), int(round((y + h / 2) / RES))
    s0, g = idx(*L["start"][:2]), L["goal_world"]
    if not ok[s0]:
        return False
    seen = np.zeros_like(ok)
    q = deque([s0]); seen[s0] = True
    goal_r = 0.20
    while q:
        i, j = q.popleft()
        if math.hypot(xs[i] - g[0], ys[j] - g[1]) < goal_r:
            return True
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < ok.shape[0] and 0 <= b < ok.shape[1] and ok[a, b] and not seen[a, b]:
                seen[a, b] = True
                q.append((a, b))
    return False


for unseen in (False, True):
    for lv in ([0, 1, 2, 3] if not unseen else [3]):
        env = KinematicRoverEnv(dict(cfg, curriculum=True), seed=7, unseen=unseen)
        env.level = lv
        clear = env.p["task"]["collision_dist_m"]
        r = sum(reachable(env._make_layout(), clear) for _ in range(N))
        print(f"{'未知の部屋' if unseen else '学習の部屋'} 段階{lv}: 到達可能 {r}/{N} ({r / N * 100:.0f}%)", flush=True)
