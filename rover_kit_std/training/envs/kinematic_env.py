"""
簡易2Dシミュレーター版の環境。

物理演算をせず、車輪の速度から位置を計算し、LiDARは光線と箱の交差で計算します。
Gazeboより数十倍速く、普通のPCでも数分で学習が回るため、
  ・学習の仕組み（報酬・カリキュラム・出力物）が正しく動くかの確認
  ・Gazeboが使えないときの予備
に使います。本番の学習は Gazebo 版（gz_env.py）で行います。
"""
import math

import numpy as np

from envs.base_env import RoverGoalEnv


class KinematicRoverEnv(RoverGoalEnv):

    def _sim_reset(self, layout):
        w, h = layout["w"], layout["h"]
        t = 0.02
        # 壁と箱をすべて「軸に平行な長方形」(xmin, ymin, xmax, ymax) で表す
        rects = [
            (-w / 2 - t, -h / 2 - t, w / 2 + t, -h / 2),   # 下の壁
            (-w / 2 - t, h / 2, w / 2 + t, h / 2 + t),     # 上の壁
            (-w / 2 - t, -h / 2, -w / 2, h / 2),           # 左の壁
            (w / 2, -h / 2, w / 2 + t, h / 2),             # 右の壁
        ]
        for bx, by, s, _ in layout["boxes"]:
            rects.append((bx - s / 2, by - s / 2, bx + s / 2, by + s / 2))
        self.rects = np.array(rects, dtype=np.float64)
        self.x, self.y, self.yaw = layout["start"]
        n = int(self.p["lidar"]["num_beams"])
        self.beam_angles = -math.pi + (2 * math.pi / n) * np.arange(n)
        self.collided = False

    def _sim_apply(self, v, w, dt):
        sub = 10
        for _ in range(sub):
            self.yaw += w * dt / sub
            self.x += v * math.cos(self.yaw) * dt / sub
            self.y += v * math.sin(self.yaw) * dt / sub
        self.yaw = (self.yaw + math.pi) % (2 * math.pi) - math.pi
        r = self.p["robot"]["radius_m"]
        cx = np.clip(self.x, self.rects[:, 0], self.rects[:, 2])
        cy = np.clip(self.y, self.rects[:, 1], self.rects[:, 3])
        self.collided = bool(np.any(np.hypot(cx - self.x, cy - self.y) < r))

    def _sim_scan(self):
        # 光線と長方形の交差（スラブ法）をまとめて計算
        ang = self.yaw + self.beam_angles
        dx = np.cos(ang)[:, None]
        dy = np.sin(ang)[:, None]
        eps = 1e-12
        dx = np.where(np.abs(dx) < eps, eps, dx)
        dy = np.where(np.abs(dy) < eps, eps, dy)
        tx1 = (self.rects[None, :, 0] - self.x) / dx
        tx2 = (self.rects[None, :, 2] - self.x) / dx
        ty1 = (self.rects[None, :, 1] - self.y) / dy
        ty2 = (self.rects[None, :, 3] - self.y) / dy
        tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
        tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
        hit = (tmax >= np.maximum(tmin, 0.0))
        t = np.where(hit, np.where(tmin > 0, tmin, 0.0), np.inf)
        ranges = t.min(axis=1)
        rmin = self.p["lidar"]["range_min_m"]
        rmax = self.p["lidar"]["range_max_m"]
        ranges = np.where((ranges < rmin) | (ranges > rmax), 0.0, ranges)  # 範囲外は 0（実機と同じ扱い）
        return ranges, -math.pi, 2 * math.pi / len(self.beam_angles)

    def _sim_pose(self):
        return self.x, self.y, self.yaw

    def _sim_true_collision(self):
        return self.collided
