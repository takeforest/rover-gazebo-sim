"""
地図なしゴール到達タスクの「ルール」部分。
シミュレーターの種類（簡易2D / Gazebo）に関係なく、ここで
  ・部屋と障害物の配置の作り方
  ・観測の作り方（rl_common.core を使用）
  ・報酬の計算（チームの設定ファイルの重みを使用）
  ・ドメインランダム化
  ・カリキュラム学習
を決めます。シミュレーターごとの違いは _sim_* メソッドだけに閉じ込めます。

【追加】進んでいない判定（チームの設定ファイル JSON の "reward" の中に書く。書かなければ無効）
  "reward": {
    ...,
    "no_progress": -50.0,             悪化していたときの罰（その時点でエピソード終了）
    "no_progress_check_sec": 20.0,    何秒ごとに確かめるか（0 または未記入で無効）
    "no_progress_margin_m": -0.1      前回確かめた時の距離＋この値より遠ければ「悪化」とみなす
                                      （マイナスにすると「この分だけは近づいていること」が条件になる）
  }
  確かめ方：スタート時の距離を基準にし、check_sec ごとに今の距離と比べる。
  悪化していなければ今の距離を次の基準にして、同じ確認を繰り返す（20秒・40秒・60秒…）。【変更】
"""
import math
import random

import gymnasium as gym
import numpy as np

from rl_common import core

# カリキュラムの段階ごとの設定（障害物の数、部屋の大きさの範囲）
CURRICULUM = [
    # {"n_boxes": 0, "room": (2.6, 2.4)},
    {"n_boxes": 2, "room": (2.4, 2.2)},
    {"n_boxes": 2, "room": (2.2, 2.0)},
    {"n_boxes": 3, "room": (2.2, 2.8)},
    {"n_boxes": 3, "room": (2.8, 2.2)},
]
FINAL_LEVEL = len(CURRICULUM) - 1
BOX_SIZES = [0.20, 0.15, 0.20, 0.25, 0.30, 0.15, 0.20, 0.10]  # 障害物の一辺（m）。Gazeboのモデルと同じ順


class RoverGoalEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, team_config, params=None, seed=0, unseen=False):
        super().__init__()
        self.p = params or core.load_params()
        self.cfg = team_config
        self.w = team_config["reward"]
        self.dr = bool(team_config.get("domain_randomization", False))
        self.curriculum = bool(team_config.get("curriculum", False))
        self.level = 0 if self.curriculum else FINAL_LEVEL
        self.unseen = unseen  # 評価用：学習で使わない種類の部屋
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        n_obs = core.obs_size(self.p)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(n_obs,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(len(self.p["actions"]))

        self.hz = float(self.p["lidar"]["control_hz"])
        self.dt = 1.0 / self.hz
        self.max_steps = int(self.p["task"]["episode_seconds"] * self.hz)
        self.trajectory = []  # 評価動画用の走行記録

        # 【追加】その場旋回の行動（前進速度0で回転する行動）を番号ではなく中身で見分ける。
        # actions の並びや数を変えても、旋回の減点が正しく入る。
        self.spin_actions = set()
        for a in range(len(self.p["actions"])):
            v_a, w_a = core.action_to_cmd(a, self.p)
            if v_a == 0.0 and w_a != 0.0:
                self.spin_actions.add(a)

        # 【追加】進んでいない判定の設定（報酬設計なので "reward" の中から読む）
        check_sec = float(self.w.get("no_progress_check_sec", 0.0) or 0.0)
        self.no_progress_step = int(round(check_sec * self.hz)) if check_sec > 0 else 0
        self.no_progress_margin = float(self.w.get("no_progress_margin_m", 0.0))
        self.w_no_progress = float(self.w.get("no_progress", 0.0))

    # ---------- 外から呼ぶ ----------
    def set_level(self, level):
        """カリキュラムの段階を変える（学習スクリプトから呼ばれる）。"""
        if self.curriculum:
            self.level = int(max(0, min(FINAL_LEVEL, level)))

    # ---------- 配置の生成 ----------
    def _make_layout(self):
        # 条件を満たすスタートとゴールが見つかるまで、箱の配置からやり直す。
        # 【検証で変更】元は500回試して見つからないと「条件を満たさない最後の候補」をそのまま使っており、
        # 最終段階では配置の約23%が「障害物の中や直近からスタート」になっていた。
        for _ in range(200):
            layout = self._try_layout()
            if layout is not None:
                return layout
        raise RuntimeError("部屋の配置を作れません（部屋が狭すぎるか障害物が多すぎます）")

    def _try_layout(self):
        lv = CURRICULUM[self.level]
        lo, hi = lv["room"]
        if self.unseen:
            # 学習では使わない種類：細長い部屋、障害物多め
            w = self.rng.uniform(1.0, 1.3)
            h = self.rng.uniform(2.0, 2.6)
            n_boxes = 7
        else:
            w = self.rng.uniform(lo, hi)
            h = self.rng.uniform(lo, hi)
            n_boxes = lv["n_boxes"]
        margin = 0.20
        boxes = []
        for i in range(n_boxes):
            s = BOX_SIZES[i]
            for _ in range(50):
                bx = self.rng.uniform(-w / 2 + margin + s / 2, w / 2 - margin - s / 2)
                by = self.rng.uniform(-h / 2 + margin + s / 2, h / 2 - margin - s / 2)
                if all(abs(bx - b[0]) > (s + b[2]) / 2 + 0.25 or abs(by - b[1]) > (s + b[2]) / 2 + 0.25
                       for b in boxes):
                    boxes.append((bx, by, s, i))
                    break
        # スタートとゴール：壁と障害物から離れた場所、距離 0.6〜2.0m
        clear = self.p["robot"]["radius_m"] + 0.12

        def free(x, y):
            if abs(x) > w / 2 - clear or abs(y) > h / 2 - clear:
                return False
            return all(abs(x - b[0]) > b[2] / 2 + clear or abs(y - b[1]) > b[2] / 2 + clear for b in boxes)

        for _ in range(500):
            sx = self.rng.uniform(-w / 2, w / 2)
            sy = self.rng.uniform(-h / 2, h / 2)
            gx = self.rng.uniform(-w / 2, w / 2)
            gy = self.rng.uniform(-h / 2, h / 2)
            d = math.hypot(gx - sx, gy - sy)
            if free(sx, sy) and free(gx, gy) and 0.6 <= d <= 2.0:
                break
        else:
            return None  # 見つからなかった → 箱の配置からやり直す
        syaw = self.rng.uniform(-math.pi, math.pi)
        return {"w": w, "h": h, "boxes": boxes, "start": (sx, sy, syaw), "goal_world": (gx, gy)}

    # ---------- ドメインランダム化 ----------
    def _sample_dr(self):
        if not self.dr:
            return {"lin_scale": 1.0, "ang_scale": 1.0, "delay": 0, "noise": 0.0,
                    "dropout": 0.0, "odom_scale": 1.0, "odom_yaw_bias": 0.0}
        return {
            "lin_scale": self.rng.uniform(0.8, 1.2),       # 車輪の速さのばらつき・床の滑り
            "ang_scale": self.rng.uniform(0.8, 1.2),
            "delay": self.rng.choice([0, 0, 1, 1, 2]),      # Wi-Fiの遅れ（ステップ数）
            "noise": self.rng.uniform(0.005, 0.03),         # LiDARの誤差（m）
            "dropout": self.rng.uniform(0.0, 0.08),         # LiDARの欠け（割合）
            "odom_scale": self.rng.uniform(0.95, 1.05),     # オドメトリの距離の誤差
            "odom_yaw_bias": self.rng.uniform(-0.05, 0.05), # オドメトリの向きの誤差（rad）
        }

    def _corrupt_scan(self, ranges):
        r = np.asarray(ranges, dtype=np.float64).copy()
        if self.dr_p["noise"] > 0:
            r = r + self.np_rng.normal(0.0, self.dr_p["noise"], size=r.shape)
        if self.dr_p["dropout"] > 0:
            mask = self.np_rng.random(r.shape) < self.dr_p["dropout"]
            r[mask] = 0.0  # 実機のX2系は無効点を 0 で返すことが多い
        return r

    def _odom_view(self, x, y, yaw):
        """ランダム化されたオドメトリ（スタート地点からの移動量をゆがめる）。"""
        sx, sy, syaw = self.true_start
        dx, dy = (x - sx) * self.dr_p["odom_scale"], (y - sy) * self.dr_p["odom_scale"]
        b = self.dr_p["odom_yaw_bias"]
        ox = sx + dx * math.cos(b) - dy * math.sin(b)
        oy = sy + dx * math.sin(b) + dy * math.cos(b)
        return ox, oy, core.wrap_angle(yaw + b)

    # ---------- Gym のメソッド ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(seed)
            self.np_rng = np.random.default_rng(seed)
        self.layout = (options or {}).get("layout") or self._make_layout()
        self.dr_p = self._sample_dr()
        self._sim_reset(self.layout)
        self.true_start = self._sim_pose()
        # ゴールは「スタートから見て前に何m・左に何m」で与える（実機と同じ）
        sx, sy, syaw = self.true_start
        gx, gy = self.layout["goal_world"]
        dx, dy = gx - sx, gy - sy
        self.goal_fwd = dx * math.cos(syaw) + dy * math.sin(syaw)
        self.goal_left = -dx * math.sin(syaw) + dy * math.cos(syaw)
        self.goal_odom = core.goal_in_odom(sx, sy, syaw, self.goal_fwd, self.goal_left)
        self.prev_action = 0
        self.action_queue = [0] * self.dr_p["delay"]
        self.steps = 0
        obs, info = self._observe()
        self.prev_dist = info["goal_dist"]
        self.check_dist = info["goal_dist"]  # 【追加】進んでいない判定の基準（確認のたびに更新）
        self.trajectory = [(sx, sy)]
        return obs, info

    def _observe(self):
        ranges, a_min, a_inc = self._sim_scan()
        ranges = self._corrupt_scan(ranges)
        sectors = core.scan_to_sectors(ranges, a_min, a_inc, self.p, apply_mount=False)
        x, y, yaw = self._odom_view(*self._sim_pose())
        dist, bearing = core.goal_relative(x, y, yaw, *self.goal_odom)
        obs = core.build_obs(sectors, dist, bearing, self.prev_action, self.p)
        return obs, {"goal_dist": dist, "min_range": float(np.min(sectors)), "sectors": sectors}

    def step(self, action):
        action = int(action)
        # 通信遅延の再現：実際に実行されるのは少し前の行動
        self.action_queue.append(action)
        executed = self.action_queue.pop(0)
        v, w = core.action_to_cmd(executed, self.p)
        self._sim_apply(v * self.dr_p["lin_scale"], w * self.dr_p["ang_scale"], self.dt)
        self.steps += 1

        self.prev_action = action
        obs, info = self._observe()
        tp = self.p["task"]
        dist = info["goal_dist"]
        min_r = info["min_range"]

        reward = self.w["progress"] * (self.prev_dist - dist)  # ゴールに近づいた距離
        reward += self.w["time"]                                 # 時間経過（マイナス）
        if min_r < tp["near_dist_m"]:
            reward += self.w["near_wall"]                        # 壁に近すぎ（マイナス）
        if action in self.spin_actions:                          # 【変更】番号ではなく中身で判定
            reward += self.w["spin"]                             # その場旋回（マイナス）
        self.prev_dist = dist

        success = dist < tp["goal_radius_m"]
        collision = (min_r < tp["collision_dist_m"]) or self._sim_true_collision()
        # 【変更】決めた時間ごとに、前回確かめた時よりゴールから遠ければ罰を与えて終了する。
        # 悪化していなければ、今の距離を次の基準にする。
        no_progress = False
        if (not success and not collision
                and self.no_progress_step > 0 and self.steps % self.no_progress_step == 0):
            if dist > self.check_dist + self.no_progress_margin:
                no_progress = True
            else:
                self.check_dist = dist
        timeout = self.steps >= self.max_steps
        if success:
            reward += self.w["goal"]
        if collision:
            reward += self.w["collision"]
        if no_progress:
            reward += self.w_no_progress
        terminated = success or collision or no_progress
        truncated = timeout and not terminated

        px, py, _ = self._sim_pose()
        self.trajectory.append((px, py))
        info.update({"is_success": success, "collision": collision, "timeout": truncated,
                     "no_progress": no_progress})
        return obs, float(reward), terminated, truncated, info

    # ---------- シミュレーターごとに実装する部分 ----------
    def _sim_reset(self, layout):
        raise NotImplementedError

    def _sim_apply(self, v, w, dt):
        raise NotImplementedError

    def _sim_scan(self):
        """(ranges, angle_min, angle_increment) を返す。"""
        raise NotImplementedError

    def _sim_pose(self):
        """真の位置 (x, y, yaw) を返す。"""
        raise NotImplementedError

    def _sim_true_collision(self):
        return False
