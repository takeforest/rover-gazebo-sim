"""
地図なしゴール到達タスクの「ルール」部分。
シミュレーターの種類（簡易2D / Gazebo）に関係なく、ここで
  ・部屋と障害物の配置の作り方
  ・観測の作り方（rl_common.core を使用）
  ・報酬の計算（チームの設定ファイルの重みを使用）
  ・ドメインランダム化
  ・カリキュラム学習
を決めます。シミュレーターごとの違いは _sim_* メソッドだけに閉じ込めます。

【v4】安全装置と脱出動作（rl_common/safety.py、値は robot_params.yaml の safety:）
  AIが選んだ速度は、実機の rl_drive.py と同じ安全装置を通してからシミュレーターに送ります。
  ぶつかりそうな動きは止められ、立ち往生すると「空いている側へ回る → 障害物の横を抜ける → AIに戻す」
  脱出動作が入ります。AIはこの決まりがある世界で学習するので、実機でも同じように動きます。
  info["guard"] … そのステップで安全装置が何をしたか（"" / "stop" / "turn" / "pass"）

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

【追加】進行方向が空いているときの加点（チームの設定ファイル JSON の "reward" の中に書く。書かなければ無効）
  "reward": {
    ...,
    "front_clear": 0.03,              前進を選び、正面が空いているときに毎ステップ足す点（0 または未記入で無効）
    "front_clear_dist_m": 0.5,        正面の一番近い物がこれより遠ければ「空いている」とみなす（m）
    "front_clear_half_deg": 30.0      正面とみなす範囲（左右それぞれ何度か）
  }
  注意：毎ステップ入るので、大きすぎるとゴールに向かわず空いている方へ走り回るほうが得になる。
        1ステップあたりの time の減点（の絶対値）より小さい値から試す。

【追加】スタートとゴールの間に障害物を置く割合（チームの設定ファイル JSON に書く。書かなければ 0 = 従来どおり）
  "blocked_path_prob": 0.4    この割合の部屋では、スタートとゴールを結ぶ直線が必ず障害物にかかるように配置する
                              （残りの部屋は従来どおりのランダム配置。評価用の unseen には使わない）
  info["path_blocked"] で、その部屋の直線が障害物にかかっているかが分かる。
"""
import math
import random

import gymnasium as gym
import numpy as np

from rl_common import core
from rl_common.safety import SafetyGuard

# カリキュラムの段階ごとの設定（障害物の数、部屋の大きさの範囲）
CURRICULUM = [
    # {"n_boxes": 0, "room": (2.6, 2.4)},
    {"n_boxes": 2, "room": (2.4, 2.2)},
    {"n_boxes": 2, "room": (2.2, 2.0)},
    {"n_boxes": 3, "room": (2.2, 2.8)},
    {"n_boxes": 3, "room": (2.8, 2.2)},
]
FINAL_LEVEL = len(CURRICULUM) - 1
# 報酬の項目（info["reward_terms"] と reward_terms.csv の列の順）【追加】
REWARD_TERMS = ["progress", "time", "near_wall", "spin", "front_clear", "goal", "collision", "no_progress"]
BOX_SIZES = [0.20, 0.15, 0.20, 0.25, 0.30, 0.15, 0.20, 0.10]  # 障害物の一辺（m）。Gazeboのモデルと同じ順


def _segment_hits_box(x0, y0, x1, y1, cx, cy, half):
    """線分 (x0,y0)-(x1,y1) が、中心 (cx,cy)・半幅 half の正方形にかかるか。【追加】"""
    t0, t1 = 0.0, 1.0
    dx, dy = x1 - x0, y1 - y0
    for p, q in ((-dx, x0 - (cx - half)), (dx, (cx + half) - x0),
                 (-dy, y0 - (cy - half)), (dy, (cy + half) - y0)):
        if p == 0.0:
            if q < 0.0:
                return False
            continue
        t = q / p
        if p < 0.0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True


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
        self.frames = []      # 評価動画用：毎ステップの (x, y, 向き, 安全装置の状態, 行動, LiDAR 24方向)

        # 【v4】安全装置と脱出動作（実機の rl_drive.py と同じ rl_common/safety.py を使う）
        self.guard = SafetyGuard(self.p)
        self._last_sectors = None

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

        # 【追加】進行方向が空いているときの加点の設定
        #   前進する行動（前進速度が正）を選んだときだけ加点する（その場旋回で正面を空けるだけでは入らない）
        self.forward_actions = {a for a in range(len(self.p["actions"]))
                                if core.action_to_cmd(a, self.p)[0] > 0.0}
        self.w_front_clear = float(self.w.get("front_clear", 0.0) or 0.0)
        self.front_clear_dist = float(self.w.get("front_clear_dist_m", 0.5))
        half = math.radians(float(self.w.get("front_clear_half_deg", 30.0)))
        # scan_to_sectors の並び：index 0 が真後ろ（-180°）、左回りに増える。正面（0°）にかかる方向を選ぶ
        n_sec = int(self.p["observation"]["num_sectors"])
        width = 2.0 * math.pi / n_sec
        self.front_sectors = [i for i in range(n_sec)
                              if (-math.pi + i * width) < half - 1e-9
                              and (-math.pi + (i + 1) * width) > -half + 1e-9]  # 境目ちょうどは含めない

        # 【追加】スタートとゴールの間に障害物を置く割合
        self.blocked_prob = float(team_config.get("blocked_path_prob", 0.0) or 0.0)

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
        robot_r = float(self.p["robot"]["radius_m"])

        def blocked(x0, y0, x1, y1):
            # ロボットの半径の分だけ箱を太らせて判定する（まっすぐ進むとぶつかる＝間に障害物がある）
            return any(_segment_hits_box(x0, y0, x1, y1, b[0], b[1], b[2] / 2 + robot_r) for b in boxes)

        # 【追加】この部屋で「間に障害物あり」を必須にするか（割合が 0 のときは乱数を使わず従来と同じ部屋になる）
        want_blocked = (not self.unseen and self.blocked_prob > 0 and len(boxes) > 0
                        and self.rng.random() < self.blocked_prob)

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
            if (free(sx, sy) and free(gx, gy) and 0.6 <= d <= 2.0
                    and (not want_blocked or blocked(sx, sy, gx, gy))):
                break
        else:
            return None  # 見つからなかった → 箱の配置からやり直す
        syaw = self.rng.uniform(-math.pi, math.pi)
        return {"w": w, "h": h, "boxes": boxes, "start": (sx, sy, syaw), "goal_world": (gx, gy),
                "path_blocked": blocked(sx, sy, gx, gy)}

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
        self.guard.reset()
        self._last_sectors = info["sectors"]
        self.prev_dist = info["goal_dist"]
        self.check_dist = info["goal_dist"]  # 【追加】進んでいない判定の基準（確認のたびに更新）
        self.trajectory = [(sx, sy)]
        self.frames = [(sx, sy, syaw, "", -1, np.asarray(info["sectors"], dtype=np.float32))]
        return obs, info

    def _observe(self):
        ranges, a_min, a_inc = self._sim_scan()
        # 衝突の判定には、ランダム化の雑音を足す前の距離を使う（雑音で「ぶつかった」ことにならないように）。
        # 雑音（最大 0.03m）を足した360点の最小値は、実際より数cm近く出るため、
        # 0.15m 以上離れていても衝突と判定され、学習と評価の成功率が低く出ていた。
        _rc = np.asarray(ranges, dtype=np.float64)
        _rc = _rc[np.isfinite(_rc) & (_rc > 0)]
        self._true_min = float(np.min(_rc)) if _rc.size else float("inf")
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
        # 安全装置：直前の LiDAR（AIが見たのと同じ、雑音入りの観測）で確かめる。実機と同じ順番。
        v, w = self.guard.filter(v, w, self._last_sectors)
        self._sim_apply(v * self.dr_p["lin_scale"], w * self.dr_p["ang_scale"], self.dt)
        self.steps += 1

        self.prev_action = action
        obs, info = self._observe()
        self._last_sectors = info["sectors"]
        tp = self.p["task"]
        dist = info["goal_dist"]
        min_r = info["min_range"]

        # 【変更】報酬を項目ごとに分けて計算し、合計を報酬にする（項目ごとの値は info["reward_terms"] で見られる）
        terms = dict.fromkeys(REWARD_TERMS, 0.0)
        terms["progress"] = self.w["progress"] * (self.prev_dist - dist)  # ゴールに近づいた距離
        terms["time"] = self.w["time"]                                     # 時間経過（マイナス）
        if min_r < tp["near_dist_m"]:
            terms["near_wall"] = self.w["near_wall"]                       # 壁に近すぎ（マイナス）
        if action in self.spin_actions:                                    # 番号ではなく中身で判定
            terms["spin"] = self.w["spin"]                                 # その場旋回（マイナス）
        front_min = float(np.min(np.asarray(info["sectors"])[self.front_sectors]))
        front_clear = action in self.forward_actions and front_min > self.front_clear_dist
        if front_clear:
            terms["front_clear"] = self.w_front_clear                      # 正面が空いていて前進（プラス）
        self.prev_dist = dist

        success = dist < tp["goal_radius_m"]
        collision = (self._true_min < tp["collision_dist_m"]) or self._sim_true_collision()
        # 決めた時間ごとに、前回確かめた時よりゴールから遠ければ罰を与えて終了する。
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
            terms["goal"] = self.w["goal"]
        if collision:
            terms["collision"] = self.w["collision"]
        if no_progress:
            terms["no_progress"] = self.w_no_progress
        reward = float(sum(terms.values()))
        terminated = success or collision or no_progress
        truncated = timeout and not terminated

        px, py, pyaw = self._sim_pose()
        self.trajectory.append((px, py))
        self.frames.append((px, py, pyaw, self.guard.last_mode, action,
                            np.asarray(info["sectors"], dtype=np.float32)))
        info.update({"is_success": success, "collision": collision, "timeout": truncated,
                     "no_progress": no_progress, "front_clear": front_clear,
                     "path_blocked": bool(self.layout.get("path_blocked", False)),
                     "guard": self.guard.last_mode,
                     "reward_terms": terms})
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