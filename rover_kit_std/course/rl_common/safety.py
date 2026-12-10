"""
安全装置と脱出動作（学習と実機で共通）。

AIが選んだ速度 (v, w) を、ロボットに送る直前にこのクラスで確かめ、
危ないときは止めたり、立ち往生したときは脱出動作に切り替えたりします。
学習（Gazebo / 簡易シミュレーター）と実機（rl_drive.py）の両方が
このファイルを使うので、AIは「実機と同じ安全装置がある世界」で学習します。

値はすべて robot_params.yaml の safety: に書きます（ここには書かない）。

■ 安全装置（毎回）
  ・まっすぐ前進  ：車体の幅（左右 half_w_m）の通り道の先 fwd_m 以内に物があれば止める
  ・左前・右前へ  ：曲がる側（正面〜横）の通り道に物があるか、曲がる側の横が side_stop_m より近ければ、
                    前に進む分だけ止めて、その場で向きだけ変える
  ・後ろへ下がる  ：後ろの通り道（rear_m 以内）に物があれば止める
  ・（実機だけ）正面の大半が測れない（近すぎて LiDAR の無効値）ときも、前進を止める

■ 脱出動作（escape: true のとき）
  1. 前進が block_sec 秒続けて止められたら、空いている側へ turn_w で回る
     （正面の通り道が clear_m まで空くか、turn_max_sec 秒たつまで）
  2. 回り終えたら、障害物が横にある間は pass_v でまっすぐ進んで抜けきる
     （横が pass_clear_m より空くか、pass_sec 秒たつか、正面がふさがるまで）
  3. AI に操作を戻す（AI がゴールの方へ向きを戻す）
"""
import math

import numpy as np

DEFAULTS = {
    "enabled": True,
    "half_w_m": 0.13,
    "fwd_m": 0.20,
    "rear_m": 0.18,
    "side_deg": 90.0,
    "side_stop_m": 0.18,
    "invalid_ratio_stop": 0.5,
    "escape": True,
    "block_sec": 1.0,
    "turn_w": 0.4,
    "turn_max_sec": 4.0,
    "clear_m": 0.35,
    "pass_sec": 4.0,
    "pass_clear_m": 0.35,
    "pass_v": 0.05,
}

# 状態の名前（画面表示・動画用）
MODE_AI = ""          # AI がそのまま操作
MODE_STOP = "stop"    # 安全装置で止めた／前進分を止めた
MODE_TURN = "turn"    # 脱出：空いている側へ回っている
MODE_PASS = "pass"    # 脱出：障害物の横を抜けている


def safety_params(params):
    """robot_params.yaml の safety: に、書かれていない値を既定値で補って返す。"""
    s = dict(DEFAULTS)
    s.update((params or {}).get("safety") or {})
    return s


class SafetyGuard:
    def __init__(self, params):
        self.s = safety_params(params)
        self.hz = float(params["lidar"]["control_hz"])
        self.reset()

    # ---------- 外から呼ぶ ----------
    def reset(self):
        """新しい走行（エピソード）を始めるときに呼ぶ。"""
        self.mode = MODE_AI
        self.left_steps = 0
        self.turn_dir = 0.0
        self.block = 0
        self.last_mode = MODE_AI

    def filter(self, v, w, sectors, front_invalid=0.0):
        """
        AI が選んだ (v, w) を確かめて、実際に送る (v, w) を返す。
          sectors       : core.scan_to_sectors の結果（index 0 が真後ろ、左回り）
          front_invalid : 正面 ±40° のうち LiDAR が測れなかった点の割合（実機だけ。学習は 0）
        戻り値の後、self.last_mode に何をしたか（MODE_*）が入る。
        """
        s = self.s
        if not s["enabled"]:
            self.last_mode = MODE_AI
            return v, w
        sec = np.asarray(sectors, dtype=np.float64)
        n = sec.shape[0]
        width = 2.0 * math.pi / n
        ang = -math.pi + (np.arange(n) + 0.5) * width   # 各方向の中心角（0 が正面、左がプラス）
        x = sec * np.cos(ang)
        y = sec * np.sin(ang)

        def corridor(lo_deg, hi_deg, reach, back=False):
            """角度 lo〜hi の範囲で、車体の幅の通り道（前 or 後ろ reach m 以内）に物があるか。"""
            m = (ang >= math.radians(lo_deg)) & (ang <= math.radians(hi_deg))
            xx = -x if back else x
            return bool(np.any(m & (xx > 0) & (xx < reach) & (np.abs(y) < s["half_w_m"])))

        def nearest(lo_deg, hi_deg):
            m = (ang >= math.radians(lo_deg)) & (ang <= math.radians(hi_deg))
            return float(np.min(sec[m])) if m.any() else 99.0

        left = nearest(0, s["side_deg"])
        right = nearest(-s["side_deg"], 0)
        fwd_blocked = corridor(-90, 90, s["fwd_m"]) or front_invalid > s["invalid_ratio_stop"]

        # ---- 脱出動作の途中 ----
        if s["escape"] and self.mode == MODE_TURN:
            self.left_steps -= 1
            if not corridor(-90, 90, s["clear_m"]) or self.left_steps <= 0:
                self.mode = MODE_PASS
                self.left_steps = int(s["pass_sec"] * self.hz)
            self.last_mode = MODE_TURN
            return 0.0, self.turn_dir
        if s["escape"] and self.mode == MODE_PASS:
            self.left_steps -= 1
            side = left if self.turn_dir < 0 else right   # 右へ回ったら、障害物は左にある
            if self.left_steps <= 0 or side > s["pass_clear_m"] or fwd_blocked:
                self.mode = MODE_AI
            else:
                self.last_mode = MODE_PASS
                return s["pass_v"], 0.0

        # ---- 安全装置 ----
        stopped = False
        if v > 0 and w == 0 and fwd_blocked:
            v, w = 0.0, 0.0
            stopped = True
        elif v > 0 and w > 0 and (corridor(-30, 90, s["fwd_m"]) or left < s["side_stop_m"]
                                  or front_invalid > s["invalid_ratio_stop"]):
            v = 0.0
            stopped = True
        elif v > 0 and w < 0 and (corridor(-90, 30, s["fwd_m"]) or right < s["side_stop_m"]
                                  or front_invalid > s["invalid_ratio_stop"]):
            v = 0.0
            stopped = True
        elif v < 0 and (corridor(-180, -90, s["rear_m"], back=True)
                        or corridor(90, 180, s["rear_m"], back=True)):
            v = 0.0
            self.last_mode = MODE_STOP
            self.block = 0
            return v, w

        # ---- 立ち往生の検知 → 脱出動作へ ----
        if s["escape"]:
            self.block = self.block + 1 if stopped else 0
            if self.block >= int(s["block_sec"] * self.hz):
                self.block = 0
                self.mode = MODE_TURN
                self.left_steps = int(s["turn_max_sec"] * self.hz)
                self.turn_dir = s["turn_w"] if nearest(0, 120) >= nearest(-120, 0) else -s["turn_w"]
                self.last_mode = MODE_TURN
                return 0.0, self.turn_dir
        self.last_mode = MODE_STOP if stopped else MODE_AI
        return v, w
