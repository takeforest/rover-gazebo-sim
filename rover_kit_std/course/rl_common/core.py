"""
学習（Gazebo / 簡易シミュレーター）と実機（rl_drive.py）で共通に使う処理。

Sim2Realで失敗する原因の多くは「学習時と実機で、AIに見せるデータの作り方が
少しだけ違う」ことです。それを防ぐため、観測の作り方はこのファイル1か所にまとめ、
学習側も実機側もこのファイルを読み込んで使います。
"""
import math
import os

import numpy as np
import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_params(path=None):
    """robot_params.yaml を読み込んで辞書で返す。"""
    path = path or os.path.join(_HERE, "robot_params.yaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def wrap_angle(a):
    """角度を -pi 〜 +pi の範囲に収める。"""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def scan_to_sectors(ranges, angle_min, angle_increment, params,
                    range_min=None, range_max=None, apply_mount=True):
    """
    LiDARの全点を、ロボット正面を基準に num_sectors 方向へまとめ、
    各方向で「いちばん近い物までの距離」を返す。

    ・無効な値（0、inf、nan、検出可能範囲外）は「何も見えない」= clip_range として扱う
    ・LiDARの取り付け向き（yaw_offset_deg, reverse）をここで補正する
      （シミュレーターは最初からロボット正面基準なので apply_mount=False で呼ぶ）
    戻り値: 長さ num_sectors の配列（単位 m）。
            index 0 がロボットの真後ろ、中央付近が正面、角度は左回りに増える。
    """
    lp = params["lidar"]
    op = params["observation"]
    n_sec = int(op["num_sectors"])
    clip = float(op["clip_range_m"])
    rmin = float(range_min if range_min is not None else lp["range_min_m"])
    rmax = float(range_max if range_max is not None else lp["range_max_m"])

    r = np.asarray(ranges, dtype=np.float64)
    n = r.shape[0]
    ang = angle_min + angle_increment * np.arange(n)
    if apply_mount:
        if lp.get("reverse", False):
            ang = -ang
        ang = ang + math.radians(float(lp.get("yaw_offset_deg", 0.0)))
    ang = (ang + math.pi) % (2.0 * math.pi) - math.pi

    valid = np.isfinite(r) & (r >= rmin) & (r <= rmax)
    r = np.where(valid, r, clip)
    r = np.minimum(r, clip)

    width = 2.0 * math.pi / n_sec
    idx = np.floor((ang + math.pi) / width).astype(int)
    idx = np.clip(idx, 0, n_sec - 1)
    sectors = np.full(n_sec, clip, dtype=np.float64)
    np.minimum.at(sectors, idx, r)
    return sectors


def goal_in_odom(start_x, start_y, start_yaw, forward_m, left_m):
    """
    「スタート時の向きから見て前に forward_m、左に left_m」のゴールを、
    オドメトリ座標に変換する。実機でも学習でも同じ式を使う。
    """
    gx = start_x + forward_m * math.cos(start_yaw) - left_m * math.sin(start_yaw)
    gy = start_y + forward_m * math.sin(start_yaw) + left_m * math.cos(start_yaw)
    return gx, gy


def goal_relative(x, y, yaw, gx, gy):
    """今の位置・向きから見た、ゴールまでの距離と方向（左がプラス）。"""
    dx, dy = gx - x, gy - y
    dist = math.hypot(dx, dy)
    bearing = wrap_angle(math.atan2(dy, dx) - yaw)
    return dist, bearing


def obs_size(params):
    return int(params["observation"]["num_sectors"]) + 4


def build_obs(sectors, goal_dist, goal_bearing, prev_action, params):
    """
    AIに渡す観測ベクトルを作る（すべて 0〜1 または -1〜1 に正規化）。
      [0 .. num_sectors-1] : 各方向の距離 / clip_range
      [+0] : ゴールまでの距離 / goal_clip
      [+1] : ゴール方向の sin
      [+2] : ゴール方向の cos
      [+3] : 直前の行動番号 / (行動数-1)
    """
    op = params["observation"]
    clip = float(op["clip_range_m"])
    n_act = len(params["actions"])
    s = np.asarray(sectors, dtype=np.float32) / clip
    g = np.array([
        min(goal_dist, float(op["goal_clip_m"])) / float(op["goal_clip_m"]),
        math.sin(goal_bearing),
        math.cos(goal_bearing),
        float(prev_action) / max(1, n_act - 1),
    ], dtype=np.float32)
    return np.concatenate([s, g]).astype(np.float32)


def action_to_cmd(action, params):
    """行動番号 → (前進速度, 回転速度)。"""
    v, w = params["actions"][int(action)]
    return float(v), float(w)


def min_front_distance(sectors, params, half_width_deg=40.0):
    """正面 ±half_width_deg の範囲でいちばん近い距離（安全装置用）。"""
    n_sec = int(params["observation"]["num_sectors"])
    width = 360.0 / n_sec
    centers = -180.0 + width * (np.arange(n_sec) + 0.5)
    mask = np.abs(centers) <= half_width_deg
    return float(np.min(np.asarray(sectors)[mask]))
