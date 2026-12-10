"""
学習したAIの走りを、上から見た動画（GIF と、ffmpeg があれば MP4）にします。

  python3 sim_video.py --run outputs/test                 # 簡易シミュレーターで作る（数十秒）
  python3 sim_video.py --run outputs/test --backend gz    # Gazebo で作る

動画に描くもの
  ・部屋の壁、障害物（灰色）、ゴール（赤い円）
  ・ロボット（円と向きの線）、通った跡
      跡の色：青 = AI が操作 / 橙 = 安全装置が止めた / 赤 = 脱出（回る） / 紫 = 脱出（横を抜ける）
  ・LiDAR（AI が見ている24方向の距離。薄い線）
  ・経過時間、AI が選んだ行動、安全装置の状態、結果（成功 / 衝突 / 時間切れ）

evaluate.py からも呼ばれ、学習結果のフォルダに次の動画を作ります。
  sim_final.gif（.mp4）  完成したAIが4種類の部屋を走る様子（2×2 画面）
      練習の部屋（障害物3個） / ゴールとの間に障害物 / 障害物のない道 / 未知の部屋（細長い・障害物7個）
"""
import argparse
import json
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "course"))
sys.path.insert(0, "/app")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

JP = False
for _f in ("Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "TakaoGothic"):
    try:
        from matplotlib import font_manager
        font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.family"] = _f
        JP = True
        break
    except Exception:
        pass

# MP4 用の ffmpeg：入っていなければ imageio-ffmpeg 付属のものを使う（なければ GIF だけ作る）
if not shutil.which("ffmpeg"):
    try:
        import imageio_ffmpeg
        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass

MODE_COLOR = {"": "#1f77b4", "stop": "#ff7f0e", "turn": "#d62728", "pass": "#9467bd"}
if JP:
    MODE_TEXT = {"": "AI が操作", "stop": "安全装置：停止", "turn": "脱出：回る", "pass": "脱出：横を抜ける"}
    RESULT_TEXT = {"SUCCESS": "成功", "COLLISION": "衝突", "TIMEOUT": "時間切れ", "NO_PROGRESS": "進まず終了"}
else:
    MODE_TEXT = {"": "AI", "stop": "guard: stop", "turn": "escape: turn", "pass": "escape: pass"}
    RESULT_TEXT = {"SUCCESS": "SUCCESS", "COLLISION": "COLLISION", "TIMEOUT": "TIMEOUT", "NO_PROGRESS": "NO PROGRESS"}

SCENES_JP = [("hard", "練習の部屋"), ("blocked", "ゴールとの間に障害物"), ("open", "障害物のない道"), ("unseen", "未知の部屋")]
SCENES_EN = [("hard", "training room"), ("blocked", "obstacle in the way"), ("open", "open path"), ("unseen", "unseen room")]


def action_label(params, a):
    if a < 0:
        return ""
    v, w = params["actions"][a]
    if JP:
        if v > 0:
            return "前進" if w == 0 else ("左前へ" if w > 0 else "右前へ")
        if v < 0:
            return "後進" if w == 0 else ("左後ろへ" if w > 0 else "右後ろへ")
        return "その場で左旋回" if w > 0 else "その場で右旋回"
    return f"v={v:+.2f} w={w:+.2f}"


def run_episode(model, env, seed):
    """1回走らせて、動画に必要なものを返す。"""
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(int(a))
        done = term or trunc
    if info["is_success"]:
        res = "SUCCESS"
    elif info["collision"]:
        res = "COLLISION"
    elif info.get("no_progress"):
        res = "NO_PROGRESS"
    else:
        res = "TIMEOUT"
    return {"layout": env.layout, "frames": list(env.frames), "result": res,
            "params": env.p, "hz": env.hz}


def render(episodes, titles, path, every=2, fps=10, dpi=60):
    """episodes を並べた動画を作る。every ステップごとに1コマ（既定：2倍速）。
    path は拡張子なし。GIF は必ず、MP4 は ffmpeg があるときだけ作る。作ったファイルの一覧を返す。"""
    n = len(episodes)
    cols = 1 if n == 1 else 2
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.9 * rows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.axis("off")
    n_frames = max(len(e["frames"]) for e in episodes)
    idxs = list(range(0, n_frames, every))
    if idxs[-1] != n_frames - 1:
        idxs.append(n_frames - 1)
    idxs += [n_frames - 1] * int(fps * 1.5)  # 最後に少し止める

    artists = []
    for ax, ep, title in zip(axes, episodes, titles):
        lay, p = ep["layout"], ep["params"]
        w, h = lay["w"], lay["h"]
        ax.add_patch(Rectangle((-w / 2, -h / 2), w, h, fill=False, lw=2, color="0.2"))
        for bx, by, s, _ in lay["boxes"]:
            ax.add_patch(Rectangle((bx - s / 2, by - s / 2), s, s, color="0.55"))
        gx, gy = lay["goal_world"]
        ax.add_patch(Circle((gx, gy), p["task"]["goal_radius_m"], color="tab:red", alpha=0.25))
        ax.plot([gx], [gy], marker="x", color="tab:red")
        sx, sy, _ = lay["start"]
        ax.plot([sx], [sy], marker="s", color="0.3", ms=4)
        lim = max(w, h) / 2 + 0.15
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=11)
        rays = LineCollection([], colors="tab:green", linewidths=0.6, alpha=0.35)
        ax.add_collection(rays)
        trail = LineCollection([], linewidths=2.0)
        ax.add_collection(trail)
        body = Circle((sx, sy), p["robot"]["radius_m"], fc="white", ec="black", lw=1.2, zorder=5)
        ax.add_patch(body)
        head, = ax.plot([], [], color="black", lw=2, zorder=6)
        txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=8.5,
                      bbox=dict(fc="white", ec="0.7", alpha=0.85))
        res = ax.text(0.5, 0.5, "", transform=ax.transAxes, ha="center", va="center", fontsize=20,
                      fontweight="bold", color="black", alpha=0.85)
        artists.append((ep, rays, trail, body, head, txt, res))

    legend = [plt.Line2D([], [], color=MODE_COLOR[k], lw=3, label=MODE_TEXT[k]) for k in ("", "stop", "turn", "pass")]
    fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    def update(fi):
        k = idxs[fi]
        out = []
        for ep, rays, trail, body, head, txt, res in artists:
            fr = ep["frames"]
            i = min(k, len(fr) - 1)
            x, y, yaw, mode, act, sec = fr[i]
            pts = np.array([[f[0], f[1]] for f in fr[: i + 1]])
            if len(pts) >= 2:
                segs = np.stack([pts[:-1], pts[1:]], axis=1)
                trail.set_segments(segs)
                trail.set_color([MODE_COLOR.get(f[3], "#1f77b4") for f in fr[1: i + 1]])
            nsec = len(sec)
            ang = yaw - math.pi + (np.arange(nsec) + 0.5) * 2 * math.pi / nsec
            d = np.minimum(np.asarray(sec, dtype=float), 3.0)
            rays.set_segments([[(x, y), (x + r * math.cos(a), y + r * math.sin(a))] for r, a in zip(d, ang)])
            body.center = (x, y)
            body.set_edgecolor(MODE_COLOR.get(mode, "black"))
            L = ep["params"]["robot"]["radius_m"] * 1.4
            head.set_data([x, x + L * math.cos(yaw)], [y, y + L * math.sin(yaw)])
            t = i / ep["hz"]
            lab = "時間" if JP else "time"
            txt.set_text(f"{lab} {t:5.1f} s\n{action_label(ep['params'], act)}\n{MODE_TEXT.get(mode, mode)}")
            if i == len(fr) - 1:
                r = ep["result"]
                res.set_text(RESULT_TEXT[r])
                res.set_color({"SUCCESS": "tab:green", "COLLISION": "tab:red"}.get(r, "tab:orange"))
            else:
                res.set_text("")
            out += [rays, trail, body, head, txt, res]
        return out

    anim = animation.FuncAnimation(fig, update, frames=len(idxs), interval=1000 / fps, blit=False)
    made = []
    gif = path + ".gif"
    anim.save(gif, writer=animation.PillowWriter(fps=fps), dpi=dpi)
    made.append(gif)
    if animation.FFMpegWriter.isAvailable():
        try:
            mp4 = path + ".mp4"
            anim.save(mp4, writer=animation.FFMpegWriter(fps=fps, bitrate=1800), dpi=110)
            made.append(mp4)
        except Exception as e:  # MP4 が作れなくても GIF はある
            print(f"[動画] MP4 は作れませんでした：{e}", flush=True)
    plt.close(fig)
    return made


def scene_episodes(model, env, seeds=(13000, 15000, 17000, 20000)):
    """4種類の部屋を1回ずつ走らせる（評価と同じ条件の作り方）。"""
    from envs.base_env import FINAL_LEVEL
    keep = (env.level, env.blocked_prob, env.unseen, env.dr)
    eps = []
    for (tag, _), seed in zip(SCENES_JP, seeds):
        env.level = FINAL_LEVEL
        env.unseen = tag == "unseen"
        env.blocked_prob = {"hard": keep[1] if keep[1] > 0 else 0.3, "blocked": 1.0, "open": 0.0, "unseen": 0.0}[tag]
        if tag == "unseen":
            env.dr = True
        eps.append(run_episode(model, env, seed))
    env.level, env.blocked_prob, env.unseen, env.dr = keep
    titles = [t for _, t in (SCENES_JP if JP else SCENES_EN)]
    return eps, titles


def make_final_video(model, env, run_dir):
    eps, titles = scene_episodes(model, env)
    files = render(eps, titles, os.path.join(run_dir, "sim_final"))
    return {"files": [os.path.basename(f) for f in files],
            "results": {tag: e["result"] for (tag, _), e in zip(SCENES_JP, eps)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="学習結果のフォルダ（final.zip と team_config.json があるところ）")
    ap.add_argument("--backend", choices=["kinematic", "gz"], default="kinematic")
    ap.add_argument("--model", default=None, help="使うAI（省略時は --run の final.zip）")
    ap.add_argument("--world", default=os.path.join(HERE, "world.sdf"))
    a = ap.parse_args()
    from stable_baselines3 import PPO
    from evaluate import make_env
    with open(os.path.join(a.run, "team_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    model = PPO.load(a.model or os.path.join(a.run, "final.zip"), device="cpu")
    env = make_env(a.backend, cfg, seed=10000, unseen=False, world_path=a.world)
    info = make_final_video(model, env, a.run)
    if hasattr(env, "close"):
        env.close()
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
