"""
学習済みAIを評価し、チームに返す結果を作ります。

  python3 evaluate.py --run outputs/test --backend kinematic --episodes 50

作るもの（--run のフォルダに追加）:
  summary.json         2種類の成功率など
  learning_curve.png   学習曲線
  growth_1_early.gif   学習初期のAIの走り
  growth_2_mid.gif     学習中盤のAIの走り
  growth_3_final.gif   完成したAIの走り（3本とも同じ部屋・同じスタートとゴール）
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "course"))
sys.path.insert(0, "/app")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from envs.base_env import FINAL_LEVEL  # noqa: E402

# 日本語フォント（入っていれば使う。なければ英語表記になる）
for _f in ("Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "TakaoGothic"):
    try:
        from matplotlib import font_manager
        font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.family"] = _f
        break
    except Exception:
        pass


def make_env(backend, cfg, seed, unseen, dr_override=None, world_path=None):
    c = dict(cfg)
    c["curriculum"] = False  # 評価は常に最終段階（障害物あり）
    if dr_override is not None:
        c["domain_randomization"] = dr_override
    if backend == "kinematic":
        from envs.kinematic_env import KinematicRoverEnv
        env = KinematicRoverEnv(c, seed=seed, unseen=unseen)
    else:
        from envs.gz_env import GzRoverEnv
        env = GzRoverEnv(c, world_path=world_path, rank=900 + seed % 50, seed=seed, unseen=unseen)
    env.level = FINAL_LEVEL
    return env


def run_episodes(model, env, n, seed0):
    res = {"success": 0, "collision": 0, "timeout": 0}
    for ep in range(n):
        obs, info = env.reset(seed=seed0 + ep)
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(int(a))
            done = term or trunc
        if info["is_success"]:
            res["success"] += 1
        elif info["collision"]:
            res["collision"] += 1
        else:
            res["timeout"] += 1
    res["episodes"] = n
    res["success_rate"] = round(res["success"] / n, 3)
    return res


def plot_curve(run_dir):
    path = os.path.join(run_dir, "progress.csv")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    x = [int(r["timesteps"]) for r in rows]
    sr = [float(r["success_rate"]) * 100 for r in rows]
    mr = [float(r["mean_reward"]) for r in rows]
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(x, sr, color="tab:green", label="success rate (%)")
    ax1.set_xlabel("training steps")
    ax1.set_ylabel("success rate (%)  [last 100 episodes]")
    ax1.set_ylim(0, 100)
    ax2 = ax1.twinx()
    ax2.plot(x, mr, color="tab:gray", alpha=0.6, label="mean reward")
    ax2.set_ylabel("mean reward")
    lv = [int(r["curriculum_level"]) for r in rows]
    for i in range(1, len(lv)):
        if lv[i] != lv[i - 1]:
            ax1.axvline(x[i], color="tab:blue", ls="--", lw=0.8)
    ax1.set_title("Learning curve (dashed: curriculum level up)")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "learning_curve.png"), dpi=120)
    plt.close(fig)


def record_gif(model, env, seed, path, title):
    obs, info = env.reset(seed=seed)
    lay = env.layout
    frames = [list(env.trajectory)]
    done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(int(a))
        frames.append(list(env.trajectory))
        done = term or trunc
    result = "SUCCESS" if info["is_success"] else ("COLLISION" if info["collision"] else "TIMEOUT")

    fig, ax = plt.subplots(figsize=(5, 5))
    w, h = lay["w"], lay["h"]
    ax.add_patch(Rectangle((-w / 2, -h / 2), w, h, fill=False, lw=2))
    for bx, by, s, _ in lay["boxes"]:
        ax.add_patch(Rectangle((bx - s / 2, by - s / 2), s, s, color="0.5"))
    gx, gy = lay["goal_world"]
    ax.add_patch(Circle((gx, gy), env.p["task"]["goal_radius_m"], color="tab:red", alpha=0.3))
    lim = max(w, h) / 2 + 0.2
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(f"{title}  -> {result}")
    line, = ax.plot([], [], color="tab:blue", lw=1.5)
    dot = Circle((0, 0), env.p["robot"]["radius_m"], color="tab:blue")
    ax.add_patch(dot)

    def update(i):
        xs = [p[0] for p in frames[i]]
        ys = [p[1] for p in frames[i]]
        line.set_data(xs, ys)
        dot.center = (xs[-1], ys[-1])
        return line, dot

    anim = animation.FuncAnimation(fig, update, frames=len(frames), interval=1000 / env.hz / 2)
    anim.save(path, writer=animation.PillowWriter(fps=int(env.hz * 2)))
    plt.close(fig)
    return result


def evaluate(run_dir, backend, episodes, world_path=None, model_loader=None):
    with open(os.path.join(run_dir, "team_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    load = model_loader or (lambda path: PPO.load(path, device="cpu"))
    model = load(os.path.join(run_dir, "final.zip"))

    # 環境は1つだけ作り、条件を切り替えて使う（Gazeboを何度も起動しないため）
    env = make_env(backend, cfg, seed=10000, unseen=False, world_path=world_path)
    team_dr = env.dr

    # 成長動画（3本とも同じ部屋・同じスタートとゴール）
    gifs = {}
    for name, label in (("snap_early", "1_early"), ("snap_mid", "2_mid"), ("final", "3_final")):
        mp = os.path.join(run_dir, name + ".zip")
        if os.path.exists(mp):
            gifs[label] = record_gif(load(mp), env, 777, os.path.join(run_dir, f"growth_{label}.gif"), label)

    # ① 学習と同じ種類の部屋（チームの学習条件のまま）
    train_res = run_episodes(model, env, episodes, seed0=10000)
    # ② 学習で一度も使っていない種類の部屋（現実に近い乱れあり）
    env.unseen, env.dr = True, True
    unseen_res = run_episodes(model, env, episodes, seed0=20000)
    env.unseen, env.dr = False, team_dr
    if hasattr(env, "close"):
        env.close()

    plot_curve(run_dir)
    summary = {
        "team_id": cfg.get("team_id"),
        "domain_randomization": cfg.get("domain_randomization"),
        "curriculum": cfg.get("curriculum"),
        "reward": cfg.get("reward"),
        "success_rate_training_rooms": train_res["success_rate"],
        "success_rate_unseen_rooms": unseen_res["success_rate"],
        "training_rooms_detail": train_res,
        "unseen_rooms_detail": unseen_res,
        "growth_videos": gifs,
    }
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="train.py の --out で指定したフォルダ")
    ap.add_argument("--backend", choices=["kinematic", "gz"], default="kinematic")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--world", default=os.path.join(HERE, "world.sdf"))
    a = ap.parse_args()
    evaluate(a.run, a.backend, a.episodes, a.world)


if __name__ == "__main__":
    main()
