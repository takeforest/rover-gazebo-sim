"""
学習済みAIを評価し、チームに返す結果を作ります。

  python3 evaluate.py --run outputs/test --backend kinematic --episodes 50

作るもの（--run のフォルダに追加）:
  summary.json         2種類の成功率など
  learning_curve.png   学習曲線
  growth_1_early.gif   学習初期のAIの走り
  growth_2_mid.gif     学習中盤のAIの走り
  growth_3_final.gif   完成したAIの走り（3本とも同じ部屋・同じスタートとゴール）
  sim_final.gif        完成したAIが4種類の部屋を走る動画（2×2画面。ffmpeg があれば sim_final.mp4 も）
                       安全装置・脱出動作が働いたところは、通った跡の色で分かる（sim_video.py）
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
    """1回走らせて、上から見た動画（GIF）にする。path は .gif で終わる名前。"""
    import sim_video
    ep = sim_video.run_episode(model, env, seed)
    label = sim_video.RESULT_TEXT[ep["result"]]
    sim_video.render([ep], [f"{title}  -> {label}"], path[:-4] if path.endswith(".gif") else path)
    return ep["result"]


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

    # 完成したAIが4種類の部屋を走る動画（sim_final.gif / .mp4）
    try:
        import sim_video
        video = sim_video.make_final_video(model, env, run_dir)
    except Exception as e:  # 動画が作れなくても評価は続ける
        print(f"[評価] 動画を作れませんでした：{e}", flush=True)
        video = {"error": str(e)}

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
        "sim_video": video,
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
