"""
チームの設定ファイルを読み込み、PPO で学習させます。

使い方（例）:
  簡易シミュレーターで動作確認（Gazebo不要・普通のPCで数分）
    python3 train.py --config configs/standard.json --backend kinematic --total-steps 30000 --out outputs/test

  Gazebo で本番学習（DOK上や Docker の中で）
    python3 train.py --config configs/standard.json --backend gz --total-steps 300000 --n-envs 4 --out outputs/standard

出力（--out のフォルダ）:
  final.zip        学習済みAI（実機に載せるもの）
  snap_early.zip   学習初期（全体の10%時点）のAI
  snap_mid.zip     学習中盤（全体の50%時点）のAI
  progress.csv     学習の記録（成功率・平均報酬の推移）
  checkpoint.zip   一定ステップごとの自動保存（停電・強制終了への備え）【追加】
  interrupted.zip  途中で止めたとき（Ctrl+C・kill・ターミナルを閉じた）のAI【追加】

保存の設定と PPO の学習パラメータは configs/train_params.yaml にあります。【変更】
使った値は train_params_used.json として出力フォルダに保存します。
"""
import argparse
import csv
import json
import os
import signal
import sys
import time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "course"))
sys.path.insert(0, "/app")

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv  # noqa: E402

from envs.base_env import FINAL_LEVEL  # noqa: E402

# 【追加】保存設定の読み込み。ファイルがなければ既定値を使う。
TRAIN_PARAMS_PATH = os.path.join(HERE, "configs", "train_params.yaml")
DEFAULT_PPO = {  # これまで train.py に直接書かれていた値
    "n_steps_per_env": None, "rollout_steps_total": 1024, "min_steps_per_env": 64,
    "batch_size": 256, "n_epochs": 10, "learning_rate": 3e-4, "gamma": 0.99,
    "gae_lambda": 0.95, "ent_coef": 0.01, "clip_range": 0.2, "vf_coef": 0.5,
    "max_grad_norm": 0.5, "net_arch": [128, 128], "device": "cpu",
}
DEFAULT_TRAIN_PARAMS = {
    "checkpoint_every_steps": 20000,
    "interrupted_name": "interrupted",
    "also_save_as_final": True,
    "ppo": DEFAULT_PPO,
}


def load_train_params(path=TRAIN_PARAMS_PATH):
    params = dict(DEFAULT_TRAIN_PARAMS)
    if os.path.exists(path):
        import yaml
        with open(path, encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        ppo = dict(DEFAULT_PPO, **(loaded.pop("ppo", None) or {}))
        params.update(loaded)
        params["ppo"] = ppo
    else:
        print(f"[学習] {path} がないため、保存設定は既定値を使います", flush=True)
    return params


def make_env_fn(backend, cfg, rank, seed, world_path=None):
    def _init():
        if backend == "kinematic":
            from envs.kinematic_env import KinematicRoverEnv
            return KinematicRoverEnv(cfg, seed=seed + rank)
        from envs.gz_env import GzRoverEnv
        return GzRoverEnv(cfg, world_path=world_path, rank=rank, seed=seed + rank)
    return _init


def make_vec_env(backend, cfg, n_envs, seed, world_path=None):
    fns = [make_env_fn(backend, cfg, i, seed, world_path) for i in range(n_envs)]
    if backend == "gz":
        return SubprocVecEnv(fns, start_method="spawn")  # Gazebo は環境ごとに別プロセス
    return DummyVecEnv(fns)


class CourseCallback(BaseCallback):
    """成功率の記録、カリキュラムの段階上げ、途中経過のAIの保存を行う。"""

    def __init__(self, out_dir, total_steps, use_curriculum, checkpoint_every=0):
        super().__init__()
        self.out_dir = out_dir
        self.total = total_steps
        self.use_curriculum = use_curriculum
        self.level = 0 if use_curriculum else FINAL_LEVEL
        self.recent = deque(maxlen=100)
        self.rewards = deque(maxlen=100)
        self.ep_reward = None
        self.saved = set()
        self.rows = []
        self.t0 = time.time()
        self.last_log = 0
        self.checkpoint_every = int(checkpoint_every or 0)  # 【追加】
        self.last_checkpoint = 0                             # 【追加】

    def _on_training_start(self):
        import numpy as np
        self.ep_reward = np.zeros(self.training_env.num_envs)

    def _on_step(self):
        infos = self.locals["infos"]
        dones = self.locals["dones"]
        self.ep_reward += self.locals["rewards"]
        for i, d in enumerate(dones):
            if d:
                self.recent.append(1.0 if infos[i].get("is_success") else 0.0)
                self.rewards.append(float(self.ep_reward[i]))
                self.ep_reward[i] = 0.0

        n = self.num_timesteps
        # カリキュラム：直近100回の成功率が70%を超えたら難しくする
        if self.use_curriculum and len(self.recent) >= 100 and self.level < FINAL_LEVEL:
            if sum(self.recent) / len(self.recent) > 0.7:
                self.level += 1
                self.training_env.env_method("set_level", self.level)
                self.recent.clear()
                print(f"[カリキュラム] 段階 {self.level} に上げました（{n} ステップ時点）", flush=True)

        # 途中経過のAIを保存（成長動画用）
        for name, frac in (("snap_early", 0.10), ("snap_mid", 0.50)):
            if name not in self.saved and n >= self.total * frac:
                self.model.save(os.path.join(self.out_dir, name))
                self.saved.add(name)

        # 記録（5,000ステップごと）
        if n - self.last_log >= 5000 and len(self.recent) > 0:
            self.last_log = n
            sr = sum(self.recent) / len(self.recent)
            mr = sum(self.rewards) / max(1, len(self.rewards))
            row = {"timesteps": n, "success_rate": round(sr, 4), "mean_reward": round(mr, 3),
                   "curriculum_level": self.level, "elapsed_sec": int(time.time() - self.t0)}
            self.rows.append(row)
            print(f"[学習] {n:>8} ステップ  成功率 {sr*100:5.1f}%  平均報酬 {mr:8.2f}  "
                  f"段階 {self.level}  件数 {len(self.recent)}  経過 {row['elapsed_sec']} 秒", flush=True)

        # 【追加】自動保存（停電・強制終了への備え）
        if self.checkpoint_every > 0 and n - self.last_checkpoint >= self.checkpoint_every:
            self.last_checkpoint = n
            self.model.save(os.path.join(self.out_dir, "checkpoint"))
            self.write_progress()
            print(f"[保存] checkpoint.zip を更新しました（{n} ステップ時点）", flush=True)
        return True

    def write_progress(self):
        """progress.csv を書き出す。【追加】途中保存でも使えるようメソッドに分けた。"""
        path = os.path.join(self.out_dir, "progress.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["timesteps", "success_rate", "mean_reward",
                                              "curriculum_level", "elapsed_sec"])
            w.writeheader()
            w.writerows(self.rows)

    def _on_training_end(self):
        self.write_progress()


def _stop_by_signal(signum, frame):
    """【追加】kill（SIGTERM）やターミナルを閉じた（SIGHUP）ときも Ctrl+C と同じ扱いにする。"""
    raise KeyboardInterrupt(f"signal {signum}")


def train(cfg, backend, total_steps, n_envs, out_dir, seed=0, world_path=None):
    os.makedirs(out_dir, exist_ok=True)
    params = load_train_params()  # 【追加】
    with open(os.path.join(out_dir, "team_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    env = make_vec_env(backend, cfg, n_envs, seed, world_path)
    # 【変更】学習パラメータは configs/train_params.yaml の ppo から読む
    pp = params["ppo"]
    if pp.get("n_steps_per_env"):
        n_steps = int(pp["n_steps_per_env"])
    else:
        n_steps = max(int(pp["min_steps_per_env"]), int(pp["rollout_steps_total"]) // n_envs)
    used = dict(pp, n_steps=n_steps, n_envs=n_envs, rollout_total=n_steps * n_envs)
    with open(os.path.join(out_dir, "train_params_used.json"), "w", encoding="utf-8") as f:
        json.dump(used, f, ensure_ascii=False, indent=2)
    print(f"[学習] PPO: n_steps {n_steps} x {n_envs}環境 = {n_steps * n_envs}  "
          f"batch {pp['batch_size']}  lr {float(pp['learning_rate'])}  gamma {float(pp['gamma'])}  "
          f"ent {float(pp['ent_coef'])}  net {pp['net_arch']}", flush=True)
    model = PPO(
        "MlpPolicy", env,
        n_steps=n_steps, batch_size=int(pp["batch_size"]), n_epochs=int(pp["n_epochs"]),
        learning_rate=float(pp["learning_rate"]), gamma=float(pp["gamma"]),
        gae_lambda=float(pp["gae_lambda"]), ent_coef=float(pp["ent_coef"]),
        clip_range=float(pp["clip_range"]), vf_coef=float(pp["vf_coef"]),
        max_grad_norm=float(pp["max_grad_norm"]),
        policy_kwargs={"net_arch": list(pp["net_arch"])},
        device=str(pp["device"]), seed=seed, verbose=0,
    )
    cb = CourseCallback(out_dir, total_steps, bool(cfg.get("curriculum", False)),
                        checkpoint_every=params["checkpoint_every_steps"])

    # 【追加】途中で止めたときの保存
    old_handlers = {}
    for sig in (signal.SIGTERM, signal.SIGHUP):
        old_handlers[sig] = signal.signal(sig, _stop_by_signal)
    interrupted = False
    try:
        model.learn(total_timesteps=total_steps, callback=cb)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        for sig, h in old_handlers.items():
            signal.signal(sig, h)

    if interrupted:
        # 保存中にもう一度 Ctrl+C を押されても保存を最後まで終わらせる
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        steps = model.num_timesteps
        name = params["interrupted_name"]
        model.save(os.path.join(out_dir, name))
        saved = [f"{name}.zip"]
        if params["also_save_as_final"]:
            model.save(os.path.join(out_dir, "final"))
            saved.append("final.zip")
        cb.write_progress()
        print(f"\n[学習] 途中で停止しました（{steps} ステップ時点）。"
              f"保存: {', '.join(saved)}, progress.csv（保存先: {out_dir}）", flush=True)
    else:
        model.save(os.path.join(out_dir, "final"))

    try:
        env.close()
    except Exception:  # 途中停止で子プロセスが先に終わっている場合
        pass
    if interrupted:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        print("[学習] 残った Gazebo は  pkill -f \"gz sim\"  で止めてください", flush=True)
        return os.path.join(out_dir, f"{params['interrupted_name']}.zip")
    print(f"[学習] 完了。保存先: {out_dir}", flush=True)
    return os.path.join(out_dir, "final.zip")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="チームの設定ファイル（JSON）")
    ap.add_argument("--backend", choices=["kinematic", "gz"], default="kinematic")
    ap.add_argument("--total-steps", type=int, default=30000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--out", default="outputs/test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--world", default=os.path.join(HERE, "world.sdf"))
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    train(cfg, a.backend, a.total_steps, a.n_envs, a.out, a.seed, a.world)


if __name__ == "__main__":
    main()
