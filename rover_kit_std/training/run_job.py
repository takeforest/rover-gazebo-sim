"""
DOK のタスクとして実行される入口です。Docker イメージの起動時に自動で動きます。

環境変数で動作を指定します（DOK のタスク作成画面で入力）:
  CONFIG_JSON    チームの設定（JSON文字列）。未指定なら configs/standard.json
  BACKEND        gz（Gazebo・本番） または kinematic（簡易・動作確認）。既定 gz
  TOTAL_STEPS    学習ステップ数。既定 300000
  N_ENVS         同時に動かすシミュレーターの数。既定 4（CPUコア数に合わせて調整）
  EVAL_EPISODES  評価の回数。既定 50
  OUTPUT_DIR     結果の保存先。未指定なら SAKURA_ARTIFACT_DIR → /opt/artifact → ./outputs の順
  HF_TOKEN / HF_REPO   指定すると Hugging Face Hub にも結果をアップロードする（任意）
  GZ_RENDER      cpu（既定・ソフトウェア描画）または gpu（GPU ドライバも使う。DOK の H100 では Gazebo が落ちた）

結果は OUTPUT_DIR/<team_id>/ にまとめ、さらに <team_id>_results.zip を作ります。
"""
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "course"))
sys.path.insert(0, "/app")


def output_root():
    for key in ("OUTPUT_DIR", "SAKURA_ARTIFACT_DIR"):
        if os.environ.get(key):
            return os.environ[key]
    if os.path.isdir("/opt/artifact"):
        return "/opt/artifact"
    return os.path.join(HERE, "outputs")


def main():
    t0 = time.time()
    if os.environ.get("CONFIG_JSON"):
        cfg = json.loads(os.environ["CONFIG_JSON"])
    else:
        with open(os.path.join(HERE, "configs", "standard.json"), encoding="utf-8") as f:
            cfg = json.load(f)
    team = cfg.get("team_id", "team")
    backend = os.environ.get("BACKEND", "gz")
    steps = int(os.environ.get("TOTAL_STEPS", "300000"))
    n_envs = int(os.environ.get("N_ENVS", "4"))
    n_eval = int(os.environ.get("EVAL_EPISODES", "50"))
    out = os.path.join(output_root(), team)
    os.makedirs(out, exist_ok=True)
    print(f"[ジョブ] チーム {team} / {backend} / {steps} ステップ / 並列 {n_envs} / 出力 {out}", flush=True)

    world = os.path.join(HERE, "world.sdf")
    if backend == "gz":
        from envs.gz_env import render_summary
        print(f"[ジョブ] 描画：{render_summary()}", flush=True)
        import make_world
        from rl_common import core
        with open(world, "w", encoding="utf-8") as f:
            f.write(make_world.build_world(core.load_params()))

    import train
    import evaluate
    train.train(cfg, backend, steps, n_envs, out, seed=0, world_path=world)
    summary = evaluate.evaluate(out, backend, n_eval, world_path=world)
    summary["elapsed_minutes"] = round((time.time() - t0) / 60, 1)
    summary["total_steps"] = steps
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    zip_path = shutil.make_archive(os.path.join(output_root(), f"{team}_results"), "zip", out)
    print(f"[ジョブ] 完了 {summary['elapsed_minutes']} 分。結果: {zip_path}", flush=True)

    if os.environ.get("HF_TOKEN") and os.environ.get("HF_REPO"):
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(os.environ["HF_REPO"], repo_type="model", private=True, exist_ok=True)
        api.upload_folder(folder_path=out, repo_id=os.environ["HF_REPO"], path_in_repo=team)
        print(f"[ジョブ] Hugging Face Hub にアップロードしました: {os.environ['HF_REPO']}/{team}", flush=True)


if __name__ == "__main__":
    main()
