"""
Gazebo で並列に学習している様子を、1本の動画に録画するツール。

  ・train.py（Gazebo・N並列）を実際に動かす
  ・各 Gazebo（環境ごとに別の通信区画 GZ_PARTITION）に GUI をつなぐ。
    GUI は環境ごとに専用の仮想ディスプレイ（Xvfb）に1つずつ表示する
  ・ffmpeg で全ディスプレイを同時に取り込み、タイル状に合成して1本の動画にする。
    学習ログ（ステップ数・成功率・カリキュラム段階）を上部に重ねて表示する

  使い方（リポジトリ直下で。画面は不要。Xvfb はこのツールが起動する）:
    python tools/record_parallel_training.py --n-envs 4 --total-steps 30000 --out parallel_training.mp4

  必要なもの: Xvfb、ffmpeg（x11grab 対応のシステム版 /usr/bin/ffmpeg）、日本語フォント
    sudo apt-get install -y xvfb ffmpeg fonts-noto-cjk
  注意: GUI の描画にも CPU を使うため、録画中は学習が遅くなる（GPU がない場合）。

  【検証で判明】1つの仮想ディスプレイに複数の GUI を出して xdotool で並べる方法は、
  ウィンドウマネージャーがないため位置指定が効かず、動かした GUI が黒くなるなど不安定だった。
  そのため「環境ごとに1ディスプレイ」にしている。
"""
import argparse
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "rover_kit_std", "training")
GUI_CONFIG = os.path.join(ROOT, "tools", "gui_topview.config")
FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
]
TITLE_H = 48     # GUI 上部のタイトルバー（「Gazebo Sim」）の高さ。録画では切り取る
STATUS_H = 60    # 動画の上部に入れる状態表示の高さ


def find_partitions():
    """'gz sim -s'（学習用の Gazebo サーバー）を探し、その GZ_PARTITION を {環境番号: 区画名} で返す。"""
    found = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            # gz コマンド（Ruby製）は起動後にコマンドラインを1つの文字列に書き換えるので、文字列全体で探す
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ")
            if b"gz sim -s" not in cmd:
                continue
            env = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
        except OSError:
            continue
        for e in env:
            if e.startswith(b"GZ_PARTITION="):
                part = e.split(b"=", 1)[1].decode()
                m = re.match(r"rover_(\d+)_(\d+)$", part)
                if m:
                    found[int(m.group(2))] = part
    return found


def write_atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(TRAIN, "configs", "standard.json"))
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--total-steps", type=int, default=30000)
    ap.add_argument("--out", default="parallel_training.mp4")
    ap.add_argument("--run-dir", default=os.path.join(TRAIN, "outputs", "parallel_rec"))
    ap.add_argument("--tile", default="960x510", help="1環境あたりの画面の大きさ")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--speedup", type=float, default=1.0,
                    help="出来上がりの動画を何倍速にするか（例 4 = 4倍速の早送り）")
    ap.add_argument("--display-base", type=int, default=101, help="仮想ディスプレイ番号の開始値")
    a = ap.parse_args()
    tw, th = (int(v) for v in a.tile.split("x"))

    font = next((f for f in FONT_CANDIDATES if os.path.exists(f)), None)
    work = tempfile.mkdtemp(prefix="rec_")
    status = os.path.join(work, "status.txt")
    write_atomic(status, "学習を準備中…")
    procs = []

    # 1) 学習を開始（ゴールの目印を GUI に出すよう ROVER_SHOW_GOAL=1）
    env = dict(os.environ, ROVER_SHOW_GOAL="1", PYTHONUNBUFFERED="1")
    train = subprocess.Popen(
        [sys.executable, "train.py", "--config", a.config, "--backend", "gz",
         "--total-steps", str(a.total_steps), "--n-envs", str(a.n_envs), "--out", a.run_dir],
        cwd=TRAIN, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()

    def read_log():
        for line in train.stdout:
            sys.stdout.write(line)
            m = re.search(r"\[学習\]\s+(\d+) ステップ\s+成功率\s+([\d.]+)%.*段階 (\d)", line)
            if m:
                lv = int(m.group(3))
                write_atomic(status, f"学習ステップ {int(m.group(1)):,} / {a.total_steps:,}    "
                                     f"成功率（直近100回）{float(m.group(2)):.1f}%    "
                                     f"カリキュラム段階 {lv}（障害物 {[0, 2, 4, 6][lv]}個）")
            elif "カリキュラム" in line:
                write_atomic(status, line.strip().replace("[カリキュラム] ", "★ "))
            elif "完了" in line:
                write_atomic(status, "学習完了")
    threading.Thread(target=read_log, daemon=True).start()

    try:
        # 2) 各 Gazebo の通信区画を見つける
        parts = {}
        while len(parts) < a.n_envs and time.time() - t0 < 180:
            parts = find_partitions()
            time.sleep(1)
        print(f"[録画] 見つかった環境: {dict(sorted(parts.items()))}", flush=True)
        ranks = sorted(parts)

        # 3) 環境ごとに仮想ディスプレイを作り、GUI を全画面で表示する
        base_cfg = open(GUI_CONFIG, encoding="utf-8").read()
        displays = []
        for i, rank in enumerate(ranks):
            disp = f":{a.display_base + i}"
            procs.append(subprocess.Popen(["Xvfb", disp, "-screen", "0", f"{tw}x{th + TITLE_H}x24"],
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            displays.append(disp)
        time.sleep(2)
        for i, rank in enumerate(ranks):
            cfg = (base_cfg.replace("<width>960</width>", f"<width>{tw}</width>")
                           .replace("<height>540</height>", f"<height>{th + TITLE_H}</height>"))
            path = os.path.join(work, f"gui_{rank}.config")
            open(path, "w", encoding="utf-8").write(cfg)
            procs.append(subprocess.Popen(
                ["gz", "sim", "-g", "--gui-config", path, "-v", "1"],
                env=dict(os.environ, GZ_PARTITION=parts[rank], DISPLAY=displays[i]),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            time.sleep(2)
        time.sleep(8)

        # 4) 全ディスプレイを同時に取り込み、タイル状に合成して録画する
        n = len(displays)
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
        cmd = ["/usr/bin/ffmpeg" if os.path.exists("/usr/bin/ffmpeg") else "ffmpeg",
               "-y", "-loglevel", "error"]
        for d in displays:
            cmd += ["-f", "x11grab", "-framerate", str(a.fps), "-video_size", f"{tw}x{th + TITLE_H}",
                    "-draw_mouse", "0", "-i", d]
        fl = []
        for i in range(n):
            label = ""
            if font:
                label = (f",drawtext=fontfile={font}:text='環境 {ranks[i] + 1}':x=12:y=10:fontsize=26:"
                         f"fontcolor=white:box=1:boxcolor=0x000000@0.6:boxborderw=6")
            fl.append(f"[{i}:v]crop={tw}:{th}:0:{TITLE_H}{label}[t{i}]")
        for i in range(n, cols * rows):  # 空きマス
            fl.append(f"color=c=black:s={tw}x{th}:r={a.fps}[t{i}]")
        layout = "|".join(f"{(i % cols) * tw}_{(i // cols) * th}" for i in range(cols * rows))
        grid = "".join(f"[t{i}]" for i in range(cols * rows))
        top = (f"{grid}xstack=inputs={cols * rows}:layout={layout},"
               f"pad=iw:ih+{STATUS_H}:0:{STATUS_H}:color=0x202020")
        if font:
            top += (f",drawtext=fontfile={font}:textfile={status}:reload=1:expansion=none:"
                    f"x=20:y=14:fontsize=30:fontcolor=white")
        if a.speedup != 1.0:
            top += f",setpts=PTS/{a.speedup}"
        fl.append(top + "[out]")
        cmd += ["-filter_complex", ";".join(fl), "-map", "[out]",
                "-r", "30" if a.speedup != 1.0 else str(a.fps),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30", "-preset", "veryfast", a.out]
        rec = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        print(f"[録画] 開始: {a.out}（{n}画面、{cols}×{rows}）", flush=True)

        train.wait()
        time.sleep(2)
        if rec.poll() is None:
            rec.communicate(b"q", timeout=60)
    finally:
        for p in procs:
            p.terminate()
        if train.poll() is None:
            train.terminate()
    ok = os.path.exists(a.out) and os.path.getsize(a.out) > 0
    print(f"[録画] {'保存しました' if ok else '失敗しました'}: {a.out}（全体 {time.time() - t0:.0f} 秒）", flush=True)


if __name__ == "__main__":
    main()
