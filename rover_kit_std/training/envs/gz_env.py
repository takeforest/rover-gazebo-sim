"""
Gazebo（Harmonic）版の環境。DOK上の本番学習で使います。

しくみ：
  1. 環境ごとに Gazebo を画面なしで1つ起動する（GZ_PARTITION で互いに干渉しないよう分離）
  2. Gazebo は一時停止状態のまま、「行動を送る → 1判断分だけ時間を進める → LiDARを読む」を1ステップとする
     → 実時間より速く学習でき、1ステップの長さを実機のLiDARの周期にきっちり合わせられる
  3. リセット時は、ワールドを読み込み直さず、ロボット・壁・箱の位置だけを動かす（速い）

通信には ROS2 を使わず、Gazebo の通信ライブラリ（gz-transport）を Python から直接使います。
学習に ROS2 は不要で、Dockerイメージを小さく保てます。
観測の作り方は rl_common.core を使うので、実機（ROS2経由）と同じになります。

【追加】環境変数（rlenv.sh などで設定。なければ既定値）
  ROVER_GZ_LOG_DIR   Gazebo のログの保存先（既定 /tmp/rover_gz_logs）。環境ごとに <区画名>.log
  ROVER_GZ_VERBOSE   Gazebo のログの詳しさ 0〜4（既定 1）
  GZ_RENDER          描画の方法。cpu（既定）＝ Mesa のソフトウェア描画だけを使う ／ gpu ＝ NVIDIA などの GPU ドライバも使う

【追加】描画を既定で CPU（Mesa llvmpipe）に固定する理由
  高火力DOK（H100）では、NVIDIA の EGL ドライバが選ばれると Gazebo が起動直後に
  セグメンテーション違反（終了コード -11）で落ちた（2026年12月の実行で確認）。
  この学習は物理計算と LiDAR 1本ぶんの描画だけなので、GPU が無くても速度はほぼ変わらない。
"""
import atexit
import glob
import math
import os
import signal
import subprocess
import threading
import time

from envs.base_env import BOX_SIZES, RoverGoalEnv

WORLD_NAME = "arena"
PARK_X = 80.0  # 使わない箱を置いておく場所
# サービス要求のタイムアウト（ミリ秒）。正常時の返答は数ミリ秒。
# 高頻度のトピック（位置50Hz）を受信中だと、返答がタイムアウトまで届かないことがある
# （処理自体は実行される）。2000msだと1回ごとに2秒止まるので短くする（実測：100msで約24step/s、500msで約12step/s）。【検証で変更】
SRV_TIMEOUT_MS = 100
LOG_DIR = os.environ.get("ROVER_GZ_LOG_DIR", "/tmp/rover_gz_logs")  # 【追加】
GZ_VERBOSE = os.environ.get("ROVER_GZ_VERBOSE", "1")                 # 【追加】
LOG_TAIL_LINES = 40  # 起動に失敗したとき、エラーに含める Gazebo のログの行数


def render_env(base=None):
    """Gazebo に渡す描画まわりの環境変数を作る（GZ_RENDER=cpu なら Mesa だけを使わせる）。"""
    env = dict(os.environ if base is None else base)
    if env.get("GZ_RENDER", "cpu").lower() == "gpu":
        return env
    # EGL のベンダーを Mesa だけに絞る（NVIDIA の 10_nvidia.json などを読ませない）
    mesa = sorted(glob.glob(os.path.join(os.environ.get("CONDA_PREFIX", "/opt/conda/envs/gz"),
                                         "share", "glvnd", "egl_vendor.d", "*mesa*.json"))
                  + glob.glob("/usr/share/glvnd/egl_vendor.d/*mesa*.json"))
    if mesa:
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = mesa[0]
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    env["GALLIUM_DRIVER"] = "llvmpipe"
    return env


def render_summary():
    """描画の設定を1行で返す（ジョブの最初に表示して、原因を追いやすくする）。"""
    env = render_env()
    vendors = []
    for d in (os.path.join(os.environ.get("CONDA_PREFIX", "/opt/conda/envs/gz"), "share", "glvnd", "egl_vendor.d"),
              "/usr/share/glvnd/egl_vendor.d"):
        vendors += [os.path.basename(f) for f in sorted(glob.glob(os.path.join(d, "*.json")))]
    gpu = "あり" if glob.glob("/dev/nvidia[0-9]*") else "なし"
    return (f"GZ_RENDER={os.environ.get('GZ_RENDER', 'cpu')} ／ NVIDIA GPU {gpu} ／ "
            f"見つかった EGL ベンダー {vendors or 'なし'} ／ 使う EGL ベンダー "
            f"{os.path.basename(env.get('__EGL_VENDOR_LIBRARY_FILENAMES', '')) or '自動で選ぶ'}")


def _log_tail(path, n=LOG_TAIL_LINES):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()[-n:]
        return "".join(lines).rstrip() or "（ログは空でした）"
    except OSError as e:
        return f"（ログを読めませんでした：{e}）"


def _yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class GzRoverEnv(RoverGoalEnv):

    def __init__(self, team_config, world_path, rank=0, **kw):
        # Gazebo の通信区画を環境ごとに分ける（Node を作る前に設定する必要がある）
        self.partition = f"rover_{os.getpid()}_{rank}"
        os.environ["GZ_PARTITION"] = self.partition
        self.proc = None
        self._log = None
        super().__init__(team_config, **kw)

        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.laserscan_pb2 import LaserScan
        from gz.msgs10.pose_pb2 import Pose
        from gz.msgs10.twist_pb2 import Twist
        from gz.msgs10.world_control_pb2 import WorldControl
        from gz.transport13 import Node
        self._T = {"Boolean": Boolean, "Pose": Pose, "Twist": Twist, "WorldControl": WorldControl}

        env = render_env()
        env["GZ_PARTITION"] = self.partition
        # 【変更】ログを捨てずにファイルへ残す（起動失敗の原因を調べられるようにする）
        os.makedirs(LOG_DIR, exist_ok=True)
        self.log_path = os.path.join(LOG_DIR, f"{self.partition}.log")
        self._log = open(self.log_path, "w")
        # 【変更】Gazebo を自分のプロセスグループで起動し、終了時に子プロセス（gz-sim-server）までまとめて止める
        self.proc = subprocess.Popen(
            ["gz", "sim", "-s", "--headless-rendering", "-v", GZ_VERBOSE, world_path],
            env=env, stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)
        atexit.register(self.close)  # 【追加】学習が途中で止まっても Gazebo を残さない

        self.node = Node()
        self.lock = threading.Lock()
        self.scan = None
        self.scan_time = -1.0
        self.pose = None
        self.cmd_pub = self.node.advertise("/cmd_vel", Twist)
        self.node.subscribe(LaserScan, "/scan", self._on_scan)
        self.node.subscribe(Pose, "/model/rover/pose", self._on_pose)

        self.step_size = 0.004
        self.k_steps = max(1, int(round(self.dt / self.step_size)))
        self._wait_ready()

    # ---------- 受信 ----------
    def _on_scan(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        with self.lock:
            self.scan = (list(msg.ranges), msg.angle_min, msg.angle_step)
            self.scan_time = t

    def _on_pose(self, msg):
        if msg.name and msg.name != "rover":
            return
        with self.lock:
            self.pose = (msg.position.x, msg.position.y, _yaw_from_quat(msg.orientation))

    # ---------- Gazebo の操作 ----------
    def _world_step(self, n):
        req = self._T["WorldControl"]()
        req.pause = True
        req.multi_step = int(n)
        ok, _ = self.node.request(f"/world/{WORLD_NAME}/control", req,
                                  self._T["WorldControl"], self._T["Boolean"], SRV_TIMEOUT_MS)
        return ok

    def _set_pose(self, name, x, y, z, yaw=0.0):
        req = self._T["Pose"]()
        req.name = name
        req.position.x, req.position.y, req.position.z = x, y, z
        req.orientation.w = math.cos(yaw / 2)
        req.orientation.z = math.sin(yaw / 2)
        # 【変更】返答が来なかったときは1回だけ送り直す（同じ位置を送るだけなので、二重に実行されても害はない）
        for _ in range(2):
            ok, _ = self.node.request(f"/world/{WORLD_NAME}/set_pose", req,
                                      self._T["Pose"], self._T["Boolean"], SRV_TIMEOUT_MS)
            if ok:
                return True
        return False

    def _publish_cmd(self, v, w):
        msg = self._T["Twist"]()
        msg.linear.x = v
        msg.angular.z = w
        self.cmd_pub.publish(msg)

    def _advance_and_wait(self, n_steps, timeout=10.0):
        """n_steps だけ時間を進め、その後の新しいLiDARデータが届くまで待つ。"""
        with self.lock:
            t0 = self.scan_time
        # LiDARの周期（1/7秒=0.142857s）は物理ステップ0.004sで割り切れないため、
        # スキャンの間隔は 0.140s と 0.144s を交互にとる。0.99倍だと 0.140s のときに
        # 永久に条件を満たさず10秒タイムアウトしていた。半分以上進んだスキャンなら新しいとみなす。【検証で変更】
        target = t0 + n_steps * self.step_size * 0.5
        self._world_step(n_steps)
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                if self.scan_time >= target and self.pose is not None:
                    return True
            time.sleep(0.0005)
        return False

    def _wait_ready(self, timeout=180.0):
        """Gazebo が起動し、LiDAR と位置が届き始めるまで待つ。
        【検証で変更】60秒 → 180秒。高負荷時（並列で一斉に起動したとき、ディスク書き込みが重いとき）に
        60秒では起動が間に合わず RuntimeError になったことがあるため。"""
        end = time.time() + timeout
        while time.time() < end:
            if self.proc.poll() is not None:  # 【追加】Gazebo が落ちたら180秒待たずに知らせる
                self._log.flush()
                # DOK ではタスクが終わるとコンテナ内のログファイルは消えるので、末尾をエラーに含めて表示する
                raise RuntimeError(f"Gazebo が起動直後に終了しました（終了コード {self.proc.returncode}）。"
                                   f"ログ: {self.log_path}\n----- Gazebo のログ（末尾 {LOG_TAIL_LINES} 行）-----\n"
                                   f"{_log_tail(self.log_path)}\n----- ここまで -----")
            self._world_step(self.k_steps)  # 起動前は失敗するが、そのまま繰り返す
            time.sleep(0.5)
            with self.lock:
                if self.scan is not None and self.pose is not None:
                    return
        self._log.flush()
        raise RuntimeError("Gazebo が起動しないか、LiDAR/位置が届きません（段階3-2を確認）。"
                           f"ログ: {self.log_path}\n----- Gazebo のログ（末尾 {LOG_TAIL_LINES} 行）-----\n"
                           f"{_log_tail(self.log_path)}\n----- ここまで -----")

    # ---------- base_env から呼ばれる部分 ----------
    def _sim_reset(self, layout):
        self._publish_cmd(0.0, 0.0)
        self._advance_and_wait(self.k_steps)
        w, h = layout["w"], layout["h"]
        hz = 0.15  # 壁と箱の中心の高さ（高さ0.30mの半分）
        self._set_pose("wall_s", 0.0, -h / 2 - 0.01, hz)
        self._set_pose("wall_n", 0.0, h / 2 + 0.01, hz)
        self._set_pose("wall_w", -w / 2 - 0.01, 0.0, hz)
        self._set_pose("wall_e", w / 2 + 0.01, 0.0, hz)
        used = {b[3]: b for b in layout["boxes"]}
        for i in range(len(BOX_SIZES)):
            if i in used:
                bx, by, _, _ = used[i]
                self._set_pose(f"box_{i}", bx, by, hz)
            else:
                self._set_pose(f"box_{i}", PARK_X + 2 * i, PARK_X, hz)
        sx, sy, syaw = layout["start"]
        self._set_pose("rover", sx, sy, 0.0, syaw)
        if os.environ.get("ROVER_SHOW_GOAL"):
            self._show_goal_marker(*layout["goal_world"])
        # 落ち着くまで少し進め、新しいLiDARデータを受け取る
        self._advance_and_wait(self.k_steps * 2)

    def _show_goal_marker(self, gx, gy):
        """【観察用・検証で追加】GUI にゴールの目印（赤い円）を表示する。環境変数 ROVER_SHOW_GOAL=1 のときだけ動く。
        GUI の目印（/marker）はセンサーの描画（/sensors/marker）と別系統なので、LiDAR には映らない。"""
        from gz.msgs10.empty_pb2 import Empty
        from gz.msgs10.marker_pb2 import Marker
        m = Marker()
        m.ns, m.id = "goal", 1
        m.action = Marker.ADD_MODIFY
        m.type = Marker.CYLINDER
        m.pose.position.x, m.pose.position.y, m.pose.position.z = gx, gy, 0.003
        m.scale.x = m.scale.y = 2 * float(self.p["task"]["goal_radius_m"])
        m.scale.z = 0.004
        for c in (m.material.ambient, m.material.diffuse):
            c.r, c.g, c.b, c.a = 1.0, 0.2, 0.2, 0.8
        self.node.request("/marker", m, Marker, Empty, SRV_TIMEOUT_MS)

    def _sim_apply(self, v, w, dt):
        self._publish_cmd(v, w)
        if not self._advance_and_wait(self.k_steps):
            # まれに取りこぼすので1回だけやり直す
            self._advance_and_wait(self.k_steps)

    def _sim_scan(self):
        with self.lock:
            ranges, a_min, a_inc = self.scan
        # Gazebo は範囲外を inf で返すので、実機と同じく 0 に置き換える
        ranges = [0.0 if (r != r or r == float("inf")) else r for r in ranges]
        return ranges, a_min, a_inc

    def _sim_pose(self):
        with self.lock:
            return self.pose

    def close(self):
        """【変更】Gazebo をプロセスグループごと止める（何度呼ばれても大丈夫）。"""
        proc, self.proc = self.proc, None
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if self._log is not None:
            self._log.close()
            self._log = None
