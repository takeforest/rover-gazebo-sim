"""
robot_params.yaml の値から、Gazebo（Harmonic）用のワールドファイルを作ります。

  python3 make_world.py              → world.sdf を作る

ワールドの中身：
  ・ライトローバーE32を模したロボット（寸法・LiDARの仕様は robot_params.yaml の値）
  ・位置を自由に動かせる壁4枚（部屋の大きさを毎回変えるため）
  ・位置を自由に動かせる障害物の箱8個（使わない箱は遠くに置いておく）
寸法を実測して robot_params.yaml を書き換えたら、このスクリプトを実行し直します。
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "course"))
sys.path.insert(0, "/app")
from rl_common import core  # noqa: E402
from envs.base_env import BOX_SIZES  # noqa: E402

WORLD_NAME = "arena"
WALL_LEN, WALL_T, WALL_H = 3.2, 0.02, 0.30
BOX_H = 0.30


def inertia_box(m, x, y, z):
    return (m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12)


def heavy_box_model(name, sx, sy, sz, px, py, bitmask=0xFFFF):
    """重い箱（壁・障害物）。bitmask は衝突の組み合わせ（ビットが1つでも重なる相手とだけ衝突する）。"""
    ixx, iyy, izz = inertia_box(100.0, sx, sy, sz)
    return f"""
    <model name="{name}">
      <pose>{px} {py} {sz / 2} 0 0 0</pose>
      <link name="link">
        <inertial><mass>100.0</mass>
          <inertia><ixx>{ixx}</ixx><iyy>{iyy}</iyy><izz>{izz}</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
        </inertial>
        <collision name="c"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry>
          <surface><contact><collide_bitmask>{bitmask:#06x}</collide_bitmask></contact></surface></collision>
        <visual name="v"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry>
          <material><ambient>0.7 0.7 0.7 1</ambient><diffuse>0.7 0.7 0.7 1</diffuse></material></visual>
      </link>
    </model>"""


def rover_model(p):
    r = p["robot"]
    lp = p["lidar"]
    cx, cy, cz = r["chassis_size_m"]
    wr = r["wheel_radius_m"]
    sep = r["wheel_separation_m"]
    lh = r["lidar_height_m"]
    n = int(lp["num_beams"])
    hz = float(lp["control_hz"])
    step = 2 * math.pi / n
    caster_r = float(r.get("caster_radius_m", wr / 2))
    caster_pos = r.get("caster", "front_rear")  # rear（通常版）/ front_rear（E32版）
    body_z = cz / 2 - wr + 0.01          # 本体の底が床から1cm浮く位置（base_link は車輪中心の高さ）
    caster_x = cx / 2 - caster_r - 0.005  # 前後のキャスター（摩擦ゼロの球）
    caster_z = -wr + caster_r             # キャスターの底が床に接する位置
    ib = inertia_box(0.5, cx, cy, cz)
    # 重心の前後位置。0（車軸の真上）だと後部キャスター1個の通常版は前に倒れ込み、
    # LiDARが床を障害物として拾ってしまうため、実機と同じく車軸より後ろ（キャスター側）に置く。
    com_x = float(r.get("com_offset_x_m", 0.0))
    return f"""
    <model name="rover">
      <pose>0 0 0 0 0 0</pose>
      <link name="base_link">
        <pose>0 0 {wr} 0 0 0</pose>
        <inertial><pose>{com_x} 0 0 0 0 0</pose><mass>0.5</mass>
          <inertia><ixx>{ib[0]}</ixx><iyy>{ib[1]}</iyy><izz>{ib[2]}</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
        </inertial>
        <collision name="body"><pose>0 0 {body_z} 0 0 0</pose><geometry><box><size>{cx} {cy} {cz}</size></box></geometry></collision>
        <visual name="body_visual"><pose>0 0 {body_z} 0 0 0</pose><geometry><box><size>{cx} {cy} {cz}</size></box></geometry>
          <material><diffuse>0.2 0.5 0.9 1</diffuse></material></visual>
        {"" if caster_pos == "rear" else f'''<collision name="caster_front">
          <pose>{caster_x} 0 {caster_z} 0 0 0</pose>
          <geometry><sphere><radius>{caster_r}</radius></sphere></geometry>
          <surface><friction><ode><mu>0.0</mu><mu2>0.0</mu2></ode></friction></surface>
        </collision>'''}
        <collision name="caster_back">
          <pose>{-caster_x} 0 {caster_z} 0 0 0</pose>
          <geometry><sphere><radius>{caster_r}</radius></sphere></geometry>
          <surface><friction><ode><mu>0.0</mu><mu2>0.0</mu2></ode></friction></surface>
        </collision>
      </link>
      <link name="left_wheel">
        <pose>0 {sep / 2} {wr} -1.5708 0 0</pose>
        <inertial><mass>0.05</mass>
          <inertia><ixx>1e-5</ixx><iyy>1e-5</iyy><izz>1e-5</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <collision name="c"><geometry><cylinder><radius>{wr}</radius><length>0.01</length></cylinder></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>
        <visual name="v"><geometry><cylinder><radius>{wr}</radius><length>0.01</length></cylinder></geometry></visual>
      </link>
      <link name="right_wheel">
        <pose>0 {-sep / 2} {wr} -1.5708 0 0</pose>
        <inertial><mass>0.05</mass>
          <inertia><ixx>1e-5</ixx><iyy>1e-5</iyy><izz>1e-5</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <collision name="c"><geometry><cylinder><radius>{wr}</radius><length>0.01</length></cylinder></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>
        <visual name="v"><geometry><cylinder><radius>{wr}</radius><length>0.01</length></cylinder></geometry></visual>
      </link>
      <joint name="left_wheel_joint" type="revolute">
        <parent>base_link</parent><child>left_wheel</child>
        <axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis>
      </joint>
      <joint name="right_wheel_joint" type="revolute">
        <parent>base_link</parent><child>right_wheel</child>
        <axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis>
      </joint>
      <link name="lidar_link">
        <pose>0 0 {lh} 0 0 0</pose>
        <inertial><mass>0.05</mass>
          <inertia><ixx>1e-5</ixx><iyy>1e-5</iyy><izz>1e-5</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <sensor name="lidar" type="gpu_lidar">
          <topic>/scan</topic>
          <update_rate>{hz}</update_rate>
          <always_on>true</always_on>
          <lidar>
            <scan><horizontal>
              <samples>{n}</samples><resolution>1</resolution>
              <min_angle>{-math.pi}</min_angle><max_angle>{math.pi - step}</max_angle>
            </horizontal></scan>
            <range><min>{lp["range_min_m"]}</min><max>{lp["range_max_m"]}</max><resolution>0.01</resolution></range>
            <noise><type>gaussian</type><mean>0.0</mean><stddev>0.005</stddev></noise>
          </lidar>
        </sensor>
      </link>
      <joint name="lidar_joint" type="fixed"><parent>base_link</parent><child>lidar_link</child></joint>
      <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
        <left_joint>left_wheel_joint</left_joint>
        <right_joint>right_wheel_joint</right_joint>
        <wheel_separation>{sep}</wheel_separation>
        <wheel_radius>{wr}</wheel_radius>
        <topic>/cmd_vel</topic>
        <odom_topic>/odom</odom_topic>
      </plugin>
      <plugin filename="gz-sim-pose-publisher-system" name="gz::sim::systems::PosePublisher">
        <publish_link_pose>false</publish_link_pose>
        <publish_model_pose>true</publish_model_pose>
        <use_pose_vector_msg>false</use_pose_vector_msg>
        <update_frequency>50</update_frequency>
      </plugin>
    </model>"""


def build_world(p):
    parts = []
    # 壁は長さ3.2m固定なので、部屋の角で十字に重なる。重なった物体どうしは物理演算で押しのけ合い、
    # 走行中に壁が数cm動いてしまう（検証で 20秒に約3cm）。そこで壁4枚に別々のビットを割り当て、
    # 壁どうしは衝突しないようにする。ロボットと床は 0xFFFF（全ビット）なので、壁・箱とは衝突する。【検証で変更】
    for i, name in enumerate(["wall_s", "wall_n", "wall_w", "wall_e"]):
        bit = 0x02 << i
        if name in ("wall_s", "wall_n"):
            parts.append(heavy_box_model(name, WALL_LEN, WALL_T, WALL_H, 60 + i * 5, 60, bit))
        else:
            parts.append(heavy_box_model(name, WALL_T, WALL_LEN, WALL_H, 60 + i * 5, 60, bit))
    for i, s in enumerate(BOX_SIZES):
        parts.append(heavy_box_model(f"box_{i}", s, s, BOX_H, 80 + i * 2, 80, 0x20))
    return f"""<?xml version="1.0"?>
<!-- make_world.py が自動生成したファイルです。手で編集しないでください。 -->
<sdf version="1.9">
  <world name="{WORLD_NAME}">
    <physics name="default" type="ode">
      <max_step_size>0.004</max_step_size>
      <!-- 0 = できるだけ速く進める。1.0 だと multi_step も実時間に合わせて待つため学習が実時間と同じ速さになる【検証で変更】 -->
      <real_time_factor>0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <light type="directional" name="sun"><pose>0 0 10 0 0 0</pose><direction>-0.5 0.1 -0.9</direction></light>
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry></visual>
      </link>
    </model>
    {rover_model(p)}
    {''.join(parts)}
  </world>
</sdf>
"""


if __name__ == "__main__":
    params = core.load_params()
    out = os.path.join(HERE, "world.sdf")
    with open(out, "w", encoding="utf-8") as f:
        f.write(build_world(params))
    print(f"作成しました: {out}")
