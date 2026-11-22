"""
ミッション4：場所の名前を指定してロボットを走らせる。

  python3 ~/course/go_to_place.py 会議室A

事前に、自律走行（Nav2）が起動していて、RVizの「2D Pose Estimate」で
ロボットの位置を合わせてあることが必要です。
"""
import os
import sys

import rclpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_io import load_places  # noqa: E402
from nav_helper import go_to, make_navigator  # noqa: E402


def main():
    if len(sys.argv) < 2:
        print("使い方：python3 ~/course/go_to_place.py 場所の名前")
        return
    name = sys.argv[1]
    places = load_places()
    if name not in places:
        print(f"「{name}」は場所辞書にありません。登録されている場所：{'、'.join(places.keys())}")
        return
    rclpy.init()
    nav = make_navigator()
    try:
        go_to(nav, name, places[name])
    except KeyboardInterrupt:
        nav.cancelTask()
        print("中断しました")
    nav.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
