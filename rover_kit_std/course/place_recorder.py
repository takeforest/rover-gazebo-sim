"""
ミッション4：場所辞書を作る。

  python3 ~/course/place_recorder.py

1. 場所の名前を入力して Enter（例：会議室A）
2. RViz 上部の「Publish Point」を押し、地図上のその場所をクリック
3. 記録されたら次の名前へ。終わったら q を入力して Enter
記録は ~/course/places.yaml に保存されます（既にある場所は上書き）。
"""
import os
import sys
import threading

import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_io import places_path, save_places  # noqa: E402

import yaml  # noqa: E402


class Recorder(Node):
    def __init__(self):
        super().__init__("place_recorder")
        self.waiting_name = None
        self.event = threading.Event()
        self.places = {}
        if os.path.exists(places_path()):
            with open(places_path(), encoding="utf-8") as f:
                self.places = (yaml.safe_load(f) or {}).get("places", {}) or {}
        self.create_subscription(PointStamped, "/clicked_point", self.on_click, 10)

    def on_click(self, msg):
        if self.waiting_name is None:
            print("（名前を入力してからクリックしてください）")
            return
        name = self.waiting_name
        old = self.places.get(name, {})
        self.places[name] = {"x": round(msg.point.x, 3), "y": round(msg.point.y, 3),
                             "aliases": old.get("aliases", [])}
        save_places(self.places)
        print(f"  「{name}」を (x={msg.point.x:.2f}, y={msg.point.y:.2f}) で記録しました")
        self.waiting_name = None
        self.event.set()


def main():
    rclpy.init()
    node = Recorder()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    print("場所の記録を始めます。終わるときは q と入力してください。")
    if node.places:
        print("すでに記録されている場所：", "、".join(node.places.keys()))
    try:
        while True:
            name = input("\n場所の名前を入力してください：").strip()
            if name.lower() == "q":
                break
            if not name:
                continue
            node.waiting_name = name
            node.event.clear()
            print("  RVizの「Publish Point」を押して、地図上のその場所をクリックしてください…")
            node.event.wait()
    except (KeyboardInterrupt, EOFError):
        pass
    print(f"\n保存先：{places_path()}")
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
