"""
Nav2 にゴールを送る共通処理（go_to_place.py と llm_navigator.py で使う）。

注意：BasicNavigator の waitUntilNav2Active() は、内部で初期位置を (0,0) に
上書きしてしまうことがあるため使いません。RVizの「2D Pose Estimate」で
合わせた位置をそのまま使います。
"""
import math
import time

from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult


def make_navigator():
    return BasicNavigator(node_name="course_navigator")


def go_to(nav, name, place, timeout_sec=120.0):
    """場所1つへ移動。成功なら True。"""
    goal = PoseStamped()
    goal.header.frame_id = "map"
    goal.header.stamp = nav.get_clock().now().to_msg()
    goal.pose.position.x = float(place["x"])
    goal.pose.position.y = float(place["y"])
    yaw = float(place.get("yaw", 0.0))
    goal.pose.orientation.z = math.sin(yaw / 2)
    goal.pose.orientation.w = math.cos(yaw / 2)
    print(f"→ 「{name}」(x={goal.pose.position.x:.2f}, y={goal.pose.position.y:.2f}) へ出発します")
    if not nav.goToPose(goal):
        print("  NG: Nav2 がゴールを受け付けませんでした（自律走行は起動していますか？）")
        return False
    t0 = time.time()
    last = 0.0
    while not nav.isTaskComplete():
        fb = nav.getFeedback()
        if fb and time.time() - last > 2.0:
            last = time.time()
            print(f"  走行中… 残り約 {fb.distance_remaining:.2f} m")
        if time.time() - t0 > timeout_sec:
            nav.cancelTask()
            print("  時間切れのため止めました")
            return False
    result = nav.getResult()
    if result == TaskResult.SUCCEEDED:
        print(f"  到着しました：{name}")
        return True
    print(f"  到着できませんでした（結果: {result}）")
    return False
