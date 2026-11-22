"""
ミッション5：言葉でロボットを動かす。

  python3 ~/course/llm_navigator.py            生成AI（Claude）を使う
  python3 ~/course/llm_navigator.py --offline  ネットなし。場所の名前や言い換えが含まれるときだけ動く
  python3 ~/course/llm_navigator.py --no-move  ロボットを動かさず、解釈だけ確認する（練習・検証用）

仕組み：
  あなたの言葉 → 生成AIが「場所辞書の名前」から行き先を選ぶ → 辞書で座標に変換 → Nav2で走る
生成AIには座標を作らせません。辞書にない名前が返ってきたら走りません（安全のため）。
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_io import COURSE_DIR, load_config, load_places  # noqa: E402


# ---------------- 解釈の部分（ROS2なしで動く） ----------------
def build_system_prompt(places):
    with open(os.path.join(COURSE_DIR, "prompt.txt"), encoding="utf-8") as f:
        template = f.read()
    # prompt.txt の中の {places} を、場所の名前の一覧に置き換える
    return template.replace("{places}", "、".join(places.keys()))


def ask_llm(text, places, cfg):
    """中継（Google Apps Script）経由で Claude に問い合わせ、JSONを辞書で返す。"""
    import requests
    llm = cfg["llm"]
    body = {"token": llm["proxy_token"], "team": cfg.get("team_id", ""),
            "system": build_system_prompt(places), "user": text}
    r = requests.post(llm["proxy_url"], json=body, timeout=llm.get("timeout_sec", 20))
    r.raise_for_status()
    data = r.json()
    if not data.get("ok"):
        raise RuntimeError(data.get("error", "中継でエラーが起きました"))
    raw = data["text"].strip()
    raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    return json.loads(m.group(0) if m else raw)


def match_offline(text, places):
    """名前・言い換え（aliases）が文中に出てくる順に行き先を返す。"""
    hits = []
    for name, p in places.items():
        words = [name] + list(p.get("aliases", []) or [])
        pos = [text.find(w) for w in words if w and text.find(w) >= 0]
        if pos:
            hits.append((min(pos), name))
    hits.sort()
    names = [n for _, n in hits]
    if not names:
        return {"destinations": [], "reply": "",
                "question": "行き先がわかりませんでした。場所の名前を入れてもう一度どうぞ。"}
    return {"destinations": names, "reply": f"{'、'.join(names)}へ向かいます。", "question": ""}


def validate(result, places):
    """辞書にない名前を取り除く。取り除いたものを2つ目の戻り値で返す。"""
    dests = result.get("destinations") or []
    if isinstance(dests, str):
        dests = [dests]
    ok = [d for d in dests if d in places]
    bad = [d for d in dests if d not in places]
    return ok, bad


# ---------------- 実行の部分 ----------------
def main():
    offline = "--offline" in sys.argv
    no_move = "--no-move" in sys.argv
    cfg = load_config()
    places = load_places()
    print("登録されている場所：", "、".join(places.keys()))
    print("モード：", "オフライン（キーワード一致）" if offline else "生成AI（Claude）",
          "／ ロボットは動かしません" if no_move else "")

    nav = None
    if not no_move:
        import rclpy
        from nav_helper import make_navigator
        rclpy.init()
        nav = make_navigator()

    try:
        while True:
            text = input("\n指示を入力してください（終了は q）：").strip()
            if text.lower() == "q":
                break
            if not text:
                continue
            try:
                result = match_offline(text, places) if offline else ask_llm(text, places, cfg)
            except Exception as e:  # 通信エラーなど
                print(f"  通信エラー：{e}")
                print("  → 「--offline」を付けて起動し直すと、ネットなしで試せます。")
                continue
            ok, bad = validate(result, places)
            print(f"  生成AIの解釈 → 行き先：{ok if ok else 'なし'}")
            if bad:
                print(f"  （辞書にない名前 {bad} が返ってきたので無視しました）")
            if result.get("reply"):
                print(f"  ロボット：「{result['reply']}」")
            if not ok:
                q = result.get("question") or "どこへ行けばよいですか？"
                print(f"  ロボット：「{q}」")
                continue
            if no_move:
                continue
            from nav_helper import go_to
            for name in ok:
                if not go_to(nav, name, places[name]):
                    print("  途中で止まったので、残りの行き先は取りやめました。")
                    break
    except (KeyboardInterrupt, EOFError):
        if nav is not None:
            nav.cancelTask()
    if nav is not None:
        import rclpy
        nav.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
