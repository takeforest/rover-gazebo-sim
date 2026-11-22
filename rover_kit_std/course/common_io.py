"""講座スクリプト共通：設定ファイルと場所辞書の読み書き。"""
import os

import yaml

COURSE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_config():
    with open(os.path.join(COURSE_DIR, "course_config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def places_path():
    return os.path.join(COURSE_DIR, "places.yaml")


def load_places(path=None):
    """places.yaml を読む。なければ places_standard.yaml を使う。"""
    path = path or places_path()
    if not os.path.exists(path):
        path = os.path.join(COURSE_DIR, "places_standard.yaml")
        print(f"（places.yaml がないので標準の場所辞書を使います: {path}）")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("places", {})


def save_places(places, path=None):
    path = path or places_path()
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"places": places}, f, allow_unicode=True, sort_keys=False)
    return path
