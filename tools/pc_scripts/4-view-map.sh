#!/bin/bash
# 保存した地図をPNGに変換してWindows側に出す  使い方: ./4-view-map.sh arena
NAME="${1:-arena}"
SRC=~/maps/"$NAME".pgm
OUT=/mnt/c/Users/kouse/Downloads/"$NAME"_map.png
[ -f "$SRC" ] || { echo "地図が見つかりません: $SRC"; ls ~/maps/; exit 1; }
python3 - "$SRC" "$OUT" <<'PY'
import sys
from PIL import Image
src, out = sys.argv[1], sys.argv[2]
im = Image.open(src).convert('L')
w, h = im.size
scale = max(1, min(20, 900 // max(w, h)))
im2 = im.resize((w*scale, h*scale), Image.NEAREST)
im2.save(out)
print(f"  元サイズ: {w} x {h} セル  ({w*0.05:.2f} m x {h*0.05:.2f} m)")
print(f"  {scale}倍に拡大して保存: {out}")
print("  白=通れる空間 / 黒=壁 / 灰=未知")
PY
echo ""
echo "エクスプローラーの ダウンロード フォルダから開いてください。"
