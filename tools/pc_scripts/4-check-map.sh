#!/bin/bash
# 地図がNav2に使えるか検査する  使い方: ./4-check-map.sh arena
NAME="${1:-arena}"
Y=~/maps/"$NAME".yaml
[ -f "$Y" ] || { echo "地図がありません: $Y"; ls ~/maps/ 2>/dev/null; exit 1; }
python3 - "$Y" <<'PY'
import sys, yaml, os
y=yaml.safe_load(open(sys.argv[1]))
d=os.path.dirname(sys.argv[1])
pgm=os.path.join(d, y['image'])
ox,oy,_=y['origin']; res=y['resolution']
with open(pgm,'rb') as f: data=f.read()
parts=[]; i=0
while len(parts)<4 and i<len(data):
    if data[i:i+1]==b'#':
        while data[i:i+1] not in (b'\n',b''): i+=1
    tok=b''
    while data[i:i+1].strip():
        tok+=data[i:i+1]; i+=1
    if tok: parts.append(tok)
    i+=1
w,h=int(parts[1]),int(parts[2]); px=data[i:]
free=sum(1 for b in px if b>=250); occ=sum(1 for b in px if b<=5)
unk=len(px)-free-occ; tot=max(len(px),1)
x0,x1=ox,ox+w*res; y0,y1=oy,oy+h*res
print(f"地図: {sys.argv[1]}")
print(f"  サイズ    : {w} x {h} セル  =  {w*res:.2f} m x {h*res:.2f} m")
print(f"  x の範囲  : {x0:.3f} 〜 {x1:.3f} m")
print(f"  y の範囲  : {y0:.3f} 〜 {y1:.3f} m")
print(f"  空間/壁/未知 : {free/tot*100:.1f}% / {occ/tot*100:.1f}% / {unk/tot*100:.1f}%")
print("")
ng=[]
if w*res < 2.0 or h*res < 2.0:
    ng.append(f"狭すぎます({w*res:.2f}m x {h*res:.2f}m)。Nav2の実用には3m x 4m程度が目安です")
if not (x0 <= 0.0 <= x1 and y0 <= 0.0 <= y1):
    ng.append("ロボットの開始位置(地図原点 0,0)が地図の外です。"
              "2D Pose Estimate で初期位置を指定できません")
if unk/tot > 0.35:
    ng.append(f"未知領域が多すぎます({unk/tot*100:.0f}%)")
if ng:
    print("判定: このままではNav2に使えません")
    for n in ng: print(f"  - {n}")
    print("\n  → ~/rover/3-slam-restart.sh で作り直してください")
else:
    print("判定: Nav2に使えます")
    print(f"  2D Pose Estimate は、ロボットの実際の位置 (地図上の原点 0,0 付近) をクリックしてください")
PY
