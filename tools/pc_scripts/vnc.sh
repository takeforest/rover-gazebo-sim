#!/bin/bash
# ローバーの画面をVNCで見る
source ~/rover/env.sh
echo "=== ensuring x11vnc is running on rover ==="
# 注意: pgrep -f だと ssh コマンド自身の文字列にマッチするため -x (完全一致) を使う
ssh $SSHOPT $ROVER 'if pgrep -x x11vnc >/dev/null; then echo "already running"; else
  x11vnc -display :0 -auth /home/pi/.Xauthority -rfbauth /home/pi/.vnc/passwd \
         -forever -shared -repeat -rfbport 5900 -bg -o /home/pi/.vnc/x11vnc.log >/dev/null 2>&1
  sleep 3
  pgrep -x x11vnc >/dev/null && echo "started" || { echo "FAILED to start"; tail -5 /home/pi/.vnc/x11vnc.log; exit 1; }
fi
ss -ltn | grep -q ":5900" && echo "port 5900 listening" || echo "port 5900 NOT listening"'
echo "=== connecting viewer ==="
exec xtigervncviewer -passwd ~/.vnc/rover.passwd -Shared 192.168.32.206:5900
