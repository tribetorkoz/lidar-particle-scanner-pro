#!/usr/bin/env bash
# مشرف النفق: يفتح نفقاً عاماً، يكتب الرابط في saved/.public_url، ويراقب صحّته
# كل 20 ثانية ويعيد الإقلاع تلقائياً إذا مات — فلا يبقى رابط ميت في الواجهة.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${1:-8080}"
CF="${CLOUDFLARED_BIN:-/tmp/cloudflared}"
LOG=/tmp/tunnel.log
URLF="$ROOT/saved/.public_url"
mkdir -p "$ROOT/saved"

while true; do
  : > "$LOG"
  rm -f "$URLF"      # لا نُبقي رابطاً قديماً ميتاً معروضاً في الواجهة
  "$CF" tunnel --protocol quic --url "http://127.0.0.1:$PORT" \
        --no-autoupdate --metrics 127.0.0.1:0 >> "$LOG" 2>&1 &
  PID=$!
  URL=""
  for _ in $(seq 1 45); do
    sleep 1
    URL=$(grep -o "https://[a-z0-9-]*\.trycloudflare\.com" "$LOG" | tail -1)
    [ -n "$URL" ] && break
  done
  # لا ننشر رابطاً قبل أن نتحقّق منه من الخارج (رابط ميت = أسوأ من لا رابط)
  if [ -n "$URL" ]; then
    for _ in $(seq 1 12); do
      code=$(curl -s -o /dev/null -m 12 -w "%{http_code}" "$URL/" || echo 000)
      [ "$code" = "200" ] && break
      sleep 5
    done
    if [ "$code" = "200" ]; then
      printf "%s" "$URL" > "$URLF"
      echo "[tunnel] verified up: $URL"
    else
      echo "[tunnel] url not verified ($code) — not publishing: $URL"
    fi
  else
    echo "[tunnel] no url yet"
  fi
  # مراقبة: إن فشل الرابط مرتين متتاليتين نعيد الإقلاع
  fails=0
  while kill -0 "$PID" 2>/dev/null; do
    sleep 20
    if [ -n "$URL" ]; then
      code=$(curl -s -o /dev/null -m 15 -w "%{http_code}" "$URL/" || echo 000)
      if [ "$code" = "200" ] || [ "$code" = "302" ]; then fails=0; else
        fails=$((fails+1)); echo "[tunnel] health $code ($fails)"
        if [ "$fails" -ge 2 ]; then echo "[tunnel] restarting"; kill "$PID" 2>/dev/null; break; fi
      fi
    fi
  done
  wait "$PID" 2>/dev/null
  sleep 2
done
