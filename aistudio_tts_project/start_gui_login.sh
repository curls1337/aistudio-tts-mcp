#!/usr/bin/env bash

PROFILE_NAME="${1:-akun1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILE_DIR="$SCRIPT_DIR/profiles/$PROFILE_NAME"
mkdir -p "$PROFILE_DIR"

# Graceful pre-cleanup so Chrome flushes cookies instead of instant SIGKILL
pkill -TERM -f "google-chrome.*--user-data-dir=$PROFILE_DIR" 2>/dev/null
for _ in $(seq 1 15); do
    pgrep -f "google-chrome.*--user-data-dir=$PROFILE_DIR" >/dev/null || break
    sleep 0.3
done
pkill -9 -f "google-chrome.*--user-data-dir=$PROFILE_DIR" 2>/dev/null
pkill -9 -f "Xvfb :99" 2>/dev/null
pkill -9 -f "x11vnc.*:99" 2>/dev/null
pkill -9 -f "websockify.*6080" 2>/dev/null
sleep 1

export DISPLAY=:99
Xvfb :99 -screen 0 1280x800x24 &
XPID=$!
sleep 1

openbox &
OPID=$!

x11vnc -display :99 -nopw -forever -listen 127.0.0.1 -rfbport 5900 >/dev/null 2>&1 &
VPID=$!

websockify --web /usr/share/novnc 6080 localhost:5900 >/dev/null 2>&1 &
WPID=$!

echo "=========================================================="
echo "  noVNC GUI Login Server AKTIF untuk Profil: $PROFILE_NAME"
echo "=========================================================="
echo "Buka link berikut di browser laptop Anda:"
echo "👉 http://127.0.0.1:6080/vnc.html?autoconnect=true&resize=remote  (atau ganti 127.0.0.1 dengan IP server Anda)"
echo "=========================================================="

google-chrome \
    --user-data-dir="$PROFILE_DIR" \
    --password-store=basic \
    --disable-blink-features=AutomationControlled \
    --disable-dev-shm-usage \
    --no-first-run \
    --no-default-browser-check \
    --disable-session-crashed-bubble \
    --window-size=1260,760 \
    --window-position=10,10 \
    "https://aistudio.google.com/generate-speech?model=gemini-3.8-flash-tts" &
CPID=$!

echo "PIDs: Xvfb=$XPID, Openbox=$OPID, x11vnc=$VPID, websockify=$WPID, Chrome=$CPID"
echo "Tekan Ctrl+C atau jalankan ./stop_gui_login.sh jika selesai login."
wait $CPID
