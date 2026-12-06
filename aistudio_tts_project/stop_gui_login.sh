#!/usr/bin/env bash
pkill -TERM -f "google-chrome.*profiles" 2>/dev/null
for _ in $(seq 1 18); do
    pgrep -f "google-chrome.*profiles" >/dev/null || break
    sleep 0.3
done
pkill -9 -f "google-chrome.*profiles" 2>/dev/null
pkill -9 -f "websockify.*6080" 2>/dev/null
pkill -9 -f "x11vnc.*:99" 2>/dev/null
pkill -9 -f "openbox" 2>/dev/null
pkill -9 -f "Xvfb :99" 2>/dev/null
echo "GUI Login server telah dinonaktifkan."
