#!/usr/bin/env python3
"""
Localhost-only noVNC session manager for AI Studio TTS manual login / CAPTCHA takeover.
- Binds x11vnc strictly to 127.0.0.1:5900 and websockify strictly to 127.0.0.1:6080.
- Exposed only via authenticated aionui-proxy (/devcurl-vnc/...).
- Uses graceful SIGTERM on Chrome before stopping Xvfb so cookies/session flush cleanly to disk.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

def _resolve_default_tts_dir() -> Path:
    env_dir = (os.environ.get("AISTUDIO_TTS_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    legacy_dir = Path.home() / ".hermes/workspace/conversations/users/system_default_user/2026/11/24/hermes-temp-1e08ed91/aistudio_tts_project"
    local_dir = Path(__file__).resolve().parent / "aistudio_tts_project"
    if (local_dir / "profiles").is_dir() and any((local_dir / "profiles").iterdir()):
        return local_dir
    if legacy_dir.is_dir():
        return legacy_dir
    return local_dir


DEFAULT_TTS_DIR = _resolve_default_tts_dir()
STATE_FILE = Path("/tmp/aistudio_tts_vnc_state.json")
DISPLAY = ":99"
VNC_PORT = 5900
WS_PORT = 6080
AI_STUDIO_URL = "https://aistudio.google.com/generate-speech?model=gemini-3.8-flash-tts"
VNC_REL_URL = "/devcurl-vnc/vnc.html?autoconnect=true&resize=remote&path=devcurl-vnc/websockify"
VNC_PUBLIC_URL = os.environ.get(
    "AISTUDIO_VNC_PUBLIC_URL",
    f"http://127.0.0.1:6080/vnc.html?autoconnect=true&resize=remote"
    if not (Path.home() / "apps/aionui-proxy").is_dir()
    else f"https://aion.5nod.com{VNC_REL_URL}",
)
SAFE_PROFILE_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.4):
            return True
    except OSError:
        return False


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 1:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _load_state() -> dict[str, Any]:
    if not STATE_FILE.is_file():
        return {}
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_state(state: dict[str, Any]) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        os.chmod(STATE_FILE, 0o600)
    except OSError:
        pass


def _graceful_kill_pid(pid: int | None, wait_sec: float = 4.0) -> None:
    if not _pid_alive(pid):
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.time() + wait_sec
    while time.time() < deadline:
        if not _pid_alive(pid):
            return
        time.sleep(0.15)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def _iter_matching_pids(exe_names: tuple[str, ...], must_contain: str) -> list[int]:
    """Safely find PIDs whose real executable matches exe_names and cmdline contains must_contain."""
    my_pid = os.getpid()
    found: list[int] = []
    proc_root = Path("/proc")
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == my_pid:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
            if not raw:
                continue
            parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
            if not parts:
                continue
            base0 = Path(parts[0]).name.lower()
            base1 = Path(parts[1]).name.lower() if len(parts) > 1 else ""
            if base0 not in exe_names and base1 not in exe_names:
                continue
            joined = " ".join(parts)
            if must_contain in joined:
                found.append(pid)
        except OSError:
            continue
    return found


def stop_vnc(tts_dir: Path = DEFAULT_TTS_DIR) -> dict[str, Any]:
    """Gracefully stop Chrome (flushing cookies), then stop websockify/x11vnc/openbox/Xvfb :99."""
    state = _load_state()
    pids = state.get("pids") if isinstance(state.get("pids"), dict) else {}

    # 1. Gracefully terminate Chrome first so Google login cookies flush to disk
    _graceful_kill_pid(pids.get("chrome"), wait_sec=5.0)
    chrome_pids = _iter_matching_pids(("chrome", "google-chrome", "chromium"), f"{tts_dir}/profiles/")
    for pid in chrome_pids:
        _graceful_kill_pid(pid, wait_sec=3.0)

    # 2. Stop noVNC stack on :99 / 5900 / 6080 (never touches unrelated shells!)
    for key in ("websockify", "x11vnc", "openbox", "xvfb"):
        _graceful_kill_pid(pids.get(key), wait_sec=2.0)

    for exe_names, needle in (
        (("websockify", "python", "python3"), f"127.0.0.1:{WS_PORT}"),
        (("x11vnc",), DISPLAY),
        (("xvfb",), DISPLAY),
    ):
        for pid in _iter_matching_pids(exe_names, needle):
            _graceful_kill_pid(pid, wait_sec=2.0)

    try:
        STATE_FILE.unlink(missing_ok=True)
    except OSError:
        pass
    return {"ok": True, "active": False}


def ensure_vnc_display(profile: str = "", email: str = "", mode: str = "login", tts_dir: Path = DEFAULT_TTS_DIR) -> dict[str, Any]:
    """Ensure Xvfb :99 + openbox + x11vnc (127.0.0.1:5900) + websockify (127.0.0.1:6080) are running."""
    # Always start clean so no stale Chrome window or lock lingers on :99
    stop_vnc(tts_dir)

    env = os.environ.copy()
    env["DISPLAY"] = DISPLAY

    xvfb = subprocess.Popen(
        ["Xvfb", DISPLAY, "-screen", "0", "1280x800x24", "-nolisten", "tcp"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    time.sleep(0.7)

    openbox = subprocess.Popen(
        ["openbox"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    time.sleep(0.4)

    x11vnc = subprocess.Popen(
        ["x11vnc", "-display", DISPLAY, "-nopw", "-forever", "-shared", "-localhost", "-no6", "-listen", "127.0.0.1", "-rfbport", str(VNC_PORT)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(25):
        if _port_open(VNC_PORT):
            break
        time.sleep(0.15)

    ws = subprocess.Popen(
        ["websockify", "--web", "/usr/share/novnc", f"127.0.0.1:{WS_PORT}", f"127.0.0.1:{VNC_PORT}"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(25):
        if _port_open(WS_PORT):
            break
        time.sleep(0.15)

    state = {
        "active": _port_open(WS_PORT),
        "display": DISPLAY,
        "profile": profile,
        "email": email,
        "mode": mode,
        "started_at": datetime.datetime.now().isoformat(),
        "vnc_url": VNC_REL_URL,
        "vnc_public_url": VNC_PUBLIC_URL,
        "pids": {
            "xvfb": xvfb.pid,
            "openbox": openbox.pid,
            "x11vnc": x11vnc.pid,
            "websockify": ws.pid,
            "chrome": None,
        },
    }
    _save_state(state)
    return state


def attach_chrome_pid(pid: int, profile: str = "", email: str = "", mode: str = "login") -> None:
    state = _load_state()
    if not state:
        return
    state.setdefault("pids", {})["chrome"] = pid
    if profile:
        state["profile"] = profile
    if email:
        state["email"] = email
    if mode:
        state["mode"] = mode
    _save_state(state)


def start_manual_vnc(profile_name: str, tts_dir: Path = DEFAULT_TTS_DIR) -> dict[str, Any]:
    """Start live noVNC + Chrome directly on Google AI Studio for manual login."""
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", (profile_name or "").strip()).strip("_") or "akun_baru"
    if not SAFE_PROFILE_RE.match(clean):
        return {"ok": False, "error": "Nama profil tidak valid."}

    profile_dir = tts_dir / "profiles" / clean
    profile_dir.mkdir(parents=True, exist_ok=True)

    state = ensure_vnc_display(profile=clean, mode="manual", tts_dir=tts_dir)
    if not state.get("active"):
        return {"ok": False, "error": "Gagal menyalakan server noVNC pada port lokal 6080."}

    # Clear stale SingletonLock if no active Chrome owns this profile
    if not _iter_matching_pids(("chrome", "google-chrome", "chromium"), str(profile_dir)):
        for lk in ("SingletonLock", "SingletonSocket", "SingletonCookie"):
            try:
                p_lk = profile_dir / lk
                if p_lk.is_symlink() or p_lk.exists():
                    p_lk.unlink(missing_ok=True)
            except OSError:
                pass

    env = os.environ.copy()
    env["DISPLAY"] = DISPLAY
    chrome = subprocess.Popen(
        [
            "google-chrome",
            f"--user-data-dir={profile_dir}",
            "--password-store=basic",
            "--disable-blink-features=AutomationControlled",
            "--disable-dev-shm-usage",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-session-crashed-bubble",
            "--window-size=1260,760",
            "--window-position=10,10",
            AI_STUDIO_URL,
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    attach_chrome_pid(chrome.pid, profile=clean, mode="manual")
    time.sleep(1.0)
    return {
        "ok": True,
        "active": True,
        "profile": clean,
        "mode": "manual",
        "vnc_url": VNC_REL_URL,
        "vnc_public_url": VNC_PUBLIC_URL,
    }


def get_status() -> dict[str, Any]:
    state = _load_state()
    ws_up = _port_open(WS_PORT)
    if not ws_up:
        return {"ok": True, "active": False, "profile": "", "email": "", "mode": "", "vnc_url": VNC_REL_URL, "vnc_public_url": VNC_PUBLIC_URL}
    return {
        "ok": True,
        "active": True,
        "profile": state.get("profile", ""),
        "email": state.get("email", ""),
        "mode": state.get("mode", "manual"),
        "started_at": state.get("started_at"),
        "vnc_url": VNC_REL_URL,
        "vnc_public_url": VNC_PUBLIC_URL,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Localhost noVNC manager for AI Studio TTS")
    ap.add_argument("action", choices=("status", "start", "stop"))
    ap.add_argument("--profile", default="akun_baru")
    ap.add_argument("--tts-dir", default=str(DEFAULT_TTS_DIR))
    args = ap.parse_args()
    tts_dir = Path(args.tts_dir)

    if args.action == "status":
        res = get_status()
    elif args.action == "start":
        res = start_manual_vnc(args.profile, tts_dir=tts_dir)
    else:
        res = stop_vnc(tts_dir=tts_dir)
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
