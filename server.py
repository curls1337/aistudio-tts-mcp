#!/usr/bin/env python3
"""
AI Studio TTS MCP Server (stdio transport via FastMCP).
Exposes clean MCP tools backed by the user's local aistudio_tts_project profiles
and Video Remotion Studio audio/Whisper caption pipeline.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import re
import shutil
import signal
import sys
import tempfile
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

# Optional Docker/container <-> host path translation (active only when --path-map is passed in HTTP bridge mode)
PATH_MAPS: list[tuple[str, str]] = []
DEFAULT_BRIDGE_OUT_DIR: Path | None = None


def _to_host_path(raw: str, is_dir: bool = False) -> Path:
    """Translate a container path (e.g. /a0/usr/...) into its mapped host path when bridge --path-map is enabled."""
    s = str(raw or "").strip()
    if not PATH_MAPS:
        return Path(s).expanduser().resolve()
    if not s:
        base = DEFAULT_BRIDGE_OUT_DIR or (DEFAULT_TTS_DIR / "outputs")
        return base.resolve()
    for c_pref, h_pref in PATH_MAPS:
        c_norm = c_pref.rstrip("/")
        h_norm = h_pref.rstrip("/")
        if s == c_norm:
            return Path(h_norm).resolve()
        if s.startswith(c_norm + "/"):
            return Path(h_norm + s[len(c_norm):]).resolve()
        if s == h_norm or s.startswith(h_norm + "/"):
            return Path(s).resolve()
    # Unmapped container path (e.g. /tmp/foo.wav or relative path): redirect into shared bridge output folder!
    if DEFAULT_BRIDGE_OUT_DIR is not None:
        base_name = Path(s).name or ("dialogue" if is_dir else "tts_output.wav")
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", base_name).strip("._") or ("dialogue" if is_dir else "tts_output.wav")
        return (DEFAULT_BRIDGE_OUT_DIR / safe_name).resolve()
    return Path(s).expanduser().resolve()


def _to_client_path(host_path: str | Path | None) -> str | None:
    """Translate a host path back into the container path for Docker MCP clients."""
    if host_path is None:
        return None
    s = str(host_path)
    if not PATH_MAPS:
        return s
    resolved = str(Path(s).resolve())
    for c_pref, h_pref in PATH_MAPS:
        c_norm = c_pref.rstrip("/")
        h_norm = str(Path(h_pref).resolve()).rstrip("/")
        if resolved == h_norm:
            return c_norm
        if resolved.startswith(h_norm + "/"):
            return c_norm + resolved[len(h_norm):]
    return s

HERE = Path(__file__).resolve().parent
WORKER_SCRIPT = HERE / "tts_worker.py"


def _resolve_default_tts_dir() -> Path:
    env_dir = (os.environ.get("AISTUDIO_TTS_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    legacy_dir = Path.home() / ".hermes/workspace/conversations/users/system_default_user/2026/11/24/hermes-temp-1e08ed91/aistudio_tts_project"
    local_dir = HERE / "aistudio_tts_project"
    if (local_dir / "profiles").is_dir() and any((local_dir / "profiles").iterdir()):
        return local_dir
    if legacy_dir.is_dir():
        return legacy_dir
    return local_dir


def _resolve_studio_py() -> Path:
    env_val = (os.environ.get("VIDEO_STUDIO_PY") or "").strip()
    if env_val:
        return Path(env_val).expanduser()
    ext_py = Path.home() / "apps/video-remotion-studio/.venv/bin/python"
    if ext_py.is_file():
        return ext_py
    local_venv = HERE / ".venv/bin/python"
    if local_venv.is_file():
        return local_venv
    return Path(sys.executable or "python3")


def _resolve_studio_scripts() -> Path:
    env_val = (os.environ.get("VIDEO_STUDIO_SCRIPTS") or "").strip()
    if env_val:
        return Path(env_val).expanduser()
    ext_scripts = Path.home() / "apps/video-remotion-studio/scripts"
    if (ext_scripts / "audio_studio.py").is_file():
        return ext_scripts
    return HERE / "scripts"


DEFAULT_TTS_DIR = _resolve_default_tts_dir()
STUDIO_PY = _resolve_studio_py()
STUDIO_SCRIPTS = _resolve_studio_scripts()

NINEROUTE_GEMINI_VOICES_MALE = [
    "Puck", "Charon", "Fenrir", "Orus", "Enceladus", "Iapetus", "Umbriel", "Algieba",
    "Algenib", "Rasalgethi", "Alnilam", "Schedar", "Achird", "Zubenelgenubi",
    "Sadachbia", "Sadaltager",
]
NINEROUTE_GEMINI_VOICES_FEMALE = [
    "Zephyr", "Kore", "Leda", "Aoede", "Callirrhoe", "Autonoe", "Despina", "Erinome",
    "Laomedeia", "Achernar", "Gacrux", "Pulcherrima", "Vindemiatrix", "Sulafat",
]
VOICE_MAP_AISTUDIO_TO_9ROUTE = {
    "Brio": "Algieba", "Tavi": "Enceladus", "Ludo": "Alnilam", "Koda": "Orus",
    "Bodi": "Charon", "Mako": "Sadachbia", "Jori": "Achird", "Rami": "Rasalgethi",
    "Fola": "Sulafat", "Kira": "Erinome", "Lumi": "Vindemiatrix", "Sola": "Laomedeia", "Nika": "Zephyr",
}

VOICE_MAP_25 = {
    "Brio": "Orus",
    "Tavi": "Puck",
    "Ludo": "Fenrir",
    "Kira": "Aoede",
    "Fola": "Kore",
    "Koda": "Puck",
    "Lumi": "Aoede",
    "Bodi": "Charon",
    "Sola": "Aoede",
    "Nika": "Kore",
    "Mako": "Fenrir",
    "Jori": "Orus",
    "Rami": "Charon",
}

VOICE_MAP_30_TO_38 = {
    "Puck": "Tavi",
    "Charon": "Bodi",
    "Fenrir": "Ludo",
    "Orus": "Koda",
    "Enceladus": "Tavi",
    "Iapetus": "Jori",
    "Umbriel": "Brio",
    "Algieba": "Brio",
    "Algenib": "Rami",
    "Rasalgethi": "Rami",
    "Alnilam": "Ludo",
    "Schedar": "Jori",
    "Achird": "Jori",
    "Zubenelgenubi": "Koda",
    "Sadachbia": "Mako",
    "Sadaltager": "Brio",
    "Zephyr": "Nika",
    "Kore": "Kira",
    "Leda": "Sola",
    "Aoede": "Fola",
    "Callirrhoe": "Fola",
    "Autonoe": "Nika",
    "Despina": "Lumi",
    "Erinome": "Kira",
    "Laomedeia": "Sola",
    "Achernar": "Nika",
    "Gacrux": "Lumi",
    "Pulcherrima": "Kira",
    "Vindemiatrix": "Lumi",
    "Sulafat": "Fola",
}
_VOICE_30_TO_38_LOWER = {k.lower(): v for k, v in VOICE_MAP_30_TO_38.items()}

mcp = FastMCP(
    "aistudio-tts",
    instructions=(
        "Google AI Studio & 9route Gemini TTS MCP Server. Generates expressive Indonesian and English "
        "speech WAV files (single-speaker or multi-speaker dialogue with optional Whisper word-level "
        "captions). Choose voices and style directions dynamically per story/reel from all 13 AI Studio "
        "featured voices + 30 Gemini prebuilt voices + 2,000+ AI Studio catalog (call tts_list_voices). "
        "Supports gemini-3.8-flash-tts / gemini-3.8-flash-lite-tts via Chrome Round-Robin with automatic "
        "fallback to 9route Gemini TTS (3.1/2.5) and Natural Multilingual HD."
    ),
)


def _worker_python() -> str:
    venv_py = DEFAULT_TTS_DIR / "venv" / "bin" / "python"
    if venv_py.is_file():
        return str(venv_py)
    local_venv = HERE / ".venv" / "bin" / "python"
    if local_venv.is_file():
        return str(local_venv)
    return sys.executable or "python3"


def _load_profiles_cfg() -> dict[str, Any]:
    cfg_path = DEFAULT_TTS_DIR / "profiles.json"
    pdir = DEFAULT_TTS_DIR / "profiles"
    disk_profiles = sorted(d.name for d in pdir.iterdir() if d.is_dir()) if pdir.is_dir() else []
    cfg: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    ordered = [p for p in cfg.get("profiles", []) if p in disk_profiles]
    for dp in disk_profiles:
        if dp not in ordered:
            ordered.append(dp)
    active = cfg.get("active_profile")
    if active not in ordered:
        active = ordered[0] if ordered else ""
    info = cfg.get("profiles_info") if isinstance(cfg.get("profiles_info"), dict) else {}
    return {"active_profile": active, "profiles": ordered, "profiles_info": info}


def _safe_slug(name: str, fallback: str = "speech") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", (name or "").strip()).strip("_.")
    return cleaned[:64] if cleaned else fallback


_ACTIVE_WORKER_PGIDS: set[int] = set()


def _cleanup_orphan_xvfb_runs() -> None:
    """Reap leftover xvfb-run Xvfb orphans (never :98/:99/:120) when no worker is active."""
    if _ACTIVE_WORKER_PGIDS:
        return
    my_uid = str(os.getuid())
    proc_root = Path("/proc")
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return

    # Abort cleanup if any tts_worker.py process is still running anywhere
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes().decode("utf-8", errors="ignore")
            if "tts_worker.py" in raw:
                return
        except OSError:
            continue

    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            st = (entry / "status").read_text(errors="ignore")
            m_uid = re.search(r"^Uid:\s+(\d+)", st, re.M)
            m_ppid = re.search(r"^PPid:\s+(\d+)", st, re.M)
            if not m_uid or m_uid.group(1) != my_uid:
                continue
            if not m_ppid or m_ppid.group(1) not in ("1", "955"):
                continue
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
        except OSError:
            continue
        if "Xvfb " not in cmd or "xvfb-run." not in cmd:
            continue
        if any(d in cmd for d in (" :98 ", " :99 ", " :120 ")):
            continue
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        m_auth = re.search(r"-auth\s+(\S+)", cmd)
        if m_auth:
            auth_dir = Path(m_auth.group(1)).parent
            if "xvfb-run." in auth_dir.name:
                shutil.rmtree(auth_dir, ignore_errors=True)


async def _terminate_process_group(proc: asyncio.subprocess.Process | None, pgid: int | None) -> None:
    """Terminate a process group cleanly (SIGTERM -> brief grace -> SIGKILL) so Xvfb & Chrome never leak."""
    if not pgid or pgid <= 1 or pgid == os.getpgrp():
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        pass
    if proc is not None and proc.returncode is None:
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.5)
        except (asyncio.TimeoutError, Exception):
            pass
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass
    if proc is not None and proc.returncode is None:
        try:
            await asyncio.wait_for(proc.wait(), timeout=1.5)
        except Exception:
            pass


async def _run_worker(job: dict[str, Any], timeout_sec: int = 900, mode: str = "batch", use_vnc: bool = False) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", prefix="aistudio_tts_job_", delete=False, encoding="utf-8") as tf:
        job_path = Path(tf.name)
        os.chmod(job_path, 0o600)
        json.dump(job, tf, ensure_ascii=False, indent=2)

    proc: asyncio.subprocess.Process | None = None
    pgid: int | None = None
    try:
        if not use_vnc:
            _cleanup_orphan_xvfb_runs()
            cmd = [
                "xvfb-run",
                "-a",
                _worker_python(),
                str(WORKER_SCRIPT),
                "--mode",
                mode,
                "--tts-dir",
                str(DEFAULT_TTS_DIR),
                "--job-json",
                str(job_path),
            ]
        else:
            cmd = [
                _worker_python(),
                str(WORKER_SCRIPT),
                "--mode",
                mode,
                "--use-vnc",
                "--tts-dir",
                str(DEFAULT_TTS_DIR),
                "--job-json",
                str(job_path),
            ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        pgid = proc.pid
        if not use_vnc and pgid:
            _ACTIVE_WORKER_PGIDS.add(pgid)
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except asyncio.TimeoutError:
            if not use_vnc:
                await _terminate_process_group(proc, pgid)
            else:
                try:
                    proc.kill()
                    await proc.communicate()
                except Exception:
                    pass
            return {"ok": False, "error": f"Worker timeout setelah {timeout_sec} detik."}
        except BaseException:
            if not use_vnc:
                await _terminate_process_group(proc, pgid)
            raise

        stdout_txt = stdout_b.decode("utf-8", errors="replace").strip()
        stderr_txt = stderr_b.decode("utf-8", errors="replace").strip()
        if not stdout_txt:
            return {
                "ok": False,
                "error": "Worker keluar tanpa output JSON.",
                "returncode": proc.returncode,
                "stderr_tail": stderr_txt[-1200:],
            }
        # Parse last JSON line in case anything else leaked before it
        last_line = stdout_txt.splitlines()[-1]
        try:
            data = json.loads(last_line)
        except Exception:
            try:
                data = json.loads(stdout_txt)
            except Exception as e:
                return {
                    "ok": False,
                    "error": f"Gagal parse JSON worker: {e}",
                    "stdout_tail": stdout_txt[-800:],
                    "stderr_tail": stderr_txt[-800:],
                }
        if not data.get("ok") and stderr_txt:
            data["worker_log_tail"] = stderr_txt[-800:]
        return data
    finally:
        if not use_vnc and pgid:
            await _terminate_process_group(proc, pgid)
            _ACTIVE_WORKER_PGIDS.discard(pgid)
        try:
            job_path.unlink(missing_ok=True)
        except Exception:
            pass


async def _run_subprocess(cmd: list[str], timeout_sec: int = 300) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    pgid = proc.pid
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        return (
            proc.returncode or 0,
            stdout_b.decode("utf-8", errors="replace"),
            stderr_b.decode("utf-8", errors="replace"),
        )
    except (asyncio.TimeoutError, BaseException):
        await _terminate_process_group(proc, pgid)
        raise


@mcp.tool()
async def tts_list_voices(model: str = "all") -> str:
    """
    List all available Google AI Studio TTS voices (13 featured + 2,000+ searchable catalog),
    all 30 official Gemini prebuilt voices (with trait & story-role descriptions),
    style presets, expression tags, genre casting matrix, and model fallback chain.

    Args:
        model: Filter view: "all" (default), "gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts", or "gemini-2.5-flash-preview-tts".
    """
    ref_path = DEFAULT_TTS_DIR / "reference_tts.json"
    ref: dict[str, Any] = {}
    if ref_path.is_file():
        try:
            ref = json.loads(ref_path.read_text(encoding="utf-8"))
        except Exception:
            ref = {}
    models_supported = ref.get("models_supported", {})
    cfg_nar = _load_narrator_voice_cfg()
    payload: dict[str, Any] = {
        "default_model": "gemini-3.8-flash-tts",
        "mandatory_narrator_voice": cfg_nar,
        "narrator_shortlist": _load_narrator_shortlist(cfg_nar),
        "aistudio_models": models_supported.get(
            "aistudio_web", ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"]
        ),
        "primary_fallback_models": models_supported.get(
            "nineroute_api",
            [
                "9route/gemini-3.1-flash-tts-preview",
                "9route/gemini-2.5-flash-preview-tts",
                "9route/gemini-2.5-pro-preview-tts",
            ],
        ),
        "secondary_fallback_model": "gemini-2.5-flash-preview-tts",
        "edge_tts_disabled": True,
        "tts_policy": "HANYA Google AI Studio TTS (gemini-3.8-flash-tts / gemini-2.5-flash-preview-tts) dan 9route Gemini TTS API. Edge TTS (natural-multilingual-hd) DILARANG KERAS.",
        "models_supported": {k: v for k, v in models_supported.items() if k != "last_resort"},
        "voice_map_38_to_25": VOICE_MAP_25,
        "voice_map_aistudio_to_9route": VOICE_MAP_AISTUDIO_TO_9ROUTE,
        "nineroute_gemini_voices_total": 30,
        "nineroute_gemini_voices_male": NINEROUTE_GEMINI_VOICES_MALE,
        "nineroute_gemini_voices_female": NINEROUTE_GEMINI_VOICES_FEMALE,
        "gemini_prebuilt_30": ref.get("voices", {}).get("gemini_prebuilt_30", []),
        "casting_guide_by_genre": ref.get("casting_guide_by_genre", {}),
    }
    if model in ("all", "gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"):
        payload["gemini_38_voices"] = ref.get("voices", {}).get("recommended_featured", [])
        payload["total_catalog"] = ref.get("voices", {}).get("total_catalog", "2,000+ suara")
        payload["styles"] = ref.get("styles", {})
        payload["expression_tags"] = ref.get("expression_tags", [])
    if model in ("all", "gemini-2.5-flash-preview-tts") or model.startswith("9route/"):
        payload["gemini_25_prebuilt_voices"] = ref.get("voices", {}).get(
            "standard_gemini_prebuilt", NINEROUTE_GEMINI_VOICES_MALE + NINEROUTE_GEMINI_VOICES_FEMALE
        )
    return json.dumps(payload, ensure_ascii=False, indent=2)


@mcp.tool()
async def tts_list_profiles() -> str:
    """
    List configured local Google AI Studio Chrome profiles, active profile,
    last known status, and manual login helper path.
    """
    cfg = _load_profiles_cfg()
    pdir = DEFAULT_TTS_DIR / "profiles"
    items = []
    for name in cfg["profiles"]:
        pinfo = cfg["profiles_info"].get(name, {})
        items.append(
            {
                "name": name,
                "active": name == cfg["active_profile"],
                "exists": (pdir / name).is_dir(),
                "status": pinfo.get("status", "ready"),
                "last_used": pinfo.get("last_used"),
                "note": pinfo.get("note", ""),
                "last_note": pinfo.get("last_note", ""),
            }
        )
    return json.dumps(
        {
            "tts_project_dir": str(DEFAULT_TTS_DIR),
            "active_profile": cfg["active_profile"],
            "total_profiles": len(items),
            "profiles": items,
            "manual_login_script": str(DEFAULT_TTS_DIR / "start_gui_login.sh"),
            "add_profile_script": str(DEFAULT_TTS_DIR / "tambah_profil.sh"),
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
async def tts_set_active_profile(profile_name: str) -> str:
    """
    Set the preferred active Google AI Studio profile in profiles.json.

    Args:
        profile_name: Name of an existing profile (e.g. "akun1", "akun2").
    """
    cfg = _load_profiles_cfg()
    if profile_name not in cfg["profiles"]:
        return json.dumps(
            {
                "ok": False,
                "error": f"Profil '{profile_name}' tidak ditemukan.",
                "available_profiles": cfg["profiles"],
            },
            ensure_ascii=False,
            indent=2,
        )
    cfg["active_profile"] = profile_name
    (DEFAULT_TTS_DIR / "profiles.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return json.dumps(
        {"ok": True, "active_profile": profile_name, "profiles": cfg["profiles"]},
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
async def tts_login_account(
    account: str = "",
    email: str = "",
    password: str = "",
    totp_secret: str = "",
    profile_name: str = "",
) -> str:
    """
    Sign in a Google account to Google AI Studio TTS and save its persistent Chrome profile.
    Accepts either a single credential string in `account` ("email|password|2fa_secret",
    "email:password:2fa_secret", or "email----password----2fa_secret") OR separate `email`,
    `password`, and `totp_secret` arguments.
    Does not solve or bypass CAPTCHAs: if Google prompts for a CAPTCHA or additional phone/QR
    verification, stops immediately and reports the block so the user can sign in manually.

    Args:
        account: Combined credential string ("email|password|2fa_secret" or "email:password:2fa_secret").
        email: Google email (alternative to `account`).
        password: Account password (alternative to `account`).
        totp_secret: Base32 Google Authenticator 2FA secret (optional if 2FA disabled).
        profile_name: Target Chrome profile folder name (defaults to email username or matching existing profile).
    """
    eff_email = (email or "").strip()
    eff_password = (password or "").strip()
    eff_totp = (totp_secret or "").strip()

    if account and not eff_email:
        s = account.strip().strip('"').strip("'")
        if "|" in s:
            parts = [p.strip() for p in s.split("|")]
        elif "----" in s:
            parts = [p.strip() for p in s.split("----")]
        elif ":" in s:
            parts = [p.strip() for p in s.split(":", 2)]
        else:
            parts = [s]
        eff_email = parts[0] if len(parts) > 0 else ""
        eff_password = parts[1] if len(parts) > 1 else ""
        eff_totp = parts[2] if len(parts) > 2 else ""

    if not eff_email or not eff_password:
        return json.dumps(
            {
                "ok": False,
                "status": "invalid_input",
                "error": "Berikan `account` ('email|password|2fa_secret' atau 'email:password:2fa_secret') atau `email` & `password`.",
            },
            ensure_ascii=False,
            indent=2,
        )

    res = await _run_worker(
        {
            "email": eff_email,
            "password": eff_password,
            "totp_secret": eff_totp,
            "profile_name": profile_name,
            "use_vnc": True,
        },
        timeout_sec=180,
        mode="login",
        use_vnc=True,
    )
    return json.dumps(res, ensure_ascii=False, indent=2)


@mcp.tool()
async def tts_check_profiles(profile_name: str = "") -> str:
    """
    Verify live whether one or all AI Studio TTS Chrome profiles are still actively logged in
    by opening https://aistudio.google.com/generate-speech?model=gemini-3.8-flash-tts.
    Updates each profile's status ('ready' or 'needs_login') in profiles.json.

    Args:
        profile_name: Optional single profile to check; leave empty to check all profiles.
    """
    res = await _run_worker(
        {"profile_name": (profile_name or "").strip()},
        timeout_sec=180,
        mode="check",
        use_vnc=False,
    )
    return json.dumps(res, ensure_ascii=False, indent=2)


def _resolve_narrator_cfg() -> Path:
    env_val = (os.environ.get("NARRATOR_VOICE_CONFIG") or "").strip()
    if env_val:
        return Path(env_val).expanduser()
    ext_cfg = Path.home() / "apps/video-remotion-studio/narrator_voice_config.json"
    if ext_cfg.is_file():
        return ext_cfg
    local_cfg = HERE / "narrator_voice_config.json"
    if local_cfg.is_file():
        return local_cfg
    return HERE / "narrator_voice_config.example.json"


NARRATOR_CONFIG_PATH = _resolve_narrator_cfg()
NARRATION_SPEAKER_RE = re.compile(r"^(narator|narrator|voiceover|vo|pencerita|host\s*\(vo\))$", re.I)


def _load_narrator_voice_cfg() -> dict[str, Any]:
    if not NARRATOR_CONFIG_PATH.is_file():
        return {}
    try:
        d = json.loads(NARRATOR_CONFIG_PATH.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _load_narrator_shortlist(cfg: dict[str, Any] | None = None) -> list[dict[str, str]]:
    if cfg is None:
        cfg = _load_narrator_voice_cfg()
    seen: set[str] = set()
    shortlist: list[dict[str, str]] = []

    def _push(provider: str, voice: str, gender: str = "", label: str = "") -> None:
        p = str(provider or "").strip()
        v = str(voice or "").strip()
        if p not in ("aistudio", "9route") or not v:
            return
        k = f"{p}:{v.lower()}"
        if k in seen:
            return
        seen.add(k)
        shortlist.append({"provider": p, "voice": v, "gender": str(gender or ""), "label": str(label or "")})

    raw_list = cfg.get("narrator_shortlist")
    if isinstance(raw_list, list):
        for item in raw_list:
            if isinstance(item, dict):
                _push(
                    str(item.get("provider") or ""),
                    str(item.get("voice") or ""),
                    str(item.get("gender") or ""),
                    str(item.get("label") or ""),
                )
    else:
        if cfg.get("aistudio_narrator_voice"):
            _push("aistudio", str(cfg["aistudio_narrator_voice"]))
        if cfg.get("nineroute_narrator_voice"):
            _push("9route", str(cfg["nineroute_narrator_voice"]))
    return shortlist


def _auto_select_narrator_voice(style: str = "", model: str = "") -> tuple[str, str, str]:
    """Choose the best-fitting narrator voice automatically from story mood/genre."""
    st = (style or "").lower()
    wants_9route = (model or "").startswith("9route/") or "2.5" in (model or "")
    if any(k in st for k in ("horor", "horror", "misteri", "mystery", "kelam", "dark", "thriller", "suspense")):
        return ("Charon", "Charon", "9route") if wants_9route else ("Fola", "Sulafat", "aistudio")
    if any(k in st for k in ("berita", "news", "investigasi", "dokumenter", "fakta", "sejarah", "history")):
        return ("Rasalgethi", "Rasalgethi", "9route") if wants_9route else ("Brio", "Algieba", "aistudio")
    if any(k in st for k in ("komedi", "comedy", "ceria", "lucu", "dongeng", "anak", "upbeat")):
        return ("Laomedeia", "Laomedeia", "9route") if wants_9route else ("Sola", "Laomedeia", "aistudio")
    if any(k in st for k in ("drama", "haru", "sedih", "refleksi", "keluarga", "inspiratif")):
        return ("Vindemiatrix", "Vindemiatrix", "9route") if wants_9route else ("Lumi", "Vindemiatrix", "aistudio")
    return ("Sulafat", "Sulafat", "9route") if wants_9route else ("Fola", "Sulafat", "aistudio")


def _apply_mandatory_narrator(
    voice: str,
    fallback_voice: str,
    speaker: str = "",
    role: str = "",
    model: str = "",
    style: str = "",
    allow_auto: bool = False,
) -> tuple[str, str, str]:
    is_narrator = role.strip().lower() in ("narrator", "narator", "narrator_auto") or bool(
        NARRATION_SPEAKER_RE.match((speaker or "").strip())
    )
    if not is_narrator:
        return voice, fallback_voice, ""

    req = (voice or "").strip().lower()
    cfg = _load_narrator_voice_cfg()
    cfg_is_auto = str(cfg.get("narrator_voice_mode") or "").strip().lower() == "auto"

    # Explicit "auto" narrator: let AI/style pick the best voice for the story without forcing shortlist[0]
    if req in ("auto", "otomatis", "ai") or role.strip().lower() == "narrator_auto":
        return _auto_select_narrator_voice(style=style, model=model)
    if (allow_auto or cfg_is_auto) and req:
        fb = fallback_voice or VOICE_MAP_AISTUDIO_TO_9ROUTE.get(voice.strip(), "")
        prov = "9route" if ((model or "").startswith("9route/") or "2.5" in (model or "")) else "aistudio"
        return voice.strip(), fb, prov
    if cfg_is_auto and not req:
        return _auto_select_narrator_voice(style=style, model=model)

    shortlist = _load_narrator_shortlist(cfg)
    if not shortlist:
        return voice, fallback_voice, ""

    by_name = {item["voice"].lower(): item for item in shortlist}
    ai_list = [item for item in shortlist if item["provider"] == "aistudio"]
    nr_list = [item for item in shortlist if item["provider"] == "9route"]

    wants_9route = (model or "").startswith("9route/") or "2.5" in (model or "")
    if req in by_name:
        chosen = by_name[req]
        if chosen["provider"] == "9route":
            if wants_9route:
                return chosen["voice"], chosen["voice"], "9route"
            # AI Studio is primary: map the requested 30-prebuilt voice to AI Studio 3.8 and keep it as 9route backup
            ai_voice = _VOICE_30_TO_38_LOWER.get(chosen["voice"].lower()) or (
                ai_list[0]["voice"] if ai_list else "Fola"
            )
            return ai_voice, (fallback_voice or chosen["voice"]), "aistudio"
        fb = fallback_voice or (nr_list[0]["voice"] if nr_list else VOICE_MAP_AISTUDIO_TO_9ROUTE.get(chosen["voice"], ""))
        return chosen["voice"], fb, "aistudio"

    if wants_9route and nr_list:
        chosen = nr_list[0]
        return chosen["voice"], chosen["voice"], "9route"
    chosen = ai_list[0] if ai_list else shortlist[0]
    if chosen["provider"] == "9route":
        if wants_9route:
            return chosen["voice"], chosen["voice"], "9route"
        ai_voice = _VOICE_30_TO_38_LOWER.get(chosen["voice"].lower(), "Fola")
        return ai_voice, (fallback_voice or chosen["voice"]), "aistudio"
    fb = fallback_voice or (nr_list[0]["voice"] if nr_list else VOICE_MAP_AISTUDIO_TO_9ROUTE.get(chosen["voice"], ""))
    return chosen["voice"], fb, "aistudio"


@mcp.tool()
async def tts_generate(
    text: str,
    voice: str = "Sulafat",
    style: str = "",
    model: str = "gemini-3.8-flash-tts",
    output_path: str = "",
    profile: str = "",
    fallback_voice: str = "",
    fallback_to_9route: bool = True,
    fallback_to_25: bool = True,
    fallback_to_natural_hd: bool = False,
    strict_model: bool = False,
    temperature: float = 0.18,
    allow_auto_narrator: bool = False,
    hard_refresh: bool = True,
) -> str:
    """
    Generate a single speech WAV audio file using Google AI Studio TTS (with 9route Gemini TTS fallback; Edge TTS is strictly disabled).
    Automatically rotates across available logged-in Chrome profiles if one hits rate limits.

    IMPORTANT CASTING RULE: Pick `voice` and `style` dynamically to fit the current story, reel genre,
    character age, role, and mood across ALL 13 AI Studio featured voices (Fola, Koda, Kira, Brio, Lumi,
    Bodi, Sola, Nika, Tavi, Ludo, Mako, Jori, Rami) AND all 30 Gemini prebuilt voices (Zephyr, Puck,
    Charon, Kore, Fenrir, Leda, Orus, Aoede, Enceladus, Algenib, Rasalgethi, Sadaltager, Sulafat,
    Vindemiatrix, Gacrux, Pulcherrima, Achernar, etc. — call `tts_list_voices()`). NEVER repeat the same
    voice/trio across unrelated stories or reels.

    Args:
        text: Text to speak. Supports AI Studio expression tags like <gasp>, <laugh>, <sigh>, <chuckle>.
        voice: Voice name from the 43+ AI Studio & Gemini roster (or any name in the 2,000+ AI Studio catalog).
        style: Style preset ("Friendly", "Whisper", "Narration", "Promote") or custom acting prompt matching the scene.
        model: "gemini-3.8-flash-tts" (default), "gemini-3.8-flash-lite-tts", "9route/gemini-3.1-flash-tts-preview", "9route/gemini-2.5-flash-preview-tts", or "9route/gemini-2.5-pro-preview-tts".
        output_path: Optional absolute output .wav file path. Defaults to aistudio_tts_project/outputs/tts_<timestamp>.wav.
        profile: Optional specific Chrome profile name to try first.
        fallback_voice: Optional explicit 30-voice Gemini name to use if falling back to 9route (otherwise auto-selected by voice+style).
        fallback_to_25: If True, also tries gemini-2.5-flash-preview-tts via Chrome web if needed.
        strict_model: If True, locks strictly to `model` without falling back (ensures multi-part series model consistency).
        temperature: Speech prosody variance (default 0.4 for consistent voice identity across scenes/parts).
    """
    text = (text or "").strip()
    if not text:
        return json.dumps({"ok": False, "error": "Parameter 'text' tidak boleh kosong."}, ensure_ascii=False)
    if any(k in (model or "").lower() for k in ("natural-multilingual-hd", "natural_multilingual_hd", "edge")):
        return json.dumps(
            {
                "ok": False,
                "error": "Edge TTS / natural-multilingual-hd DILARANG dan sudah dinonaktifkan. Gunakan model 'gemini-3.8-flash-tts' (AI Studio) atau '9route/gemini-3.1-flash-tts-preview'.",
            },
            ensure_ascii=False,
        )

    is_nar = bool(re.search(r"\b(narration|narrator|narator|pencerita|storyteller|voiceover)\b", style or "", re.I))
    if is_nar or (voice or "").strip().lower() in ("auto", "otomatis", "ai"):
        voice, fallback_voice, _pref_prov = _apply_mandatory_narrator(
            voice, fallback_voice, role="narrator", model=model, style=style, allow_auto=allow_auto_narrator
        )

    if output_path:
        out_wav = _to_host_path(output_path, is_dir=False)
        if out_wav.suffix.lower() != ".wav":
            out_wav = out_wav.with_suffix(".wav")
    else:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base_out = DEFAULT_BRIDGE_OUT_DIR if DEFAULT_BRIDGE_OUT_DIR is not None else (DEFAULT_TTS_DIR / "outputs")
        out_wav = base_out / f"tts_{_safe_slug(voice)}_{ts}.wav"
    try:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        if DEFAULT_BRIDGE_OUT_DIR is not None:
            DEFAULT_BRIDGE_OUT_DIR.mkdir(parents=True, exist_ok=True)
            out_wav = DEFAULT_BRIDGE_OUT_DIR / out_wav.name
        else:
            raise
    # Remove pre-existing target so single-clip generation always produces fresh audio
    if out_wav.exists():
        out_wav.unlink()

    res = await _run_worker(
        {
            "model": model,
            "profile": profile,
            "cooldown_sec": 0.0,
            "fallback_to_9route": fallback_to_9route,
            "fallback_to_25": fallback_to_25,
            "fallback_to_natural_hd": False,
            "strict_model": strict_model,
            "lock_model_across_batch": True,
            "temperature": temperature,
            "hard_refresh": True if hard_refresh else True,
            "items": [{
                "text": text,
                "voice": voice,
                "style": style,
                "fallback_voice": fallback_voice,
                "is_narrator": is_nar,
                "out_wav": str(out_wav),
            }],
        },
        timeout_sec=300,
    )
    if not res.get("ok"):
        return json.dumps(res, ensure_ascii=False, indent=2)

    item = res["results"][0]
    return json.dumps(
        {
            "ok": True,
            "audio_path": _to_client_path(item["audio_path"]),
            "duration_sec": item["duration_sec"],
            "size_bytes": item["size_bytes"],
            "model_used": item["model_used"],
            "voice_used": item.get("voice_used", voice),
            "profile_used": item["profile_used"],
            "account_errors": res.get("errors", []),
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
async def tts_generate_dialogue(
    lines: list[dict[str, Any]],
    out_dir: str,
    prefix: str = "voiceover",
    model: str = "gemini-3.8-flash-tts",
    align_captions: bool = True,
    fps: int = 30,
    lang: str = "id",
    max_words: int = 4,
    force: bool = False,
    profile: str = "",
    fallback_to_9route: bool = True,
    fallback_to_25: bool = True,
    fallback_to_natural_hd: bool = False,
    strict_model: bool = False,
    temperature: float = 0.18,
    max_items_per_profile: int = 20,
    allow_auto_narrator: bool = False,
    hard_refresh: bool = True,
) -> str:
    """
    Generate a multi-speaker dialogue WAV + timeline JSON + optional Whisper word-level captions JSON.
    Uses Google AI Studio TTS (gemini-3.8-flash-tts) with 9route Gemini TTS fallback only (Edge TTS is strictly disabled).
    Reuses one Chrome session per profile across lines, caches generated line clips, stitches with
    -15 LUFS loudness normalization and character FX (audio_studio.py), and aligns word timestamps
    via offline faster-whisper-base (align_captions.py).

    IMPORTANT CASTING RULE: Choose fresh `voice` + `style` values per character that genuinely fit
    the story/reel genre, age, personality, and scene emotion using ALL 43+ voices (13 AI Studio featured
    + 30 Gemini prebuilt voices like Zephyr, Charon, Fenrir, Enceladus, Algenib, Rasalgethi, Sulafat,
    Vindemiatrix, Gacrux, Pulcherrima, etc. — inspect via `tts_list_voices()`). NEVER default to the same
    repetitive cast across different stories; lock the chosen cast only across Parts 1..N of the SAME series.

    Args:
        lines: List of dialogue objects: [{"speaker": "Narrator", "voice": "Sulafat", "fallback_voice": "", "text": "...", "style": "Warm storytelling, clear Indonesian", "fx": "none", "pauseAfter": 0.3}].
        out_dir: Absolute output directory (e.g. project public/ folder).
        prefix: Output filename prefix (produces <prefix>.wav, <prefix>_dialogue.json, <prefix>_captions.json).
        model: "gemini-3.8-flash-tts" (default), "gemini-3.8-flash-lite-tts", "9route/gemini-3.1-flash-tts-preview", "9route/gemini-2.5-flash-preview-tts", or "9route/gemini-2.5-pro-preview-tts".
        align_captions: Run offline Whisper word-level caption alignment after stitching (default True).
        fps: Target video FPS for timeline/caption frame numbers (default 30).
        lang: Whisper language code (default "id").
        max_words: Max words per subtitle chunk (default 4).
        force: If True, regenerate all line WAVs even if cached.
        profile: Optional starting profile name.
        fallback_to_25: Also try gemini-2.5-flash-preview-tts via Chrome web if needed.
        strict_model: If True, locks strictly to `model` without falling back (set True for Part 2..N using Part 1's model_used).
        temperature: Speech prosody variance (default 0.4 for voice consistency across parts).
    """
    if not lines:
        return json.dumps({"ok": False, "error": "Parameter 'lines' tidak boleh kosong."}, ensure_ascii=False)
    if any(k in (model or "").lower() for k in ("natural-multilingual-hd", "natural_multilingual_hd", "edge")):
        return json.dumps(
            {
                "ok": False,
                "error": "Edge TTS / natural-multilingual-hd DILARANG dan sudah dinonaktifkan. Gunakan model 'gemini-3.8-flash-tts' (AI Studio) atau '9route/gemini-3.1-flash-tts-preview'.",
            },
            ensure_ascii=False,
        )

    out_path = _to_host_path(out_dir, is_dir=True)
    try:
        out_path.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        if DEFAULT_BRIDGE_OUT_DIR is not None:
            ts_fb = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = DEFAULT_BRIDGE_OUT_DIR / f"{_safe_slug(prefix, 'dialogue')}_{ts_fb}"
            out_path.mkdir(parents=True, exist_ok=True)
        else:
            raise
    safe_prefix = _safe_slug(prefix, "voiceover")
    raw_dir = out_path / f"_{safe_prefix}_lines"
    raw_dir.mkdir(parents=True, exist_ok=True)

    worker_items = []
    manifest = []
    # Lock consistent voice + base style per speaker across all lines in this video
    locked_speaker_voice: dict[str, tuple[str, str]] = {}
    locked_speaker_style: dict[str, str] = {}
    for i, line in enumerate(lines):
        txt = str(line.get("text", "")).strip()
        if not txt:
            continue
        clip_wav = raw_dir / f"line_{i:03d}.wav"
        if force and clip_wav.exists():
            clip_wav.unlink()
        chosen_voice = str(line.get("voice") or "auto")
        chosen_fb = str(line.get("fallback_voice") or line.get("voice_9route") or "").strip()
        spk_name = str(line.get("speaker", "Narrator")).strip() or "Narrator"
        spk_key = spk_name.lower()
        line_role = str(line.get("role", ""))
        raw_style = str(line.get("style", "") or "").strip()
        raw_fx = str(line.get("fx", "none") or "none").strip().lower()
        is_standup_line = (
            bool(line.get("is_standup"))
            or raw_fx in ("standup", "standup_mic", "standup_stage")
            or line_role.strip().lower() in ("standup", "stand-up", "comic", "komika")
            or bool(re.search(r"\b(stand-?up|komika|comedy\s*club|act-?out)\b", raw_style, re.I))
        )
        is_nar_line = (not is_standup_line) and (
            line_role.strip().lower() in ("narrator", "narator", "narrator_auto")
            or bool(NARRATION_SPEAKER_RE.match(spk_name))
        )
        chosen_voice, chosen_fb, _pref_prov = _apply_mandatory_narrator(
            chosen_voice,
            chosen_fb,
            speaker=spk_name,
            role=line_role,
            model=model,
            style=raw_style,
            allow_auto=allow_auto_narrator,
        )
        if chosen_voice.strip().lower() in ("auto", "otomatis", "ai"):
            chosen_voice = "Puck" if is_standup_line else ("Fola" if is_nar_line else "Koda")

        # Enforce 1 speaker = 1 voice across every line in the video
        if spk_key in locked_speaker_voice:
            chosen_voice, chosen_fb = locked_speaker_voice[spk_key]
        else:
            locked_speaker_voice[spk_key] = (chosen_voice, chosen_fb)

        # Stand-Up Comedy allows per-beat comedic acting / act-out style shifts while keeping the same voice!
        if is_standup_line:
            eff_style = raw_style or locked_speaker_style.get(spk_key, "Live Indonesian stand-up comedy stage delivery")
            if raw_style and spk_key not in locked_speaker_style:
                locked_speaker_style[spk_key] = raw_style
        elif spk_key in locked_speaker_style:
            eff_style = locked_speaker_style[spk_key]
        else:
            eff_style = raw_style
            if eff_style:
                locked_speaker_style[spk_key] = eff_style

        # Automatically differentiate Stand-Up live club mic vs Narrator studio voice vs In-Scene room audio
        if is_standup_line and raw_fx in ("", "none", "default", "narrator", "standup", "standup_mic", "standup_stage"):
            eff_fx = "standup_mic"
        elif raw_fx in ("", "none", "default"):
            eff_fx = "narrator" if is_nar_line else "in_scene"
        else:
            eff_fx = raw_fx

        default_pause = 0.45 if is_standup_line else (0.48 if is_nar_line else 0.22)
        worker_items.append(
            {
                "speaker": spk_name,
                "is_narrator": is_nar_line,
                "is_standup": is_standup_line,
                "fx": eff_fx,
                "text": txt,
                "voice": chosen_voice,
                "fallback_voice": chosen_fb,
                "style": eff_style,
                "out_wav": str(clip_wav),
            }
        )
        manifest.append(
            {
                "speaker": spk_name,
                "is_narrator": is_nar_line,
                "is_standup": is_standup_line,
                "voice": chosen_voice,
                "text": txt,
                "fx": eff_fx,
                "pauseAfter": float(line.get("pauseAfter", default_pause)),
                "speed": float(line.get("speed", 1.0)),
                "wav": str(clip_wav),
            }
        )

    if not worker_items:
        return json.dumps({"ok": False, "error": "Tidak ada baris dialog dengan teks valid."}, ensure_ascii=False)

    res = await _run_worker(
        {
            "model": model,
            "profile": profile,
            "cooldown_sec": 3.0,
            "fallback_to_9route": fallback_to_9route,
            "fallback_to_25": fallback_to_25,
            "fallback_to_natural_hd": False,
            "strict_model": strict_model,
            "lock_model_across_batch": True,
            "temperature": temperature,
            "max_items_per_profile": max_items_per_profile,
            "hard_refresh": True,
            "items": worker_items,
        },
        timeout_sec=min(660, max(300, len(worker_items) * 55)),
    )
    if not res.get("ok"):
        return json.dumps(res, ensure_ascii=False, indent=2)

    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    master_wav = out_path / f"{safe_prefix}.wav"
    timeline_json = out_path / f"{safe_prefix}_dialogue.json"
    captions_json = out_path / f"{safe_prefix}_captions.json"

    rc, out_s, err_s = await _run_subprocess(
        [
            str(STUDIO_PY),
            str(STUDIO_SCRIPTS / "audio_studio.py"),
            "concat-dialog",
            "--manifest",
            str(manifest_path),
            "--out-wav",
            str(master_wav),
            "--out-timeline",
            str(timeline_json),
            "--fps",
            str(fps),
        ],
        timeout_sec=180,
    )
    if rc != 0:
        return json.dumps(
            {"ok": False, "error": "audio_studio.py concat-dialog gagal", "stdout": out_s[-600:], "stderr": err_s[-600:]},
            ensure_ascii=False,
            indent=2,
        )

    captions_out = None
    if align_captions:
        full_prompt = " ".join(x["text"] for x in manifest)
        rc2, out_s2, err_s2 = await _run_subprocess(
            [
                str(STUDIO_PY),
                str(STUDIO_SCRIPTS / "align_captions.py"),
                "--audio",
                str(master_wav),
                "--out",
                str(captions_json),
                "--fps",
                str(fps),
                "--lang",
                lang,
                "--max-words",
                str(max_words),
                "--prompt",
                full_prompt,
                "--dialogue-json",
                str(timeline_json),
            ],
            timeout_sec=240,
        )
        if rc2 != 0:
            return json.dumps(
                {
                    "ok": False,
                    "error": "align_captions.py gagal",
                    "master_wav": str(master_wav),
                    "timeline_json": str(timeline_json),
                    "stderr": err_s2[-600:],
                },
                ensure_ascii=False,
                indent=2,
            )
        captions_out = str(captions_json)

    total_duration = 0.0
    if timeline_json.is_file():
        try:
            tl = json.loads(timeline_json.read_text(encoding="utf-8"))
            total_duration = float(tl.get("totalDurationSec", 0.0))
        except Exception:
            pass

    model_used = res.get("model_used") or (
        res.get("results", [{}])[0].get("model_used", model) if res.get("results") else model
    )

    return json.dumps(
        {
            "ok": True,
            "master_wav": _to_client_path(master_wav),
            "timeline_json": _to_client_path(timeline_json),
            "captions_json": _to_client_path(captions_out),
            "duration_sec": round(total_duration, 3),
            "line_count": len(manifest),
            "model_used": model_used,
            "profiles_used": res.get("profiles_used", []),
            "profile_distribution": res.get("profile_distribution", {}),
            "account_errors": res.get("errors", []),
        },
        ensure_ascii=False,
        indent=2,
    )


def main() -> None:
    global DEFAULT_BRIDGE_OUT_DIR
    ap = argparse.ArgumentParser(description="AI Studio & 9route Gemini TTS MCP Server")
    ap.add_argument("--transport", choices=("stdio", "streamable-http", "sse"), default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8789)
    ap.add_argument(
        "--path-map",
        action="append",
        default=[],
        help="Optional container=host path prefix mapping (e.g. /a0/usr=/path/to/agent-zero/usr)",
    )
    ap.add_argument(
        "--default-out-dir",
        default="",
        help="Default host output directory when running in HTTP/SSE bridge mode",
    )
    args, _ = ap.parse_known_args()

    PATH_MAPS.clear()
    for pm in args.path_map:
        if "=" in pm:
            c_pref, h_pref = pm.split("=", 1)
            if c_pref.strip() and h_pref.strip():
                PATH_MAPS.append((c_pref.strip(), h_pref.strip()))
    if args.default_out_dir:
        DEFAULT_BRIDGE_OUT_DIR = Path(args.default_out_dir).expanduser().resolve()
        DEFAULT_BRIDGE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        mcp.settings.stateless_http = True
        mcp.settings.transport_security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[
                "127.0.0.1:*",
                "localhost:*",
                "172.17.0.1:*",
                "host.docker.internal:*",
                f"{args.host}:{args.port}",
                args.host,
            ],
            allowed_origins=[
                "http://127.0.0.1:*",
                "http://localhost:*",
                "http://172.17.0.1:*",
                "http://host.docker.internal:*",
            ],
        )
        mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
