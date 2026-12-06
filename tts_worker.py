#!/usr/bin/env python3
"""
Isolated AI Studio TTS Playwright worker invoked by aistudio-tts MCP server.
- Uses existing user-logged-in Chrome profiles from aistudio_tts_project/profiles/.
- No automated login or CAPTCHA bypassing: if a profile requires sign-in, marks it
  'needs_login' and rotates to the next ready profile.
- Uses an ephemeral localhost CDP port and fcntl file lock to avoid collisions.
- Writes progress logs to stderr and a single JSON result object to stdout.
"""
from __future__ import annotations

import argparse
import atexit
import base64
import datetime
import fcntl
import hashlib
import hmac
import json
import math
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import unicodedata
import wave
from array import array
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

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
LOCK_FILE = Path("/tmp/aistudio_tts_mcp.lock")
META_LOCK_FILE = Path("/tmp/aistudio_tts_profiles_meta.lock")
_PORT_ALLOC_LOCK = threading.Lock()
_IN_PROC_PROFILE_LOCK = threading.Lock()
_IN_PROC_ACTIVE_PROFILES: set[str] = set()
_TRACKED_CHROME_LOCK = threading.Lock()
_TRACKED_CHROME_PROCS: list[tuple[Any, Path | None]] = []


def _cleanup_tracked_chromes() -> None:
    with _TRACKED_CHROME_LOCK:
        tracked = list(_TRACKED_CHROME_PROCS)
        _TRACKED_CHROME_PROCS.clear()
    for chrome_proc, pdir in tracked:
        try:
            _close_chrome_gracefully(None, chrome_proc, pdir)
        except Exception:
            pass


def _handle_term_signal(signum: int, _frame: Any) -> None:
    _cleanup_tracked_chromes()
    raise SystemExit(128 + signum)


atexit.register(_cleanup_tracked_chromes)
try:
    signal.signal(signal.SIGTERM, _handle_term_signal)
    signal.signal(signal.SIGINT, _handle_term_signal)
except Exception:
    pass
URL_TMPL = "https://aistudio.google.com/generate-speech?model={model}"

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

PRESET_STYLES = {"Friendly", "Whisper", "Narration", "Promote"}

NATURAL_HD_MODEL = "natural-multilingual-hd"
NINEROUTE_TTS_31 = "9route/gemini-3.1-flash-tts-preview"
NINEROUTE_TTS_25 = "9route/gemini-2.5-flash-preview-tts"
NINEROUTE_TTS_PRO = "9route/gemini-2.5-pro-preview-tts"
NINEROUTE_TTS_MODELS = {NINEROUTE_TTS_31, NINEROUTE_TTS_25, NINEROUTE_TTS_PRO}

NINEROUTE_GEMINI_VOICES_MALE = (
    "Puck", "Charon", "Fenrir", "Orus", "Enceladus", "Iapetus", "Umbriel", "Algieba",
    "Algenib", "Rasalgethi", "Alnilam", "Schedar", "Achird", "Zubenelgenubi",
    "Sadachbia", "Sadaltager",
)
NINEROUTE_GEMINI_VOICES_FEMALE = (
    "Zephyr", "Kore", "Leda", "Aoede", "Callirrhoe", "Autonoe", "Despina", "Erinome",
    "Laomedeia", "Achernar", "Gacrux", "Pulcherrima", "Vindemiatrix", "Sulafat",
)
NINEROUTE_CANONICAL_VOICES = {
    v.lower(): v for v in (*NINEROUTE_GEMINI_VOICES_MALE, *NINEROUTE_GEMINI_VOICES_FEMALE)
}

# Maps 13 AI Studio voices -> distinct 9route Gemini prebuilt voices (strict 1-to-1 lock for consistency)
VOICE_MAP_9ROUTE_GEMINI: dict[str, str] = {
    "Brio": "Algieba",
    "Tavi": "Enceladus",
    "Ludo": "Alnilam",
    "Koda": "Orus",
    "Bodi": "Charon",
    "Mako": "Sadachbia",
    "Jori": "Achird",
    "Rami": "Rasalgethi",
    "Fola": "Sulafat",
    "Kira": "Erinome",
    "Lumi": "Vindemiatrix",
    "Sola": "Laomedeia",
    "Nika": "Zephyr",
}

# Maps 30 Gemini prebuilt voices -> valid 13 AI Studio 3.8 featured voices (same gender & close timbre)
# Prevents voice-picker failure / random default voice when 2.5/3.1 voice names (e.g. Gacrux) are passed to gemini-3.8-flash-tts
VOICE_MAP_30_TO_38: dict[str, str] = {
    # Male 16 -> 8 Male AI Studio 3.8 voices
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
    # Female 14 -> 5 Female AI Studio 3.8 voices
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


def _resolve_9route_voice(voice: str, style: str = "", fallback_voice: str = "") -> str:
    """
    Strictly 1-to-1 deterministic voice mapping into the 30-voice Gemini TTS roster.
    NEVER swaps a speaker's voice based on per-line style keywords (prevents mid-video voice changes!).
    """
    fb = (fallback_voice or "").strip()
    if fb and fb.lower() in NINEROUTE_CANONICAL_VOICES:
        return NINEROUTE_CANONICAL_VOICES[fb.lower()]

    raw_v = (voice or "").strip()
    if raw_v and raw_v.lower() in NINEROUTE_CANONICAL_VOICES:
        return NINEROUTE_CANONICAL_VOICES[raw_v.lower()]

    male_lower = {v.lower(): v for v in MALE_VOICES}
    female_lower = {v.lower(): v for v in FEMALE_VOICES}
    if raw_v.lower() in male_lower:
        raw_canon = male_lower[raw_v.lower()]
        return VOICE_MAP_9ROUTE_GEMINI.get(raw_canon, "Orus")
    if raw_v.lower() in female_lower:
        raw_canon = female_lower[raw_v.lower()]
        return VOICE_MAP_9ROUTE_GEMINI.get(raw_canon, "Sulafat")
    return "Sulafat"

# Maps Gemini 3.8 + all 30 9route Gemini voices -> Agent Zero "Natural Indonesian TTS" Multilingual HD voices
# Rates calibrated to relaxed, natural Indonesian storytelling pace (-6%..-3%, never rushed)
VOICE_MAP_NATURAL_HD: dict[str, tuple[str, str, str]] = {
    # 13 AI Studio 3.8 featured voices
    "Fola": ("en-US-EmmaMultilingualNeural", "-5%", "+0Hz"),
    "Nika": ("en-US-AvaMultilingualNeural", "-5%", "+0Hz"),
    "Lumi": ("en-US-EmmaMultilingualNeural", "-6%", "-2Hz"),
    "Kira": ("en-US-AvaMultilingualNeural", "-4%", "-1Hz"),
    "Sola": ("fr-FR-VivienneMultilingualNeural", "-4%", "+3Hz"),
    "Brio": ("en-US-BrianMultilingualNeural", "-6%", "-2Hz"),
    "Tavi": ("en-US-AndrewMultilingualNeural", "-5%", "-1Hz"),
    "Ludo": ("en-AU-WilliamMultilingualNeural", "-5%", "-3Hz"),
    "Koda": ("en-US-AndrewMultilingualNeural", "-4%", "+0Hz"),
    "Bodi": ("en-US-BrianMultilingualNeural", "-7%", "-4Hz"),
    "Mako": ("en-AU-WilliamMultilingualNeural", "-3%", "+1Hz"),
    "Jori": ("en-US-BrianMultilingualNeural", "-5%", "+0Hz"),
    "Rami": ("en-US-AndrewMultilingualNeural", "-6%", "-3Hz"),
    # 16 Male 9route Gemini prebuilt voices
    "Puck": ("en-US-AndrewMultilingualNeural", "-4%", "+0Hz"),
    "Charon": ("en-US-BrianMultilingualNeural", "-7%", "-4Hz"),
    "Fenrir": ("en-AU-WilliamMultilingualNeural", "-5%", "-3Hz"),
    "Orus": ("en-US-BrianMultilingualNeural", "-6%", "-2Hz"),
    "Enceladus": ("en-AU-WilliamMultilingualNeural", "-3%", "+1Hz"),
    "Iapetus": ("en-US-BrianMultilingualNeural", "-6%", "-3Hz"),
    "Umbriel": ("en-US-AndrewMultilingualNeural", "-5%", "+0Hz"),
    "Algieba": ("en-US-BrianMultilingualNeural", "-6%", "-2Hz"),
    "Algenib": ("en-US-AndrewMultilingualNeural", "-4%", "+0Hz"),
    "Rasalgethi": ("en-US-AndrewMultilingualNeural", "-6%", "-3Hz"),
    "Alnilam": ("en-AU-WilliamMultilingualNeural", "-5%", "-1Hz"),
    "Schedar": ("en-US-BrianMultilingualNeural", "-6%", "+0Hz"),
    "Achird": ("en-US-AndrewMultilingualNeural", "-4%", "+1Hz"),
    "Zubenelgenubi": ("en-US-BrianMultilingualNeural", "-6%", "-2Hz"),
    "Sadachbia": ("en-US-AndrewMultilingualNeural", "-5%", "-1Hz"),
    "Sadaltager": ("en-AU-WilliamMultilingualNeural", "-6%", "-2Hz"),
    # 14 Female 9route Gemini prebuilt voices
    "Zephyr": ("en-US-EmmaMultilingualNeural", "-5%", "-1Hz"),
    "Kore": ("en-US-AvaMultilingualNeural", "-5%", "+0Hz"),
    "Leda": ("fr-FR-VivienneMultilingualNeural", "-4%", "+2Hz"),
    "Aoede": ("en-US-EmmaMultilingualNeural", "-5%", "+0Hz"),
    "Callirrhoe": ("en-US-AvaMultilingualNeural", "-5%", "+0Hz"),
    "Autonoe": ("en-US-EmmaMultilingualNeural", "-6%", "-1Hz"),
    "Despina": ("en-US-AvaMultilingualNeural", "-4%", "+1Hz"),
    "Erinome": ("en-US-EmmaMultilingualNeural", "-5%", "+0Hz"),
    "Laomedeia": ("fr-FR-VivienneMultilingualNeural", "-4%", "+2Hz"),
    "Achernar": ("en-US-EmmaMultilingualNeural", "-4%", "+1Hz"),
    "Gacrux": ("en-US-AvaMultilingualNeural", "-6%", "-1Hz"),
    "Pulcherrima": ("fr-FR-VivienneMultilingualNeural", "-5%", "+1Hz"),
    "Vindemiatrix": ("en-US-EmmaMultilingualNeural", "-6%", "-2Hz"),
    "Sulafat": ("en-US-AvaMultilingualNeural", "-5%", "+0Hz"),
}

_FAST_STYLE_KWS = ("fast", "cepat", "rushed", "tergesa", "panik", "panic", "rap ", "urgent")
_NARRATOR_SPEAKER_RE = re.compile(r"^(narator|narrator|voiceover|vo|pencerita|host\s*\(vo\))$", re.I)
_STANDUP_HINT_RE = re.compile(r"\b(stand-?up|komika|comedy\s*club|standup_mic|standup_stage|act-?out)\b", re.I)
_GEMINI_KEEP_TAGS = {
    "chuckle", "chuckles", "laugh", "laughs", "laughter", "giggle", "snicker",
    "sigh", "gasp", "pant", "whisper", "short pause", "pause", "long pause",
}


def _is_standup_item(item: dict[str, Any] | None = None, style: str = "", fx: str = "") -> bool:
    if item is not None:
        if item.get("is_standup"):
            return True
        if str(item.get("role") or "").strip().lower() in ("standup", "stand-up", "comic", "komika"):
            return True
        fx = fx or str(item.get("fx") or "")
        style = style or str(item.get("style") or "")
    if fx.strip().lower() in ("standup", "standup_mic", "standup_stage"):
        return True
    return bool(_STANDUP_HINT_RE.search(style or ""))


def _is_narrator_item(item: dict[str, Any] | None = None, speaker: str = "", style: str = "") -> bool:
    if _is_standup_item(item=item, style=style):
        return False
    if item is not None:
        if "is_narrator" in item and item["is_narrator"] is not None:
            return bool(item["is_narrator"])
        if str(item.get("role") or "").strip().lower() in ("narrator", "narator", "narrator_auto"):
            return True
        speaker = speaker or str(item.get("speaker") or "")
        style = style or str(item.get("style") or "")
    if speaker and _NARRATOR_SPEAKER_RE.match(speaker.strip()):
        return True
    if not speaker and re.search(r"\b(narrat|narator|pencerita|storyteller|voiceover)\b", style or "", re.I):
        return True
    return False


def _ensure_natural_pace_style(style: str, is_narrator: bool = True, is_standup: bool = False) -> str:
    """
    Distinct vocal direction for Stand-Up Comedy vs Narration vs In-Scene Dialogue:
    - Stand-Up Comedy: energetic live comedy-club stage delivery into a handheld mic, warm friendly
      Jakarta conversational banter, expressive comedic pitch rises & punchline timing, playful chuckles.
    - Narration: calm, close-mic studio storyteller (~125 WPM), steady vocal timbre.
    - Dialogue: spontaneous everyday Indonesian conversation (~148 WPM), lively natural back-and-forth.
    """
    base = re.sub(r"[\r\n]+", " ", (style or "")).strip()
    low = base.lower()
    if is_standup or _STANDUP_HINT_RE.search(low):
        cue = (
            "live Indonesian stand-up comedy stage delivery into a handheld mic at a packed comedy club, "
            "warm friendly conversational Jakarta banter like joking with close friends, playful grin in the voice, "
            "animated comedic pitch rises and sharp punchline drops, natural micro-pauses and chuckles, "
            "NEVER sound like a dry newsreader or book narrator"
        )
        return f"{base}; {cue}" if base else cue
    if is_narrator:
        if any(k in low for k in ("wpm", "unhurried", "slow pace", "tempo santai", "tempo tenang")):
            return base
        cue = (
            "close-mic studio storyteller narration in clear Indonesian (~125 WPM), "
            "calm steady broadcast vocal timbre, consistent voice identity, brief natural breath pauses"
        )
        return f"{base}, {cue}" if base else cue
    # In-scene conversational dialogue: lively spontaneous speech, never narrator-like
    if any(k in low for k in ("conversational rhythm", "spontaneous", "ngobrol alami")):
        return base
    cue = (
        "natural spontaneous everyday Indonesian conversation talking directly to another person "
        "(dialogue acting, NOT reading narration), lively realistic speech pace (~148 WPM), "
        "keep exact consistent character voice and gender, avoid extreme whispering that alters vocal pitch"
    )
    return f"{base}, {cue}" if base else cue


def _clean_text_for_gemini_tts(text: str) -> str:
    """Clean markdown noise while PRESERVING official Gemini inline vocal tags (<chuckle>, <sigh>, <laugh>, <short pause>)."""
    s = re.sub(r"```[\s\S]*?```", " ", text or "")
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)

    def _keep_or_drop_tag(m: re.Match[str]) -> str:
        inner = m.group(1).strip().lower()
        return f"<{inner}>" if inner in _GEMINI_KEEP_TAGS else " "

    s = re.sub(r"<\s*/?\s*([a-zA-Z0-9_\- ]+)\s*>", _keep_or_drop_tag, s)
    s = re.sub(r"[*_#~|]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _clean_text_for_natural_hd(text: str) -> str:
    # Remove AI Studio inline tags like <gasp>, <sigh>, <whisper> so they aren't spoken literally
    s = re.sub(r"</?[a-zA-Z0-9_\- ]+>", " ", text or "")
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"[*_#~>|]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def synthesize_natural_hd_wav(text: str, voice: str, out_wav: Path) -> tuple[bool, str, str, str]:
    """
    Generate natural Multilingual HD speech (same Neural Multilingual HD engine as Agent Zero's
    Natural Indonesian TTS: Emma HD, Ava HD, Andrew HD, Brian HD, William HD, Vivienne HD),
    converted to 24kHz mono 16-bit PCM WAV.
    """
    import asyncio
    import tempfile

    try:
        import edge_tts
    except Exception as e:
        return False, "natural_hd_missing", f"edge_tts belum terpasang di venv worker: {e}", ""

    cleaned = _clean_text_for_natural_hd(text)
    if not cleaned:
        return False, "empty_text", "Teks kosong setelah pembersihan tag.", ""

    raw_hd_key = NINEROUTE_CANONICAL_VOICES.get((voice or "").strip().lower(), (voice or "").strip())
    hd_voice, rate_str, pitch_str = VOICE_MAP_NATURAL_HD.get(
        raw_hd_key, ("en-US-EmmaMultilingualNeural", "-5%", "+0Hz")
    )

    async def _gen(mp3_file: Path) -> None:
        comm = edge_tts.Communicate(text=cleaned, voice=hd_voice, rate=rate_str, pitch=pitch_str)
        await comm.save(str(mp3_file))

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
        mp3_path = Path(tf.name)
    try:
        asyncio.run(_gen(mp3_path))
        if not mp3_path.exists() or mp3_path.stat().st_size < 500:
            return False, "natural_hd_empty", "Output MP3 Natural HD kosong.", hd_voice
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp3_path), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(out_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if out_wav.exists() and out_wav.stat().st_size > 1000:
            return True, "", "", hd_voice
        return False, "natural_hd_wav_empty", "Konversi WAV Natural HD gagal.", hd_voice
    except Exception as e:
        return False, "natural_hd_error", str(e)[:200], hd_voice
    finally:
        mp3_path.unlink(missing_ok=True)


def _resolve_9route_config() -> tuple[str, str]:
    """Resolve local 9route base URL and API key without ever logging secrets."""
    base_url = os.environ.get("NINEROUTE_BASE_URL", "http://127.0.0.1:20128/v1").strip().rstrip("/")
    api_key = (os.environ.get("NINEROUTE_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not api_key:
        for env_path in (Path(__file__).resolve().parent / ".env", Path.home() / ".hermes" / ".env"):
            if env_path.is_file():
                try:
                    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                        s = line.strip()
                        if s.startswith("NINEROUTE_API_KEY=") or s.startswith("OPENAI_API_KEY="):
                            api_key = s.split("=", 1)[1].strip().strip('"').strip("'")
                            if api_key:
                                break
                except Exception:
                    pass
            if api_key:
                break
    return base_url, api_key


def synthesize_9route_tts_wav(
    text: str,
    voice: str,
    style: str,
    model_tag: str,
    out_wav: Path,
    timeout_sec: int = 60,
    fallback_voice: str = "",
    is_narrator: bool = True,
    is_standup: bool = False,
) -> tuple[bool, str, str, str]:
    """
    Synthesize Indonesian speech via local 9route `/v1/audio/speech` Gemini TTS adapter
    (rotates automatically across active Gemini API accounts inside 9route).
    """
    import tempfile
    import urllib.error
    import urllib.request

    cleaned = _clean_text_for_gemini_tts(text)
    if not cleaned:
        return False, "empty_text", "Teks kosong setelah pembersihan tag.", ""

    gemini_model = model_tag.removeprefix("9route/").strip() or "gemini-3.1-flash-tts-preview"
    mapped_voice = _resolve_9route_voice(voice=voice, style=style, fallback_voice=fallback_voice)
    full_model = f"gemini/{gemini_model}/{mapped_voice}"

    eff_standup = bool(is_standup) or bool(_STANDUP_HINT_RE.search(style or ""))
    style_clean = _ensure_natural_pace_style(style, is_narrator=is_narrator, is_standup=eff_standup)
    if eff_standup:
        prompt_input = (
            "# AUDIO PROFILE: Charismatic young Indonesian stand-up comedian performing live on stage at an intimate Jakarta comedy club.\n"
            "## THE SCENE: Packed brick-wall stand-up comedy club at night, projecting energetically into a handheld stage microphone directly to a live laughing crowd like joking with close friends.\n"
            "### DIRECTOR'S NOTES:\n"
            f"Style: {style_clean}\n\n"
            "#### TRANSCRIPT:\n"
            f"{cleaned}"
        )
    elif style_clean:
        prompt_input = f"Say in Indonesian ({style_clean}): {cleaned}"
    else:
        prompt_input = cleaned

    base_url, api_key = _resolve_9route_config()
    endpoint = f"{base_url}/audio/speech"
    payload = json.dumps(
        {
            "model": full_model,
            "input": prompt_input,
            "language": "Indonesian",
            "response_format": "wav",
        },
        ensure_ascii=False,
    ).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
    raw_audio = b""
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw_audio = resp.read()
    except urllib.error.HTTPError as he:
        err_body = ""
        try:
            err_body = he.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        err_low = err_body.lower()
        is_quota_err = he.code in (429, 503) or any(
            k in err_low for k in ("quota", "rate limit", "rate_limit", "exceeded", "429", "resource_exhausted")
        )
        kind = "rate_limited" if is_quota_err else "http_error"
        return False, kind, f"9route HTTP {he.code}: {err_body[:180]}", mapped_voice
    except Exception as exc:
        return False, "http_error", f"9route request error: {str(exc)[:180]}", mapped_voice

    if len(raw_audio) < 500:
        return False, "empty_file", f"9route mengembalikan audio terlalu kecil ({len(raw_audio)}B)", mapped_voice

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tmp_in = Path(tf.name)
    try:
        tmp_in.write_bytes(raw_audio)
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(tmp_in), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(out_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if out_wav.exists() and out_wav.stat().st_size > 1000:
            return True, "", "", mapped_voice
        return False, "empty_file", "Konversi WAV 9route gagal.", mapped_voice
    except Exception as exc:
        return False, "ffmpeg_error", str(exc)[:180], mapped_voice
    finally:
        tmp_in.unlink(missing_ok=True)

MALE_VOICES = {
    "Brio", "Tavi", "Ludo", "Koda", "Bodi", "Mako", "Jori", "Rami",
    *NINEROUTE_GEMINI_VOICES_MALE,
}
FEMALE_VOICES = {
    "Fola", "Kira", "Lumi", "Sola", "Nika",
    *NINEROUTE_GEMINI_VOICES_FEMALE,
}


def estimate_median_f0(wav_path: Path) -> float:
    """Fast zero-dependency NCCF F0 estimator (~70-330 Hz) with octave-doubling suppression."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            n_frames = wf.getnframes()
            if sw != 2 or sr < 8000 or n_frames < int(sr * 0.1):
                return 0.0
            raw = wf.readframes(n_frames)
    except Exception:
        return 0.0

    pcm_raw = array("h")
    pcm_raw.frombytes(raw)
    if ch > 1:
        pcm_raw = pcm_raw[::ch]

    # Downsample to ~8 kHz for speed and cleaner fundamental correlation
    stride = max(1, sr // 8000)
    fs = sr / float(stride)
    pcm = pcm_raw[::stride] if stride > 1 else pcm_raw
    n = len(pcm)

    win = max(160, int(fs * 0.04))
    hop = max(160, int(fs * 0.06))
    lo = max(2, int(fs / 330.0))
    hi = max(lo + 2, int(fs / 70.0))
    if n < win or hi >= win - 4:
        return 0.0

    f0s: list[float] = []
    step = max(hop, (n - win) // 300) if (n - win) // hop > 300 else hop
    inv_scale = 1.0 / 32768.0

    for start in range(0, n - win, step):
        seg = [pcm[i] * inv_scale for i in range(start, start + win)]
        mean_val = sum(seg) / win
        seg = [v - mean_val for v in seg]
        mean_sq = sum(v * v for v in seg) / win
        if math.sqrt(mean_sq) < 0.018:
            continue

        # Prefix sums of squared signal for O(1) window energy normalization (NCCF)
        sq = [0.0] * (win + 1)
        acc = 0.0
        for i, v in enumerate(seg):
            acc += v * v
            sq[i + 1] = acc

        corrs: list[tuple[int, float]] = []
        max_r = 0.0
        for lag in range(lo, hi):
            limit = win - lag
            e1 = sq[limit]
            e2 = sq[win] - sq[lag]
            denom = math.sqrt(e1 * e2)
            if denom <= 1e-9:
                corrs.append((lag, 0.0))
                continue
            dot = 0.0
            for i in range(limit):
                dot += seg[i] * seg[i + lag]
            r = dot / denom
            corrs.append((lag, r))
            if r > max_r:
                max_r = r

        if max_r < 0.42:
            continue

        # Standard McLeod / NCCF fundamental picker:
        # Take the FIRST local peak (smallest lag = true fundamental period T, never 2T sub-harmonic)
        # whose normalized correlation is >= 0.88 * max_r.
        thresh = max(0.42, 0.88 * max_r)
        best_lag = 0
        for idx in range(1, len(corrs) - 1):
            lg, r = corrs[idx]
            if r >= thresh and r >= corrs[idx - 1][1] and r >= corrs[idx + 1][1]:
                best_lag = lg
                break
        if best_lag == 0:
            best_lag = max(corrs, key=lambda x: x[1])[0]

        if best_lag > 0:
            f0s.append(fs / float(best_lag))

    if len(f0s) < 3:
        return 0.0
    f0s.sort()
    return round(f0s[len(f0s) // 2], 1)


def log(msg: str) -> None:
    print(f"[aistudio-tts-worker] {msg}", file=sys.stderr, flush=True)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wav_duration_sec(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return round(frames / float(rate), 3) if rate else 0.0
    except Exception:
        try:
            out = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            return round(float(out), 3)
        except Exception:
            return 0.0


def load_profiles_cfg(tts_dir: Path) -> dict[str, Any]:
    cfg_path = tts_dir / "profiles.json"
    pdir = tts_dir / "profiles"
    disk_profiles = sorted(d.name for d in pdir.iterdir() if d.is_dir()) if pdir.is_dir() else []

    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    else:
        cfg = {}

    ordered = [p for p in cfg.get("profiles", []) if p in disk_profiles]
    for dp in disk_profiles:
        if dp not in ordered:
            ordered.append(dp)
    active = cfg.get("active_profile")
    if active not in ordered:
        active = ordered[0] if ordered else ""
    info = cfg.get("profiles_info") if isinstance(cfg.get("profiles_info"), dict) else {}
    rr_index = int(cfg.get("rr_index", 0) or 0) % len(ordered) if ordered else 0
    return {"active_profile": active, "profiles": ordered, "profiles_info": info, "rr_index": rr_index}


def save_profiles_cfg(tts_dir: Path, cfg: dict[str, Any]) -> None:
    cfg_path = tts_dir / "profiles.json"
    tmp_path = tts_dir / f".profiles.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(cfg_path)


def _try_acquire_profile_lock(prof: str) -> Any | None:
    """Non-blocking per-profile lock (both intra-process & cross-process via OS flock)."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(prof or "default"))
    with _IN_PROC_PROFILE_LOCK:
        if safe in _IN_PROC_ACTIVE_PROFILES:
            return None
        _IN_PROC_ACTIVE_PROFILES.add(safe)
    lock_path = Path(f"/tmp/aistudio_tts_prof_{safe}.lock")
    fh = None
    try:
        fh = lock_path.open("a+")
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return (safe, fh)
    except OSError:
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
        with _IN_PROC_PROFILE_LOCK:
            _IN_PROC_ACTIVE_PROFILES.discard(safe)
        return None


def _release_profile_lock(handle: Any) -> None:
    if not handle:
        return
    safe, fh = handle
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        fh.close()
    except Exception:
        pass
    with _IN_PROC_PROFILE_LOCK:
        _IN_PROC_ACTIVE_PROFILES.discard(safe)


def _partition_indices_for_profiles(
    indices: list[int],
    items: list[dict[str, Any]],
    num_buckets: int,
) -> list[list[int]]:
    """
    Partition line indices across `num_buckets` concurrent accounts:
    - When multiple speakers exist, keeps each speaker's lines in ONE bucket (100% voice consistency)
      while balancing bucket sizes.
    - When fewer distinct speakers exist than buckets (e.g. single narrator), splits evenly across
      buckets so all available accounts still execute in parallel.
    """
    if num_buckets <= 1 or len(indices) <= 1:
        return [list(indices)]

    by_spk: dict[str, list[int]] = {}
    for idx in indices:
        it = items[idx]
        sk = (it.get("speaker") or it.get("voice") or f"v{idx}").strip().lower()
        by_spk.setdefault(sk, []).append(idx)

    k = min(num_buckets, len(indices))
    if len(by_spk) >= k:
        groups = sorted(by_spk.values(), key=len, reverse=True)
        buckets: list[list[int]] = [[] for _ in range(k)]
        for grp in groups:
            lightest = min(range(k), key=lambda bi: len(buckets[bi]))
            buckets[lightest].extend(grp)
        for b in buckets:
            b.sort()
        return [b for b in buckets if b]

    # Single narrator or fewer speakers than free accounts -> balanced contiguous slices
    buckets = [[] for _ in range(k)]
    base, rem = divmod(len(indices), k)
    pos = 0
    for bi in range(k):
        sz = base + (1 if bi < rem else 0)
        buckets[bi] = indices[pos : pos + sz]
        pos += sz
    return [b for b in buckets if b]


def _build_chrome_launch_args(
    profile_dir: Path,
    port: int | None = None,
    url: str = "",
    window_size: str = "1280,900",
    window_pos: str | None = None,
    extra_args: tuple[str, ...] = (),
) -> list[str]:
    """Build consistent Chrome args so cookies always stay basic-store (`v10`) and anti-bot signals stay minimal."""
    cmd = [
        "google-chrome",
        f"--user-data-dir={profile_dir}",
        "--password-store=basic",
        "--disable-blink-features=AutomationControlled",
        "--disable-dev-shm-usage",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-session-crashed-bubble",
        f"--window-size={window_size}",
    ]
    if port is not None:
        cmd.insert(1, f"--remote-debugging-port={port}")
    if window_pos:
        cmd.append(f"--window-position={window_pos}")
    cmd.extend(extra_args)
    if url:
        cmd.append(url)
    return cmd


def _close_chrome_gracefully(browser: Any, chrome: Any, profile_dir: Path | None = None) -> None:
    """Ask Chrome to quit cleanly via CDP Browser.close so SQLite Cookies WAL flushes before process teardown."""
    if browser is not None:
        try:
            cdp = browser.new_browser_cdp_session()
            cdp.send("Browser.close")
            try:
                cdp.detach()
            except Exception:
                pass
        except Exception:
            pass
        try:
            browser.close()
        except Exception:
            pass
    if chrome is not None:
        try:
            chrome.wait(timeout=8)
        except Exception:
            try:
                chrome.terminate()
                chrome.wait(timeout=6)
            except Exception:
                try:
                    chrome.kill()
                    chrome.wait(timeout=3)
                except Exception:
                    pass
    if profile_dir is not None:
        _cleanup_stale_chrome_locks(profile_dir)


def _is_chrome_profile_pid_alive(pid: int, profile_dir: Path) -> bool:
    """Return True only if `pid` is an active Chrome process using `profile_dir`."""
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    if not cmdline_path.is_file():
        return False
    try:
        raw = cmdline_path.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
    except Exception:
        return False
    low = raw.lower()
    return ("chrome" in low or "chromium" in low) and (
        str(profile_dir) in raw or profile_dir.name in raw
    )


def _cleanup_stale_chrome_locks(profile_dir: Path) -> bool:
    """
    Remove stale Chromium SingletonLock/Socket/Cookie left by killed/timed-out runs.
    Returns False if a live Chrome process currently owns this profile (do NOT touch!).
    Returns True if safe to launch Chrome.
    """
    lock_file = profile_dir / "SingletonLock"
    if lock_file.is_symlink() or lock_file.exists():
        try:
            target = os.readlink(lock_file) if lock_file.is_symlink() else lock_file.read_text(errors="ignore")
        except Exception:
            target = ""
        m = re.search(r"-(\d+)$", target.strip())
        if m:
            pid = int(m.group(1))
            if _is_chrome_profile_pid_alive(pid, profile_dir):
                return False

    for name in ("SingletonLock", "SingletonSocket", "SingletonCookie"):
        p = profile_dir / name
        try:
            if p.is_symlink() or p.exists():
                p.unlink(missing_ok=True)
        except Exception:
            pass
    return True


def _is_rate_limit_expired(entry: dict[str, Any], ttl_sec: float = 120.0) -> bool:
    if entry.get("status") != "rate_limited":
        return False
    ts_str = entry.get("last_error_at") or entry.get("last_checked") or entry.get("last_used") or ""
    if not ts_str:
        return True
    try:
        dt = datetime.datetime.fromisoformat(ts_str)
        age = (datetime.datetime.now() - dt).total_seconds()
        return age >= ttl_sec
    except Exception:
        return True


def update_profile_status(tts_dir: Path, profile: str, status: str, note: str | None = None, set_active: bool = False) -> None:
    META_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with META_LOCK_FILE.open("a+") as mlf:
        fcntl.flock(mlf.fileno(), fcntl.LOCK_EX)
        try:
            cfg = load_profiles_cfg(tts_dir)
            info = cfg.setdefault("profiles_info", {})
            entry = info.setdefault(profile, {"created_at": datetime.datetime.now().isoformat()})
            entry["status"] = status
            now_iso = datetime.datetime.now().isoformat()
            if status == "ready":
                entry["last_used"] = now_iso
                entry.pop("last_error_at", None)
            elif status in ("rate_limited", "needs_login", "permission_transient"):
                entry["last_error_at"] = now_iso
            if note:
                entry["last_note"] = note[:160]
            if set_active and profile in cfg["profiles"]:
                cfg["active_profile"] = profile
            save_profiles_cfg(tts_dir, cfg)
        finally:
            fcntl.flock(mlf.fileno(), fcntl.LOCK_UN)


def advance_rr_cursor(tts_dir: Path, used_profile: str) -> str:
    """Advance round-robin cursor to the next account after `used_profile`."""
    META_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with META_LOCK_FILE.open("a+") as mlf:
        fcntl.flock(mlf.fileno(), fcntl.LOCK_EX)
        try:
            cfg = load_profiles_cfg(tts_dir)
            profs = cfg["profiles"]
            if not profs:
                return ""
            if used_profile in profs:
                next_idx = (profs.index(used_profile) + 1) % len(profs)
            else:
                next_idx = (cfg.get("rr_index", 0) + 1) % len(profs)
            cfg["rr_index"] = next_idx
            cfg["active_profile"] = profs[next_idx]
            save_profiles_cfg(tts_dir, cfg)
            return profs[next_idx]
        finally:
            fcntl.flock(mlf.fileno(), fcntl.LOCK_UN)


def ordered_candidate_profiles(tts_dir: Path, requested: str = "") -> list[str]:
    """
    Order profiles in true Round-Robin starting from `rr_index` (or `requested` if explicit),
    prioritizing 'ready' (and expired rate_limited) accounts ahead of active blockers.
    """
    cfg = load_profiles_cfg(tts_dir)
    profs = list(cfg["profiles"])
    info = cfg.get("profiles_info", {})
    if not profs:
        return []

    def is_ready_entry(p: str) -> bool:
        entry = info.get(p, {})
        st = entry.get("status", "ready")
        if st == "needs_login":
            return False
        if st == "rate_limited":
            return _is_rate_limit_expired(entry, ttl_sec=120.0)
        return True

    if requested:
        if requested in profs:
            others = [p for p in profs if p != requested]
            ready_others = [p for p in others if is_ready_entry(p)]
            bad_others = [p for p in others if p not in ready_others]
            return [requested] + ready_others + bad_others
        raise RuntimeError(f"Profile '{requested}' tidak ditemukan. Tersedia: {', '.join(profs)}")

    rr_idx = int(cfg.get("rr_index", 0) or 0) % len(profs)
    rotated = profs[rr_idx:] + profs[:rr_idx]
    ready_profs = [p for p in rotated if is_ready_entry(p)]
    bad_profs = [p for p in rotated if p not in ready_profs]
    return ready_profs + bad_profs


def check_voice_consistency(
    wav_path: Path,
    voice: str,
    ref_f0: float | None = None,
    max_drift: float = 0.38,
) -> tuple[bool, float, str]:
    """
    Verify both blatant gender swaps AND severe cross-line pitch drift for the same speaker.
    Calibrated across all 43 voices so energetic youthful male voices (e.g. Mako, Puck, Tavi, Jori)
    and warm alto female voices are never falsely rejected into Edge TTS fallback.
    """
    f0 = estimate_median_f0(wav_path)
    if f0 <= 0.0:
        return True, 0.0, ""
    if voice in MALE_VOICES and f0 > 228.0:
        return False, f0, f"Suara pria '{voice}' melompat ke rentang wanita (F0={f0}Hz > 228Hz)"
    if voice in FEMALE_VOICES and f0 < 120.0:
        return False, f0, f"Suara wanita '{voice}' turun ke rentang pria berat (F0={f0}Hz < 120Hz)"
    if ref_f0 and ref_f0 > 0.0:
        drift_ratio = abs(f0 - ref_f0) / ref_f0
        if drift_ratio > max_drift:
            return (
                False,
                f0,
                f"Nada suara '{voice}' berubah drastis antar-baris (F0={f0}Hz vs acuan={ref_f0}Hz, selisih {drift_ratio*100:.0f}%)",
            )
    return True, f0, ""


def map_voice_for_model(voice: str, model: str) -> str:
    if not voice:
        return "Orus" if "2.5" in model else "Brio"
    raw = voice.strip()
    if "2.5" in model:
        return VOICE_MAP_25.get(raw, raw)
    if "3.8" in model:
        # Map any 30-prebuilt voice (like Gacrux, Sulafat, Charon) to its valid 3.8 featured equivalent
        canon30 = NINEROUTE_CANONICAL_VOICES.get(raw.lower())
        if canon30 and canon30 in VOICE_MAP_30_TO_38:
            return VOICE_MAP_30_TO_38[canon30]
    return raw


def dismiss_popups(page) -> None:
    for _ in range(2):
        try:
            page.keyboard.press("Escape")
        except Exception:
            pass
        time.sleep(0.25)
    for close_txt in ("Got it", "Close", "Dismiss", "No thanks"):
        try:
            cb = page.locator(f'button:has-text("{close_txt}")')
            if cb.count() > 0 and cb.first.is_visible():
                cb.first.click(force=True)
                time.sleep(0.3)
        except Exception:
            pass


def detect_page_blocker(page, oauth_unauthorized: bool = False) -> tuple[str, str]:
    """Return (error_kind, message) if page requires manual login, ToS acceptance, or hit quota/auth error."""
    cur_url = (page.url or "").lower()
    if "accounts.google.com" in cur_url:
        # Allow brief passive Google SSO redirects (CheckCookie/ServiceLogin) to settle before concluding needs_login
        time.sleep(2.5)
        cur_url = (page.url or "").lower()
        if "accounts.google.com" in cur_url:
            return "needs_login", "Sesi akun Google perlu login ulang manual (terarah ke accounts.google.com)."
    try:
        info = page.evaluate(
            """() => {
                const body = (document.body?.innerText || '').toLowerCase();
                const hasTa = Boolean(document.querySelector('textarea[aria-label="Speech block text"]'));
                const hasKeyOff = Array.from(document.querySelectorAll('button, mat-icon')).some(
                    el => (el.innerText || '').trim() === 'key_off' && el.offsetParent !== null
                );
                const els = document.querySelectorAll('mat-snack-bar-container, [role="alert"], .mat-mdc-snack-bar-container, .error-message');
                const alerts = Array.from(els).map(e => (e.innerText || '').trim()).filter(Boolean).join(' | ');
                return { body, hasTa, hasKeyOff, alerts };
            }"""
        )
    except Exception:
        info = {}
    body_low = str(info.get("body") or "")
    if "welcome to google ai studio" in body_low and (
        "i acknowledge that i am at least 18 years old" in body_low
        or "the fastest way to build with gemini" in body_low
    ):
        return "tos_required", "Akun perlu centang persetujuan awal 'Welcome to Google AI Studio' (18+) via noVNC."

    if oauth_unauthorized and not info.get("hasTa") and info.get("hasKeyOff"):
        return (
            "oauth_unauthorized",
            "OAuth AI Studio ditolak (401 unauthorized_client / key_off). Buka AI Studio via noVNC untuk otorisasi project/API key.",
        )

    err_txt = str(info.get("alerts") or "")
    low = err_txt.lower()
    if any(k in low for k in ("unauthenticated", "401", "sign in")):
        # Treat 401/auth alert on generate-speech as transient until confirmed by warm-up or accounts.google.com
        return "auth_transient", f"Auth transient: {err_txt[:140]}"
    if any(k in low for k in ("permission_denied", "permission denied", "403")):
        if oauth_unauthorized:
            return "oauth_unauthorized", f"OAuth 401 unauthorized_client + 403 Permission Denied: {err_txt[:140]}"
        return "permission_transient", f"Permission/403 transient: {err_txt[:140]}"
    if any(k in low for k in ("quota", "rate limit", "exhausted", "429", "exceeded", "too many requests", "try again later")):
        return "rate_limited", f"Rate limit/Quota: {err_txt[:140]}"
    if "http status code" in low or "internal error" in low:
        return "http_error", f"AI Studio error: {err_txt[:140]}"
    return "", ""


def _read_selected_voice_label(page) -> str:
    try:
        return page.evaluate(
            """() => {
                const btns = Array.from(document.querySelectorAll(
                    'button, [role="combobox"], mat-select, [aria-label*="Voice" i], [aria-label*="Speaker" i]'
                ));
                for (const b of btns) {
                    if (!b || b.offsetParent === null) continue;
                    const txt = ((b.innerText || '') + ' ' + (b.getAttribute('aria-label') || '')).trim();
                    const low = txt.toLowerCase();
                    if (low.includes('speaker') || low.includes('voice')) {
                        return txt.replace(/\\s+/g, ' ');
                    }
                }
                return '';
            }"""
        ) or ""
    except Exception:
        return ""


def _select_and_verify_voice(page, voice: str, model: str) -> tuple[bool, str]:
    """
    Select target voice on either Gemini 3.8 ('Speaker' picker) or Gemini 2.5 (combobox/mat-select) UI,
    then verify the active control text confirms the requested voice. Retries up to 3 times.
    """
    if not voice:
        return True, ""

    actual_label = ""
    for attempt in range(3):
        try:
            picked = False
            # Path A: Gemini 3.8 Flash TTS ("Speaker" button with Search + voice card)
            spk_btn = page.locator('button:has-text("Speaker")')
            if spk_btn.count() > 0 and spk_btn.first.is_visible():
                spk_btn.first.click(force=True)
                time.sleep(0.9)
                sinp = page.locator('input[placeholder*="Search" i]')
                if sinp.count() > 0 and sinp.first.is_visible():
                    sinp.first.fill("")
                    sinp.first.fill(voice)
                    time.sleep(0.7)
                card = page.locator(f'[role="option"]:has-text("{voice}"), mat-option:has-text("{voice}"), button.voice-card-content:has-text("{voice}")')
                if card.count() == 0:
                    card = page.locator(f'button:has-text("{voice}"):not(:has-text("Speaker"))')
                if card.count() == 0:
                    card = page.get_by_text(voice, exact=True)
                if card.count() > 0:
                    card.first.click(force=True)
                    picked = True
                    time.sleep(0.6)
                page.keyboard.press("Escape")
                time.sleep(0.4)
            else:
                # Path B: Gemini 2.5 Flash Preview TTS (combobox / mat-select / Voice selector)
                dd = page.locator(
                    '[role="combobox"][aria-label*="Voice" i], mat-select[aria-label*="Voice" i], '
                    'button[aria-label*="Voice" i], mat-form-field:has-text("Voice") mat-select, '
                    'mat-select'
                )
                if dd.count() > 0:
                    dd.first.click(force=True)
                    time.sleep(0.8)
                    opt = page.locator(
                        f'[role="option"]:has-text("{voice}"), mat-option:has-text("{voice}")'
                    )
                    if opt.count() == 0:
                        opt = page.get_by_text(voice, exact=True)
                    if opt.count() > 0:
                        opt.first.click(force=True)
                        picked = True
                        time.sleep(0.6)
                    page.keyboard.press("Escape")
                    time.sleep(0.4)

            actual_label = _read_selected_voice_label(page)
            if voice.lower() in actual_label.lower():
                return True, actual_label
            # If the UI does not echo the voice name in the button label, accept when click succeeded and wasn't stuck on another known voice
            if picked and not actual_label:
                return True, voice
            log(f"Voice verify attempt {attempt + 1}/3 mismatch: expected='{voice}' got='{actual_label}' (model={model})")
        except Exception as e:
            log(f"Voice selection warning ({voice}, attempt {attempt + 1}/3): {e}")
        time.sleep(0.8)

    return False, actual_label or "unknown"


def _set_temperature_if_present(page, temperature: float) -> None:
    """Best-effort set TTS Temperature (default 0.4) to stabilize prosody across parts."""
    try:
        val_str = f"{float(temperature):.2f}".rstrip("0").rstrip(".") or "0.4"
        inp = page.locator(
            'input[aria-label*="Temperature" i], mat-form-field:has-text("Temperature") input[type="number"], '
            'input[type="number"][min="0"][max="2"]'
        )
        if inp.count() > 0 and inp.first.is_visible():
            inp.first.click(force=True)
            inp.first.fill(val_str)
            inp.first.evaluate(
                "el => { el.dispatchEvent(new Event('input', { bubbles: true })); el.dispatchEvent(new Event('change', { bubbles: true })); }"
            )
            time.sleep(0.3)
    except Exception:
        pass


def warmup_session_via_gemini_app(page, timeout_sec: int = 35) -> tuple[bool, str, str]:
    """
    Refresh Google AI session cookies (e.g. __Secure-1PSIDTS / RotateCookies) by sending
    a lightweight normal chat ping on https://gemini.google.com/app using the user's
    already-authenticated Chrome profile. Never bypasses login or CAPTCHA gates.
    """
    gemini_url = "https://gemini.google.com/app"
    log("AI Studio returned 403: attempting 1x session warm-up chat on https://gemini.google.com/app ...")
    try:
        page.goto(gemini_url, wait_until="domcontentloaded", timeout=45000)
        time.sleep(3.5)
    except Exception as exc:
        return False, "warmup_nav_error", f"Gagal membuka gemini.google.com/app: {str(exc)[:140]}"

    cur_url = (page.url or "").lower()
    if "accounts.google.com" in cur_url:
        return False, "needs_login", "Sesi Google dialihkan ke accounts.google.com saat warm-up di gemini.google.com/app."

    try:
        body_text = _normalize_text(page.inner_text("body") if page.locator("body").count() > 0 else "")
    except Exception:
        body_text = ""
    chk_kind, chk_msg = _detect_login_challenge(page, cur_url, body_text)
    if chk_kind:
        return False, chk_kind, chk_msg

    dismiss_popups(page)
    for txt in ("Accept all", "Continue", "Lanjutkan", "Setuju", "Agree"):
        try:
            btn = page.locator(f'button:has-text("{txt}")')
            if btn.count() > 0 and btn.first.is_visible():
                btn.first.click(force=True)
                time.sleep(0.6)
        except Exception:
            pass

    input_selectors = (
        'rich-textarea .ql-editor[contenteditable="true"]',
        'div.ql-editor[contenteditable="true"]',
        'div[role="textbox"][contenteditable="true"]',
        'textarea[aria-label*="prompt" i]',
        'textarea',
    )
    composer = None
    wait_deadline = time.time() + min(18.0, float(timeout_sec))
    while time.time() < wait_deadline and composer is None:
        if "accounts.google.com" in (page.url or "").lower():
            return False, "needs_login", "Sesi Google dialihkan ke halaman login saat memuat gemini.google.com/app."
        for sel in input_selectors:
            try:
                loc = page.locator(sel)
                if loc.count() > 0 and loc.first.is_visible():
                    composer = loc.first
                    break
            except Exception:
                pass
        if composer is None:
            time.sleep(0.8)

    if composer is None:
        return False, "warmup_no_input", f"Kolom chat gemini.google.com/app tidak ditemukan (URL: {page.url})."

    try:
        before_resp_count = page.evaluate(
            """() => document.querySelectorAll('model-response, message-content, .model-response-text').length"""
        )
    except Exception:
        before_resp_count = 0

    try:
        composer.click(force=True)
        time.sleep(0.4)
        ping_text = "Halo, jawab satu kata saja: siap."
        try:
            composer.fill(ping_text)
        except Exception:
            page.keyboard.type(ping_text, delay=25)
        time.sleep(0.6)

        sent = False
        for ssel in (
            'button[aria-label*="Send" i]',
            'button[aria-label*="Kirim" i]',
            'button.send-button',
            'button[data-test-id="send-button"]',
        ):
            try:
                sb = page.locator(ssel)
                if sb.count() > 0 and sb.first.is_visible() and not sb.first.is_disabled():
                    sb.first.click(force=True)
                    sent = True
                    break
            except Exception:
                pass
        if not sent:
            page.keyboard.press("Enter")
    except Exception as exc:
        return False, "warmup_send_error", f"Gagal mengirim pesan warm-up di gemini.google.com/app: {str(exc)[:140]}"

    resp_deadline = time.time() + float(timeout_sec)
    got_reply = False
    while time.time() < resp_deadline:
        time.sleep(1.2)
        if "accounts.google.com" in (page.url or "").lower():
            return False, "needs_login", "Sesi Google dialihkan ke login saat menunggu balasan gemini.google.com/app."
        try:
            st = page.evaluate(
                """(prevCount) => {
                    const nodes = Array.from(document.querySelectorAll('model-response, message-content, .model-response-text'));
                    const newNodes = nodes.slice(prevCount);
                    const hasText = newNodes.some(n => (n.innerText || '').trim().length >= 2);
                    const isBusy = Array.from(document.querySelectorAll('button')).some(b => {
                        const a = ((b.getAttribute('aria-label') || '') + ' ' + (b.innerText || '')).toLowerCase();
                        return (a.includes('stop response') || a.includes('hentikan')) && b.offsetParent !== null;
                    });
                    return { count: nodes.length, hasText, isBusy };
                }""",
                before_resp_count,
            )
            if st.get("hasText") and not st.get("isBusy"):
                got_reply = True
                break
        except Exception:
            pass

    # Let Google RotateCookies / Set-Cookie flush cleanly into the Chrome profile
    time.sleep(1.5)
    if got_reply:
        log("Session warm-up chat on https://gemini.google.com/app succeeded!")
        return True, "", "Warm-up chat gemini.google.com/app berhasil."
    return False, "warmup_timeout", "Timeout menunggu balasan chat warm-up di gemini.google.com/app."


def _hard_refresh_page(page, url: str, cur_model: str = "") -> None:
    """
    Force a real browser hard refresh (bypass HTTP cache, equivalent to Ctrl+Shift+R)
    before generating speech on Google AI Studio.
    """
    cur_url = (page.url or "").strip()
    on_target = ("aistudio.google.com/generate-speech" in cur_url) and (
        not cur_model or (f"model={cur_model}" in cur_url)
    )
    if not on_target:
        page.goto(url, wait_until="domcontentloaded", timeout=45000)
        time.sleep(0.8)

    log(f"Hard refresh AI Studio (ignoreCache=True, bypassSW=True) sebelum membuat suara: {url}")
    try:
        cdp = page.context.new_cdp_session(page)
        try:
            try:
                cdp.send("Network.setCacheDisabled", {"cacheDisabled": True})
            except Exception:
                pass
            try:
                cdp.send("Network.setBypassServiceWorker", {"bypass": True})
            except Exception:
                pass
            with page.expect_navigation(wait_until="domcontentloaded", timeout=45000):
                cdp.send("Page.reload", {"ignoreCache": True})
        finally:
            try:
                cdp.send("Network.setBypassServiceWorker", {"bypass": False})
            except Exception:
                pass
            try:
                cdp.send("Network.setCacheDisabled", {"cacheDisabled": False})
            except Exception:
                pass
            try:
                cdp.detach()
            except Exception:
                pass
        return
    except Exception as exc:
        log(f"CDP hard reload fallback ({str(exc)[:100]}), using Ctrl+Shift+R / reload...")

    try:
        with page.expect_navigation(wait_until="domcontentloaded", timeout=30000):
            page.keyboard.press("Control+Shift+R")
    except Exception:
        page.goto(url, wait_until="domcontentloaded", timeout=45000)


def synthesize_one_on_page(
    page,
    url: str,
    text: str,
    voice: str,
    style: str,
    out_wav: Path,
    timeout_sec: int = 90,
    temperature: float = 0.18,
    verify_gender_pitch: bool = True,
    is_narrator: bool = True,
    is_standup: bool = False,
    ref_f0: float | None = None,
    hard_refresh: bool = True,
) -> tuple[bool, str, str]:
    """
    Generate one WAV file on an already-open Playwright page.
    Always performs a browser hard refresh (ignoreCache=True) before synthesis when hard_refresh=True.
    Returns (ok, error_kind, error_message).
    """
    model_match = re.search(r"model=([^&]+)", url)
    cur_model = model_match.group(1) if model_match else ""
    oauth_unauth_flag = {"hit": False}

    def _on_aistudio_resp(resp) -> None:
        try:
            if resp.status == 401 and "GenerateAccessToken" in (resp.url or ""):
                txt = resp.text()
                if "unauthorized_client" in (txt or "").lower():
                    oauth_unauth_flag["hit"] = True
        except Exception:
            pass

    try:
        page.on("response", _on_aistudio_resp)
    except Exception:
        pass

    try:
        def _load_and_hydrate_dialog(do_hard_refresh: bool = True) -> tuple[bool, str, str]:
            oauth_unauth_flag["hit"] = False
            if do_hard_refresh:
                _hard_refresh_page(page, url, cur_model)
            else:
                page.goto(url, wait_until="domcontentloaded", timeout=45000)
            time.sleep(2.5)

            # Wait briefly for either Gemini 3.8 model card OR Create new dialog / Speech block to appear
            hydrate_deadline = time.time() + 10.0
            while time.time() < hydrate_deadline:
                ek, em = detect_page_blocker(page, oauth_unauthorized=oauth_unauth_flag["hit"])
                if ek:
                    return False, ek, em
                try:
                    mcard = page.locator("button.model-selector-card")
                    if mcard.count() > 0:
                        mtxt = (mcard.first.inner_text() or "").strip().lower()
                        if mtxt and ("tts" in mtxt or "gemini" in mtxt):
                            break
                    dlg_chk = page.get_by_text("Create new dialog")
                    if dlg_chk.count() > 0 and dlg_chk.first.is_visible():
                        time.sleep(0.8)
                        break
                except Exception:
                    pass
                time.sleep(0.6)

            ek, em = detect_page_blocker(page, oauth_unauthorized=oauth_unauth_flag["hit"])
            if ek:
                return False, ek, em

            dismiss_popups(page)

            try:
                dlg = page.get_by_text("Create new dialog")
                if dlg.count() > 0 and dlg.first.is_visible():
                    dlg.first.click(force=True)
                    time.sleep(2.0)
            except Exception:
                pass

            try:
                page.wait_for_selector('textarea[aria-label="Speech block text"]', timeout=25000)
            except Exception:
                ek, em = detect_page_blocker(page, oauth_unauthorized=oauth_unauth_flag["hit"])
                if ek:
                    return False, ek, em
                return False, "ui_not_ready", f"Textarea AI Studio TTS tidak muncul (URL: {page.url})"

            # For Gemini 3.8, wait up to 10s ONLY if stuck on unhydrated skeleton ('Speaker 1 - Zephyr' or blank)
            if "3.8" in (cur_model or "") and (voice or "").strip().lower() != "zephyr":
                gemini38_markers = (
                    "fola", "koda", "kira", "brio", "lumi", "bodi", "sola",
                    "nika", "tavi", "ludo", "mako", "jori", "rami",
                )
                spk_deadline = time.time() + 10.0
                while time.time() < spk_deadline:
                    try:
                        mcard = page.locator("button.model-selector-card")
                        mtxt = (mcard.first.inner_text() or "").strip().lower() if mcard.count() > 0 else ""
                        lbl = _read_selected_voice_label(page).lower()
                        if any(v in lbl for v in gemini38_markers):
                            return True, "", ""
                        if ("3.8" in mtxt or "gemini" in mtxt) and lbl and ("zephyr" not in lbl):
                            return True, "", ""
                    except Exception:
                        pass
                    time.sleep(0.6)
                # Still stuck on skeleton after wait -> signal caller to hard refresh once more
                return False, "model_skeleton_unhydrated", f"UI Gemini 3.8 belum selesai hydrate (label='{_read_selected_voice_label(page)}')"
            return True, "", ""

        ok_load, err_kind, err_msg = _load_and_hydrate_dialog(do_hard_refresh=hard_refresh)
        if not ok_load and err_kind == "model_skeleton_unhydrated":
            log(f"{err_msg} — hard refreshing AI Studio page once more to finish model hydration...")
            ok_load, err_kind, err_msg = _load_and_hydrate_dialog(do_hard_refresh=True)
        if not ok_load:
            return False, err_kind, err_msg

        ta = page.locator('textarea[aria-label="Speech block text"]').first
        ta.fill(text, force=True)
        ta.evaluate("el => { el.dispatchEvent(new Event('input', { bubbles: true })); el.dispatchEvent(new Event('change', { bubbles: true })); }")
        time.sleep(0.7)

        for synth_attempt in range(3):
            if voice:
                ok_v, actual_v = _select_and_verify_voice(page, voice, cur_model)
                if not ok_v:
                    return False, "voice_select_failed", f"Gagal memilih & verifikasi suara '{voice}' (UI: '{actual_v}')"

            eff_standup = bool(is_standup) or bool(_STANDUP_HINT_RE.search(style or ""))
            eff_style = style if (style in PRESET_STYLES) else _ensure_natural_pace_style(style, is_narrator=is_narrator, is_standup=eff_standup)
            if eff_style:
                try:
                    style_btn = page.locator('button[aria-label="Style"], button:has-text("Style")')
                    if style_btn.count() > 0:
                        style_btn.first.click(force=True)
                        time.sleep(0.7)
                        if eff_style in PRESET_STYLES:
                            opt = page.locator(f'text="{eff_style}"')
                            if opt.count() > 0:
                                opt.first.click(force=True)
                                time.sleep(0.5)
                        else:
                            sinp = page.locator('input[placeholder*="style" i], textarea[placeholder*="style" i]')
                            if sinp.count() > 0:
                                sinp.first.fill(eff_style)
                                page.keyboard.press("Enter")
                                time.sleep(0.5)
                        page.keyboard.press("Escape")
                        time.sleep(0.3)
                except Exception as e:
                    log(f"Style selection warning ({eff_style}): {e}")

            eff_temp = max(float(temperature), 0.55) if eff_standup else float(temperature)
            _set_temperature_if_present(page, eff_temp)

            page.evaluate("() => { document.querySelectorAll('audio').forEach(e => e.remove()); }")
            had_dl = page.evaluate(
                """() => {
                    return Array.from(document.querySelectorAll('button')).filter(b => {
                        const txt = ((b.innerText || '') + ' ' + (b.getAttribute('aria-label') || '')).toLowerCase();
                        return txt.includes('download') && b.offsetParent !== null && !b.disabled;
                    }).length;
                }"""
            )

            run_btn = page.locator('button:has-text("Run")').first
            run_btn.click(force=True)

            saw_stop = False
            dl_btn = None
            for sec in range(timeout_sec):
                time.sleep(1.0)
                err_kind, err_msg = detect_page_blocker(page, oauth_unauthorized=oauth_unauth_flag["hit"])
                if err_kind:
                    return False, err_kind, err_msg

                state = page.evaluate(
                    """() => {
                        const btns = Array.from(document.querySelectorAll('button'));
                        const isStop = btns.some(b => {
                            const t = (b.innerText || '').toLowerCase();
                            return (t.includes('stop') || t.includes('cancel')) && b.offsetParent !== null;
                        });
                        const dlCount = btns.filter(b => {
                            const txt = ((b.innerText || '') + ' ' + (b.getAttribute('aria-label') || '')).toLowerCase();
                            return txt.includes('download') && b.offsetParent !== null && !b.disabled;
                        }).length;
                        const audioCount = Array.from(document.querySelectorAll('audio')).filter(a => a.src || a.currentSrc).length;
                        return { isStop, dlCount, audioCount };
                    }"""
                )

                if state["isStop"]:
                    saw_stop = True
                if sec == 3 and not saw_stop and state["audioCount"] == 0:
                    try:
                        ta.focus()
                        page.keyboard.press("Control+Enter")
                    except Exception:
                        pass
                if sec >= 20 and not saw_stop and state["audioCount"] == 0 and state["dlCount"] <= had_dl:
                    return False, "run_stalled", "Tombol Run tidak memulai generasi audio dalam 20 detik."
                if (
                    not state["isStop"]
                    and state["dlCount"] > 0
                    and (saw_stop or (sec >= 3 and (state["dlCount"] > had_dl or state["audioCount"] > 0)))
                ):
                    time.sleep(0.8)
                    dl_btn = page.locator(
                        'button:has(mat-icon:has-text("download")), button[aria-label="Download"], button[aria-label*="Download" i], button:has-text("Download")'
                    ).last
                    break

            if not dl_btn:
                return False, "timeout", f"Timeout menunggu audio selesai ({timeout_sec}s)."

            out_wav.parent.mkdir(parents=True, exist_ok=True)
            with page.expect_download(timeout=30000) as dl_info:
                dl_btn.click(force=True)
            dl_info.value.save_as(str(out_wav))
            if not (out_wav.exists() and out_wav.stat().st_size > 1000):
                return False, "empty_file", "File WAV hasil download kosong atau gagal disimpan."

            if verify_gender_pitch and voice in (MALE_VOICES | FEMALE_VOICES):
                ok_c, f0, drift_msg = check_voice_consistency(out_wav, voice, ref_f0=ref_f0)
                if not ok_c:
                    log(f"Voice consistency drift detected ({drift_msg}), attempt={synth_attempt + 1}/3")
                    if synth_attempt < 2:
                        out_wav.unlink(missing_ok=True)
                        time.sleep(1.0)
                        continue
                    # Never throw away a valid AI Studio WAV and downgrade the whole video to Edge TTS
                    log(f"Keeping AI Studio WAV on final attempt despite soft pitch warning ({drift_msg})")

            return True, "", ""

        return False, "voice_pitch_drift", f"Gagal menjaga konsistensi suara '{voice}'"
    finally:
        try:
            page.remove_listener("response", _on_aistudio_resp)
        except Exception:
            pass


TRANSIENT_ERR_KINDS = {
    "rate_limited",
    "auth_transient",
    "http_error",
    "run_stalled",
    "timeout",
    "cdp_failed",
    "playwright_error",
}


def run_batch_with_profiles(
    tts_dir: Path,
    items: list[dict[str, Any]],
    model: str,
    requested_profile: str = "",
    cooldown_sec: float = 3.0,
    fallback_to_25: bool = True,
    strict_model: bool = False,
    lock_model_across_batch: bool = True,
    temperature: float = 0.18,
    max_items_per_profile: int = 20,
    fallback_to_natural_hd: bool = False,
    retry_backoff_sec: float = 12.0,
    fallback_to_9route: bool = True,
    hard_refresh: bool = True,
) -> dict[str, Any]:
    """
    items: list of {"text": str, "voice": str, "style": str, "out_wav": str}
    Google Gemini-only TTS chain (Edge TTS / natural-multilingual-hd is strictly disabled):
      1) AI Studio Chrome multi-profile Parallel Pool (`gemini-3.8-flash-tts`)
      2) Local 9route Gemini TTS API (`9route/gemini-3.1-flash-tts-preview` -> `9route/gemini-2.5-flash-preview-tts` -> `9route/gemini-2.5-pro-preview-tts`)
      3) Optional AI Studio Chrome `gemini-2.5-flash-preview-tts`
    """
    if any(k in (model or "").lower() for k in ("natural-multilingual-hd", "natural_multilingual_hd", "edge")):
        return {
            "ok": False,
            "error": "Edge TTS / natural-multilingual-hd DILARANG dan sudah dinonaktifkan. Gunakan AI Studio (gemini-3.8-flash-tts) atau 9route Gemini TTS.",
            "model_used": "",
        }
    # Always enforce Edge TTS disabled regardless of caller parameter
    fallback_to_natural_hd = False

    if strict_model:
        models_to_try = [model]
    else:
        models_to_try = [model]
        if fallback_to_9route:
            for nr_m in (NINEROUTE_TTS_31, NINEROUTE_TTS_25, NINEROUTE_TTS_PRO):
                if nr_m not in models_to_try:
                    models_to_try.append(nr_m)
        if fallback_to_25 and model != "gemini-2.5-flash-preview-tts" and "gemini-2.5-flash-preview-tts" not in models_to_try:
            models_to_try.append("gemini-2.5-flash-preview-tts")

    has_non_chrome_fallback = any(
        m == NATURAL_HD_MODEL or m in NINEROUTE_TTS_MODELS or m.startswith("9route/")
        for m in models_to_try
    )
    candidates = ordered_candidate_profiles(tts_dir, requested_profile)
    if not candidates and not has_non_chrome_fallback:
        return {
            "ok": False,
            "error": f"Tidak ada profil Chrome ditemukan di {tts_dir / 'profiles'}.",
            "manual_login_script": str(tts_dir / "start_gui_login.sh"),
        }

    pending_indices = [
        i
        for i, it in enumerate(items)
        if not (Path(it["out_wav"]).exists() and Path(it["out_wav"]).stat().st_size > 1000)
    ]
    item_meta: dict[int, dict[str, Any]] = {}
    for i, it in enumerate(items):
        p = Path(it["out_wav"])
        if i not in pending_indices:
            item_meta[i] = {
                "audio_path": str(p),
                "duration_sec": wav_duration_sec(p),
                "size_bytes": p.stat().st_size,
                "cached": True,
                "profile_used": "cached",
                "model_used": model,
            }

    errors: list[dict[str, str]] = []
    profiles_used: list[str] = []
    profile_distribution: dict[str, int] = {}
    fresh_indices: list[int] = []
    final_model_used = model
    rr_slice = max(1, int(max_items_per_profile or 20))
    speaker_ref_f0: dict[str, float] = {}

    def _spk_key(it_obj: dict[str, Any], voice_str: str) -> str:
        spk = str(it_obj.get("speaker") or "").strip().lower()
        return f"{spk}|{voice_str.strip().lower()}" if spk else voice_str.strip().lower()

    # Seed reference F0 from any already-cached clips so new lines match existing speaker voice
    for i, it in enumerate(items):
        if i not in pending_indices:
            p = Path(it["out_wav"])
            f0_cached = estimate_median_f0(p)
            if f0_cached > 0.0:
                sk = _spk_key(it, str(it.get("voice") or ""))
                speaker_ref_f0.setdefault(sk, f0_cached)

    for model_idx, cur_model in enumerate(models_to_try):
        if not pending_indices:
            break
        if model_idx > 0 and lock_model_across_batch and fresh_indices:
            log(f"Locking batch to fallback model '{cur_model}': resetting {len(fresh_indices)} freshly generated clip(s) so all lines use one model")
            for fi in fresh_indices:
                fp = Path(items[fi]["out_wav"])
                fp.unlink(missing_ok=True)
                old_prof = (item_meta.get(fi) or {}).get("profile_used")
                if old_prof and old_prof in profile_distribution:
                    profile_distribution[old_prof] = max(0, profile_distribution[old_prof] - 1)
                    if profile_distribution[old_prof] == 0:
                        del profile_distribution[old_prof]
                item_meta.pop(fi, None)
                if fi not in pending_indices:
                    pending_indices.append(fi)
            pending_indices.sort()
            fresh_indices.clear()
            profiles_used.clear()
            speaker_ref_f0.clear()

        if cur_model in NINEROUTE_TTS_MODELS or cur_model.startswith("9route/"):
            nr_workers = min(3, max(1, len(pending_indices)))
            nr_buckets = _partition_indices_for_profiles(list(pending_indices), items, nr_workers)
            log(f"Using 9route Gemini TTS ({cur_model}) in parallel ({len(nr_buckets)} worker(s)) for {len(pending_indices)} item(s)...")
            nr_lock = threading.Lock()
            nr_abort = threading.Event()

            def _run_nr_bucket(bucket: list[int]) -> None:
                nonlocal final_model_used
                for pos_i, idx in enumerate(bucket):
                    if nr_abort.is_set():
                        return
                    it = items[idx]
                    out_wav = Path(it["out_wav"])
                    it_is_standup = _is_standup_item(it)
                    it_is_nar = _is_narrator_item(it)
                    ok = False
                    err_kind = ""
                    err_msg = ""
                    nr_voice = ""
                    for nr_try in range(3):
                        ok, err_kind, err_msg, nr_voice = synthesize_9route_tts_wav(
                            text=it["text"],
                            voice=it.get("voice", "Sulafat"),
                            style=it.get("style", "") or "",
                            model_tag=cur_model,
                            out_wav=out_wav,
                            fallback_voice=it.get("fallback_voice", "") or "",
                            is_narrator=it_is_nar,
                            is_standup=it_is_standup,
                        )
                        if ok:
                            sk = _spk_key(it, nr_voice)
                            with nr_lock:
                                cur_ref = speaker_ref_f0.get(sk)
                            ok_c, f0_now, drift_msg = check_voice_consistency(
                                out_wav,
                                nr_voice,
                                ref_f0=cur_ref,
                                max_drift=0.48 if it_is_standup else 0.38,
                            )
                            if ok_c:
                                if f0_now > 0.0:
                                    with nr_lock:
                                        speaker_ref_f0.setdefault(sk, f0_now)
                                break
                            log(f"9route TTS drift ({drift_msg}), retry {nr_try + 1}/3...")
                            if nr_try < 2:
                                out_wav.unlink(missing_ok=True)
                                ok, err_kind, err_msg = False, "voice_pitch_drift", drift_msg
                                time.sleep(0.8)
                            else:
                                log(f"Keeping 9route Gemini WAV on final attempt despite soft pitch warning ({drift_msg})")
                                if f0_now > 0.0:
                                    with nr_lock:
                                        speaker_ref_f0.setdefault(sk, f0_now)
                                break
                        elif err_kind in ("rate_limited", "http_error") and nr_try < 1:
                            log(f"9route TTS ({cur_model}) transient ({err_kind}), retrying once across key pool...")
                            if retry_backoff_sec > 0:
                                time.sleep(2.5)
                        else:
                            break
                    if ok:
                        with nr_lock:
                            if idx in pending_indices:
                                pending_indices.remove(idx)
                            fresh_indices.append(idx)
                            final_model_used = cur_model
                            prof_tag = "9route_tts"
                            if prof_tag not in profiles_used:
                                profiles_used.append(prof_tag)
                            profile_distribution[prof_tag] = profile_distribution.get(prof_tag, 0) + 1
                            item_meta[idx] = {
                                "audio_path": str(out_wav),
                                "duration_sec": wav_duration_sec(out_wav),
                                "size_bytes": out_wav.stat().st_size,
                                "cached": False,
                                "profile_used": prof_tag,
                                "model_used": cur_model,
                                "voice_used": nr_voice,
                            }
                        if pos_i + 1 < len(bucket):
                            time.sleep(0.35)
                    else:
                        log(f"9route TTS ({cur_model}) failed ({err_kind}): {err_msg}")
                        with nr_lock:
                            errors.append({"profile": "9route_tts", "model": cur_model, "kind": err_kind, "message": err_msg})
                        nr_abort.set()
                        return

            if len(nr_buckets) == 1:
                _run_nr_bucket(nr_buckets[0])
            else:
                with ThreadPoolExecutor(max_workers=len(nr_buckets)) as pool:
                    futs = [pool.submit(_run_nr_bucket, b) for b in nr_buckets]
                    for fut in as_completed(futs):
                        fut.result()
            continue

        if cur_model == NATURAL_HD_MODEL:
            errors.append({"profile": "natural_multilingual_hd", "model": NATURAL_HD_MODEL, "kind": "disabled", "message": "Edge TTS / natural-multilingual-hd dinonaktifkan secara permanen."})
            continue

        if not candidates:
            continue

        url = URL_TMPL.format(model=cur_model)
        failed_for_model: set[str] = set()
        failed_kind_for_model: dict[str, str] = {}
        failed_at_for_model: dict[str, float] = {}
        warmed_profiles_for_model: set[str] = set()
        unwarmed_403_profiles: set[str] = set()
        transient_retry_count = 0
        retry_delays = (
            (retry_backoff_sec, max(retry_backoff_sec * 1.5, 25.0))
            if retry_backoff_sec > 0
            else (0.0, 0.0)
        )
        log(f"Trying model={cur_model} (Parallel Multi-Account Pool) for {len(pending_indices)} item(s) across profiles={candidates}")

        state_lock = threading.Lock()
        busy_wait_started: float | None = None
        max_busy_wait_sec = 90.0

        def _run_one_profile_bucket(prof: str, lock_handle: Any, chunk_indices: list[int], worker_slot: int = 0) -> bool:
            nonlocal final_model_used
            profile_dir = tts_dir / "profiles" / prof
            prof_succeeded_any = False
            browser = None
            chrome = None
            try:
                if worker_slot > 0:
                    time.sleep(worker_slot * 2.5)
                if not _cleanup_stale_chrome_locks(profile_dir):
                    msg = f"Profil '{prof}' sedang dibuka Chrome lain (skip tanpa mematikan sesi aktif)."
                    log(msg)
                    with state_lock:
                        errors.append({"profile": prof, "model": cur_model, "kind": "profile_in_use", "message": msg})
                        failed_for_model.add(prof)
                        failed_kind_for_model[prof] = "profile_in_use"
                        failed_at_for_model[prof] = time.monotonic()
                    return False

                with _PORT_ALLOC_LOCK:
                    port = find_free_port()
                log(f"[parallel] Launching Chrome profile='{prof}' on CDP port {port} for {len(chunk_indices)} item(s)...")
                chrome = subprocess.Popen(
                    _build_chrome_launch_args(profile_dir, port=port, url=url, window_size="1280,900"),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                with _TRACKED_CHROME_LOCK:
                    _TRACKED_CHROME_PROCS.append((chrome, profile_dir))
                with sync_playwright() as pw:
                    for _ in range(20):
                        time.sleep(0.8)
                        try:
                            browser = pw.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
                            if browser:
                                break
                        except Exception:
                            pass
                    if not browser:
                        with state_lock:
                            errors.append({"profile": prof, "model": cur_model, "kind": "cdp_failed", "message": "Gagal connect CDP ke Chrome"})
                            failed_for_model.add(prof)
                            failed_kind_for_model[prof] = "cdp_failed"
                            failed_at_for_model[prof] = time.monotonic()
                        return False

                    ctx = browser.contexts[0]
                    page = ctx.pages[0] if ctx.pages else ctx.new_page()

                    for pos_i, idx in enumerate(chunk_indices):
                        it = items[idx]
                        eff_voice = map_voice_for_model(it.get("voice", ""), cur_model)
                        eff_style = it.get("style", "") or ""
                        it_is_standup = _is_standup_item(it)
                        it_is_nar = _is_narrator_item(it)
                        sk = _spk_key(it, eff_voice)
                        out_wav = Path(it["out_wav"])
                        with state_lock:
                            cur_ref_f0 = speaker_ref_f0.get(sk)
                        log(f"Item {idx + 1}/{len(items)}: profile='{prof}', model='{cur_model}', voice='{eff_voice}', narrator={it_is_nar}, standup={it_is_standup}")
                        ok, err_kind, err_msg = synthesize_one_on_page(
                            page=page,
                            url=url,
                            text=it["text"],
                            voice=eff_voice,
                            style=eff_style,
                            out_wav=out_wav,
                            timeout_sec=75,
                            temperature=temperature,
                            is_narrator=it_is_nar,
                            is_standup=it_is_standup,
                            ref_f0=cur_ref_f0,
                            hard_refresh=hard_refresh,
                        )
                        is_auth_or_403_recoverable = (
                            err_kind in ("permission_transient", "auth_transient")
                            or (err_kind == "http_error" and any(c in (err_msg or "") for c in ("403", "401")))
                        )
                        should_warm = False
                        skipped_warm_for_failover = False
                        if not ok and is_auth_or_403_recoverable:
                            cfg_now = load_profiles_cfg(tts_dir)
                            info_now = cfg_now.get("profiles_info") or {}
                            with state_lock:
                                other_ready = [
                                    p for p in candidates
                                    if p != prof
                                    and p not in failed_for_model
                                    and (tts_dir / "profiles" / p).is_dir()
                                    and str((info_now.get(p) or {}).get("status") or "").lower() in ("", "ready")
                                ]
                                if other_ready and err_kind != "auth_transient":
                                    skipped_warm_for_failover = True
                                    if prof not in warmed_profiles_for_model:
                                        unwarmed_403_profiles.add(prof)
                                    log(
                                        f"Profile '{prof}' hit 403 ({err_kind}); skipping warm-up and failing over immediately "
                                        f"({len(other_ready)} other ready profile(s) available)."
                                    )
                                elif prof not in warmed_profiles_for_model:
                                    warmed_profiles_for_model.add(prof)
                                    unwarmed_403_profiles.discard(prof)
                                    should_warm = True
                        if should_warm:
                            w_ok, w_kind, w_msg = warmup_session_via_gemini_app(page, timeout_sec=35)
                            if w_ok:
                                log(f"Retrying AI Studio TTS once on profile '{prof}' after gemini.google.com/app warm-up...")
                                time.sleep(2.0)
                                ok, err_kind, err_msg = synthesize_one_on_page(
                                    page=page,
                                    url=url,
                                    text=it["text"],
                                    voice=eff_voice,
                                    style=eff_style,
                                    out_wav=out_wav,
                                    temperature=temperature,
                                    is_narrator=it_is_nar,
                                    is_standup=it_is_standup,
                                    ref_f0=cur_ref_f0,
                                    hard_refresh=True,
                                )
                            else:
                                log(f"Profile '{prof}' Gemini warm-up did not recover ({w_kind}): {w_msg}")
                                if w_kind == "needs_login":
                                    err_kind = "needs_login"
                                    err_msg = w_msg
                        if ok:
                            f0_ok = estimate_median_f0(out_wav)
                            prof_succeeded_any = True
                            with state_lock:
                                if f0_ok > 0.0:
                                    speaker_ref_f0.setdefault(sk, f0_ok)
                                if idx in pending_indices:
                                    pending_indices.remove(idx)
                                fresh_indices.append(idx)
                                final_model_used = cur_model
                                if prof not in profiles_used:
                                    profiles_used.append(prof)
                                profile_distribution[prof] = profile_distribution.get(prof, 0) + 1
                                item_meta[idx] = {
                                    "audio_path": str(out_wav),
                                    "duration_sec": wav_duration_sec(out_wav),
                                    "size_bytes": out_wav.stat().st_size,
                                    "cached": False,
                                    "profile_used": prof,
                                    "model_used": cur_model,
                                    "voice_used": eff_voice,
                                }
                            update_profile_status(tts_dir, prof, "ready", set_active=False)
                            if pos_i + 1 < len(chunk_indices) and cooldown_sec > 0:
                                time.sleep(cooldown_sec)
                        else:
                            log(f"Profile '{prof}' failed ({err_kind}): {err_msg}")
                            with state_lock:
                                errors.append({"profile": prof, "model": cur_model, "kind": err_kind, "message": err_msg})
                                failed_for_model.add(prof)
                                failed_kind_for_model[prof] = err_kind
                                failed_at_for_model[prof] = time.monotonic()
                            if err_kind in ("needs_login", "rate_limited", "tos_required", "oauth_unauthorized"):
                                mapped_st = (
                                    "needs_login"
                                    if err_kind in ("needs_login", "tos_required", "oauth_unauthorized")
                                    else err_kind
                                )
                                update_profile_status(tts_dir, prof, mapped_st, note=err_msg)
                            break
            except Exception as exc:
                err_txt = str(exc)[:200]
                log(f"Profile '{prof}' exception during synthesis: {err_txt}")
                with state_lock:
                    errors.append({"profile": prof, "model": cur_model, "kind": "playwright_error", "message": err_txt})
                    failed_for_model.add(prof)
                    failed_kind_for_model[prof] = "playwright_error"
                    failed_at_for_model[prof] = time.monotonic()
            finally:
                with _TRACKED_CHROME_LOCK:
                    _TRACKED_CHROME_PROCS[:] = [item for item in _TRACKED_CHROME_PROCS if item[0] is not chrome]
                _close_chrome_gracefully(browser, chrome, profile_dir)
                _release_profile_lock(lock_handle)
                if prof_succeeded_any:
                    advance_rr_cursor(tts_dir, prof)
            return prof_succeeded_any

        # Run all available unlocked profiles in parallel until pending_indices is empty or all fail
        while pending_indices:
            now_mono = time.monotonic()
            for rp in list(failed_for_model):
                rk = failed_kind_for_model.get(rp, "")
                if rk in TRANSIENT_ERR_KINDS and (now_mono - failed_at_for_model.get(rp, now_mono)) >= 45.0:
                    log(f"Mid-batch cooldown elapsed (45s+): releasing profile '{rp}' (was {rk}) back into pool")
                    failed_for_model.discard(rp)
                    failed_kind_for_model.pop(rp, None)
                    failed_at_for_model.pop(rp, None)

            eligible = [
                p for p in candidates
                if p not in failed_for_model and (tts_dir / "profiles" / p).is_dir()
            ]
            for p in candidates:
                if p not in failed_for_model and not (tts_dir / "profiles" / p).is_dir():
                    failed_for_model.add(p)
                    failed_kind_for_model[p] = "missing_dir"
                    failed_at_for_model[p] = time.monotonic()

            if not eligible:
                if unwarmed_403_profiles and pending_indices:
                    to_warm = [p for p in candidates if p in unwarmed_403_profiles]
                    unwarmed_403_profiles.clear()
                    if to_warm:
                        log(f"Other profiles unavailable; allowing 1x Gemini warm-up retry on {to_warm}...")
                        for wp in to_warm:
                            failed_for_model.discard(wp)
                            failed_kind_for_model.pop(wp, None)
                            failed_at_for_model.pop(wp, None)
                        continue
                recoverable = [p for p, k in failed_kind_for_model.items() if k in TRANSIENT_ERR_KINDS]
                if transient_retry_count < len(retry_delays) and pending_indices and recoverable:
                    delay_sec = retry_delays[transient_retry_count]
                    transient_retry_count += 1
                    log(
                        f"Transient failure on {recoverable} for model='{cur_model}'; "
                        f"retry {transient_retry_count}/{len(retry_delays)} after {delay_sec:.1f}s..."
                    )
                    for rp in recoverable:
                        failed_for_model.discard(rp)
                        failed_kind_for_model.pop(rp, None)
                        failed_at_for_model.pop(rp, None)
                    if delay_sec > 0:
                        time.sleep(delay_sec)
                    continue
                break

            # Claim up to max 3 free profiles simultaneously (staggered launch prevents hydration/403 bursts)
            n_pend = len(pending_indices)
            if requested_profile:
                desired_workers = 1
            elif n_pend <= 3:
                desired_workers = 1
            elif n_pend <= 6:
                desired_workers = min(2, len(eligible))
            else:
                desired_workers = min(3, len(eligible))

            acquired: list[tuple[str, Any]] = []
            for prof in eligible:
                if len(acquired) >= desired_workers:
                    break
                lh = _try_acquire_profile_lock(prof)
                if lh is not None:
                    acquired.append((prof, lh))

            if not acquired:
                # All eligible profiles are currently busy serving other concurrent videos -> poll cleanly
                if busy_wait_started is None:
                    busy_wait_started = time.monotonic()
                    log(f"All {len(eligible)} AI Studio profile(s) busy on another video; waiting for first free account...")
                if (time.monotonic() - busy_wait_started) < max_busy_wait_sec:
                    time.sleep(1.5)
                    continue
                log(f"Busy wait exceeded {max_busy_wait_sec:.0f}s; falling back to next TTS model.")
                errors.append({"profile": ",".join(eligible), "model": cur_model, "kind": "profiles_busy", "message": "Semua akun AI Studio sedang sibuk di video lain."})
                break

            busy_wait_started = None
            buckets = _partition_indices_for_profiles(list(pending_indices), items, len(acquired))
            # Release any extra profiles if fewer buckets were produced than acquired locks
            while len(acquired) > len(buckets):
                _, extra_lh = acquired.pop()
                _release_profile_lock(extra_lh)

            log(
                f"Dispatching {len(pending_indices)} item(s) across {len(acquired)} parallel profile(s): "
                + ", ".join(f"{p}({len(b)})" for (p, _), b in zip(acquired, buckets))
            )
            progressed_in_pass = False
            if len(acquired) == 1:
                prof, lh = acquired[0]
                progressed_in_pass = _run_one_profile_bucket(prof, lh, buckets[0], 0)
            else:
                with ThreadPoolExecutor(max_workers=len(acquired)) as pool:
                    futs = [
                        pool.submit(_run_one_profile_bucket, prof, lh, bkt, slot_i)
                        for slot_i, ((prof, lh), bkt) in enumerate(zip(acquired, buckets))
                    ]
                    for fut in as_completed(futs):
                        try:
                            if fut.result():
                                progressed_in_pass = True
                        except Exception as exc:
                            log(f"Parallel profile worker raised: {exc}")

            if not progressed_in_pass and len(failed_for_model) >= len(candidates):
                recoverable = [p for p, k in failed_kind_for_model.items() if k in TRANSIENT_ERR_KINDS]
                if transient_retry_count < len(retry_delays) and pending_indices and recoverable:
                    delay_sec = retry_delays[transient_retry_count]
                    transient_retry_count += 1
                    log(
                        f"Transient failure on {recoverable} for model='{cur_model}'; "
                        f"retry {transient_retry_count}/{len(retry_delays)} after {delay_sec:.1f}s..."
                    )
                    for rp in recoverable:
                        failed_for_model.discard(rp)
                        failed_kind_for_model.pop(rp, None)
                        failed_at_for_model.pop(rp, None)
                    if delay_sec > 0:
                        time.sleep(delay_sec)
                    continue
                break

    if pending_indices:
        needs_login = sorted({e["profile"] for e in errors if e.get("kind") == "needs_login"})
        hint = (
            f"Profil perlu login ulang manual via {tts_dir / 'start_gui_login.sh'}: {', '.join(needs_login)}"
            if needs_login
            else "Semua profil gagal atau terkena limit kuota sementara."
        )
        return {
            "ok": False,
            "completed": len(items) - len(pending_indices),
            "total": len(items),
            "pending_indices": pending_indices,
            "errors": errors,
            "hint": hint,
            "model_used": final_model_used,
            "profiles_used": profiles_used,
            "profile_distribution": profile_distribution,
            "results": [item_meta[i] for i in sorted(item_meta)],
        }

    return {
        "ok": True,
        "total": len(items),
        "model_used": final_model_used,
        "profiles_used": profiles_used,
        "profile_distribution": profile_distribution,
        "errors": errors,
        "results": [item_meta[i] for i in range(len(items))],
    }


def _normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return text.lower()


def _generate_totp(secret: str, digits: int = 6, period: int = 30) -> tuple[str, int]:
    cleaned = re.sub(r"[^A-Za-z2-7]", "", secret or "").upper()
    if not cleaned:
        return "", 0
    cleaned += "=" * ((8 - len(cleaned) % 8) % 8)
    try:
        key = base64.b32decode(cleaned)
    except Exception:
        return "", 0
    now = int(time.time())
    ctr = now // period
    rem = period - (now % period)
    mac = hmac.new(key, struct.pack(">Q", ctr), hashlib.sha1).digest()
    off = mac[-1] & 0x0F
    code = (struct.unpack(">I", mac[off : off + 4])[0] & 0x7FFFFFFF) % (10**digits)
    return str(code).zfill(digits), rem


def parse_account_input(raw: str) -> dict[str, str]:
    """Parse 'email|password|2fa', 'email----password----2fa', or 'email:password:2fa'."""
    s = (raw or "").strip().strip('"').strip("'")
    if "|" in s:
        parts = [p.strip() for p in s.split("|")]
    elif "----" in s:
        parts = [p.strip() for p in s.split("----")]
    elif ":" in s:
        parts = [p.strip() for p in s.split(":", 2)]
    else:
        parts = [s]

    email = parts[0] if len(parts) > 0 else ""
    password = parts[1] if len(parts) > 1 else ""
    totp = parts[2] if len(parts) > 2 else ""
    if email and "@" not in email and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]{2,63}", email):
        email = f"{email}@gmail.com"
    totp = re.sub(r"[\s\-\u200b\u200c\u200d\ufeff]+", "", totp or "").upper()
    return {"email": email, "password": password, "totp": totp}


def _detect_login_challenge(page, cur_url: str, body_text: str) -> tuple[str, str]:
    """Fail-fast detector for CAPTCHA / anti-bot / manual verification gates (never bypasses)."""
    low_url = (cur_url or "").lower()
    if "/signin/rejected" in low_url or "/rejected" in low_url:
        return "blocked_challenge", "Google menolak login otomatis (/signin/rejected). Silakan login manual lewat start_gui_login.sh."

    # Check visible reCAPTCHA iframe
    for sel in (
        "iframe[title*='reCAPTCHA' i]",
        "iframe[src*='recaptcha' i]",
    ):
        try:
            loc = page.locator(sel)
            for idx in range(min(loc.count(), 4)):
                if loc.nth(idx).is_visible(timeout=200):
                    return "captcha_required", "Google menampilkan CAPTCHA. Proses dihentikan; silakan selesaikan login manual lewat start_gui_login.sh."
        except Exception:
            pass

    is_safe_screen = (
        "/challenge/selection" in low_url
        or "gds.google.com" in low_url
        or "google authenticator" in body_text
        or "make sure that you can always sign in" in body_text
        or "pastikan anda selalu dapat login" in body_text
        or "set a home address" in body_text
        or "tetapkan alamat rumah" in body_text
    )
    if not is_safe_screen:
        for kw, kind, msg in (
            ("browser or app may not be secure", "blocked_challenge", "Google menampilkan 'This browser or app may not be secure'. Silakan login manual lewat start_gui_login.sh."),
            ("browser atau aplikasi ini mungkin tidak aman", "blocked_challenge", "Google menampilkan peringatan keamanan browser. Silakan login manual lewat start_gui_login.sh."),
            ("i'm not a robot", "captcha_required", "Google menampilkan CAPTCHA. Silakan login manual lewat start_gui_login.sh."),
            ("saya bukan robot", "captcha_required", "Google menampilkan CAPTCHA. Silakan login manual lewat start_gui_login.sh."),
            ("something unusual about your activity", "blocked_challenge", "Google mendeteksi aktivitas tidak biasa. Silakan login manual lewat start_gui_login.sh."),
            ("aktivitas yang tidak biasa", "blocked_challenge", "Google mendeteksi aktivitas tidak biasa. Silakan login manual lewat start_gui_login.sh."),
            ("unusual activity", "blocked_challenge", "Google mendeteksi aktivitas tidak biasa. Silakan login manual lewat start_gui_login.sh."),
            ("confirm your recovery phone number", "verification_required", "Google meminta konfirmasi nomor telepon pemulihan. Silakan login manual lewat start_gui_login.sh."),
            ("konfirmasikan nomor telepon pemulihan", "verification_required", "Google meminta konfirmasi nomor telepon pemulihan. Silakan login manual lewat start_gui_login.sh."),
            ("confirm the phone number", "verification_required", "Google meminta konfirmasi nomor telepon. Silakan login manual lewat start_gui_login.sh."),
            ("konfirmasi nomor telepon", "verification_required", "Google meminta konfirmasi nomor telepon. Silakan login manual lewat start_gui_login.sh."),
            ("verify your identity", "verification_required", "Google meminta verifikasi identitas tambahan (HP/QR). Silakan login manual lewat start_gui_login.sh."),
            ("verifikasi identitas", "verification_required", "Google meminta verifikasi identitas tambahan. Silakan login manual lewat start_gui_login.sh."),
            ("scan the qr code", "verification_required", "Google meminta pindai QR. Silakan login manual lewat start_gui_login.sh."),
            ("pindai kode qr", "verification_required", "Google meminta pindai QR. Silakan login manual lewat start_gui_login.sh."),
            ("g.co/verify", "verification_required", "Google meminta verifikasi perangkat (g.co/verify). Silakan login manual lewat start_gui_login.sh."),
            ("google couldn't verify this account", "blocked_challenge", "Google tidak dapat memverifikasi kepemilikan akun. Silakan login manual lewat start_gui_login.sh."),
            ("tidak dapat memverifikasi bahwa akun ini milik", "blocked_challenge", "Google tidak dapat memverifikasi kepemilikan akun. Silakan login manual lewat start_gui_login.sh."),
            ("try again later or use account recovery", "blocked_challenge", "Google meminta pemulihan akun. Silakan login manual lewat start_gui_login.sh."),
            ("gunakan pemulihan akun", "blocked_challenge", "Google meminta pemulihan akun. Silakan login manual lewat start_gui_login.sh."),
            ("too many failed attempts", "blocked_challenge", "Terlalu banyak percobaan login gagal. Silakan login manual lewat start_gui_login.sh."),
            ("couldn't sign you in", "blocked_challenge", "Google tidak dapat melanjutkan sign-in otomatis. Silakan login manual lewat start_gui_login.sh."),
            ("tidak dapat masuk", "blocked_challenge", "Google tidak dapat melanjutkan sign-in otomatis. Silakan login manual lewat start_gui_login.sh."),
        ):
            if kw in body_text:
                return kind, msg
    return "", ""


def run_login_account(
    tts_dir: Path,
    email: str,
    password: str,
    totp_secret: str = "",
    profile_name: str = "",
    use_vnc: bool = False,
) -> dict[str, Any]:
    """
    Sign in to Google AI Studio with user-provided credentials and save persistent Chrome profile.
    If use_vnc=True, launches Chrome inside live noVNC display :99 so the user can watch the login
    and immediately take over manually if Google shows a CAPTCHA or verification prompt.
    """
    sys.path.insert(0, str(tts_dir))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from auto_login import click_dismiss_button, select_google_authenticator_option
    import vnc_helper

    email = (email or "").strip()
    password = (password or "").strip()
    totp_secret = re.sub(r"[\s\-\u200b\u200c\u200d\ufeff]+", "", totp_secret or "").upper()
    if not email or not password:
        return {"ok": False, "status": "invalid_input", "error": "Email dan password wajib diisi."}

    cfg = load_profiles_cfg(tts_dir)
    if not profile_name:
        local_part = re.sub(r"[^a-zA-Z0-9_-]+", "_", email.split("@")[0]).strip("_")
        if local_part in cfg["profiles"]:
            profile_name = local_part
        else:
            profile_name = local_part or "akun_baru"
    else:
        profile_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", profile_name.strip()).strip("_")

    profile_dir = tts_dir / "profiles" / profile_name
    profile_dir.mkdir(parents=True, exist_ok=True)

    chrome_env = os.environ.copy()
    if use_vnc:
        vnc_state = vnc_helper.ensure_vnc_display(profile=profile_name, email=email, mode="login_auto", tts_dir=tts_dir)
        if not vnc_state.get("active"):
            return {"ok": False, "status": "vnc_failed", "error": "Gagal menyalakan layar live noVNC."}
        chrome_env["DISPLAY"] = vnc_helper.DISPLAY

    port = find_free_port()
    target_url = URL_TMPL.format(model="gemini-3.8-flash-tts")
    login_url = "https://accounts.google.com/ServiceLogin?continue=https%3A%2F%2Faistudio.google.com%2Fgenerate-speech%3Fmodel%3Dgemini-3.8-flash-tts"

    log(f"Starting login for '{email}' into profile '{profile_name}' on CDP port {port} (use_vnc={use_vnc})...")
    chrome = subprocess.Popen(
        _build_chrome_launch_args(
            profile_dir,
            port=port,
            window_size="1260,760",
            window_pos="10,10",
            extra_args=("--disable-popup-blocking",),
        ),
        env=chrome_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=use_vnc,
    )
    if use_vnc:
        vnc_helper.attach_chrome_pid(chrome.pid, profile=profile_name, email=email, mode="login_auto")

    keep_vnc_open = False

    def _handover(status_code: str, msg: str) -> dict[str, Any]:
        nonlocal keep_vnc_open
        if use_vnc:
            keep_vnc_open = True
            vnc_helper.attach_chrome_pid(chrome.pid, profile=profile_name, email=email, mode="manual_takeover")
            return {
                "ok": False,
                "status": status_code,
                "needs_manual": True,
                "vnc_active": True,
                "vnc_url": vnc_helper.VNC_REL_URL,
                "vnc_public_url": vnc_helper.VNC_PUBLIC_URL,
                "profile": profile_name,
                "email": email,
                "error": msg,
            }
        return {
            "ok": False,
            "status": status_code,
            "profile": profile_name,
            "email": email,
            "error": msg,
            "manual_login_script": str(tts_dir / "start_gui_login.sh"),
        }

    browser = None
    try:
        with sync_playwright() as pw:
            browser = None
            for _ in range(18):
                time.sleep(0.8)
                try:
                    browser = pw.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
                    if browser:
                        break
                except Exception:
                    pass
            if not browser:
                return _handover("cdp_failed", "Gagal terhubung ke Chrome CDP. Anda bisa lanjut login manual lewat layar noVNC.")

            ctx = browser.contexts[0] if browser.contexts else browser.new_context()
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            page.goto(login_url, wait_until="domcontentloaded", timeout=45000)
            time.sleep(3.0)

            deadline = time.time() + 120
            email_tries = 0
            pw_tries = 0
            totp_tries = 0
            try_another_clicks = 0
            recovery_cancel_attempts = 0
            gds_skip_attempts = 0
            last_action = 0.0

            while time.time() < deadline:
                cur_url = page.url or ""
                body_raw = page.inner_text("body") if page.locator("body").count() > 0 else ""
                body_text = _normalize_text(body_raw)

                # Success: landed on AI Studio
                if "aistudio.google.com" in cur_url and "accounts.google.com" not in cur_url and "gds.google.com" not in cur_url:
                    time.sleep(3.0)
                    cfg = load_profiles_cfg(tts_dir)
                    if profile_name not in cfg["profiles"]:
                        cfg["profiles"].append(profile_name)
                    info = cfg.setdefault("profiles_info", {})
                    prev = info.get(profile_name, {})
                    info[profile_name] = {
                        **prev,
                        "email": email,
                        "created_at": prev.get("created_at") or datetime.datetime.now().isoformat(),
                        "last_used": prev.get("last_used"),
                        "status": "ready",
                        "last_note": "Login sukses",
                    }
                    cfg["active_profile"] = profile_name
                    save_profiles_cfg(tts_dir, cfg)
                    return {
                        "ok": True,
                        "status": "ready",
                        "vnc_active": False,
                        "profile": profile_name,
                        "email": email,
                        "active_profile": profile_name,
                        "message": f"Login berhasil dan profil '{profile_name}' aktif untuk AI Studio TTS.",
                    }

                # Immediate handover on CAPTCHA / security block (never bypass or wait out)
                chk_kind, chk_msg = _detect_login_challenge(page, cur_url, body_text)
                if chk_kind:
                    return _handover(
                        chk_kind,
                        f"{chk_msg} Layar Chrome tetap terbuka di noVNC — silakan selesaikan langsung lalu klik 'Selesai & Simpan Profil'.",
                    )

                # Auth errors
                if any(k in body_text for k in ("wrong password", "sandi salah", "password was changed", "sandi diubah")):
                    return _handover("wrong_password", "Password salah. Anda bisa langsung ketik password yang benar di layar noVNC.")
                if any(k in body_text for k in ("your account has been disabled", "akun anda telah dinonaktifkan")):
                    return _handover("account_disabled", "Akun Google dinonaktifkan.")
                if any(k in body_text for k in (
                    "couldn't find your google account",
                    "couldn't find this account",
                    "tidak dapat menemukan akun google anda",
                    "tidak dapat menemukan akun ini",
                    "wrong email",
                    "gagal menemukan akun",
                    "enter a valid email",
                    "masukkan email atau nomor telepon yang valid",
                )):
                    return _handover("account_not_found", "Akun Google tidak ditemukan. Periksa email di layar noVNC.")

                # 2FA selection screen
                totp_visible = False
                try:
                    totp_visible = page.locator("input[type='tel'], input[name='totpPin'], #totpPin").first.is_visible(timeout=250)
                except Exception:
                    pass
                is_selection = (
                    "/challenge/selection" in cur_url
                    or "choose how you want to sign in" in body_text
                    or "pilih cara anda ingin login" in body_text
                    or ("google authenticator" in body_text and not totp_visible)
                )
                if is_selection:
                    if select_google_authenticator_option(page, log_func=log):
                        time.sleep(3.0)
                        continue

                # 2FA TOTP input
                if totp_visible and totp_tries < 4 and time.time() - last_action > 4:
                    if not totp_secret:
                        return _handover(
                            "totp_required",
                            "Akun meminta kode 2FA Authenticator tetapi 2fa_secret tidak diisi. Masukkan kode 2FA langsung di layar noVNC.",
                        )
                    code, rem = _generate_totp(totp_secret)
                    if not code:
                        return _handover("invalid_totp", "Format 2FA secret tidak valid. Masukkan kode 2FA langsung di layar noVNC.")
                    if rem <= 4:
                        time.sleep(rem + 1)
                        code, rem = _generate_totp(totp_secret)
                    log(f"Submitting 2FA TOTP code for '{email}' (attempt {totp_tries + 1}/4)...")
                    totp_el = page.locator("input[type='tel'], input[name='totpPin'], #totpPin").first
                    totp_el.click()
                    totp_el.fill("")
                    totp_el.press_sequentially(code, delay=45)
                    page.keyboard.press("Enter")
                    time.sleep(0.5)
                    nxt = page.locator("#totpNext, button:has-text('Next'), button:has-text('Selanjutnya'), button:has-text('Berikutnya')").first
                    if nxt.is_visible(timeout=400):
                        nxt.click()
                    totp_tries += 1
                    last_action = time.time()
                    time.sleep(4.0)
                    continue

                # "Try another way"
                if "/challenge/selection" not in cur_url and "/challenge/totp" not in cur_url and try_another_clicks < 2:
                    ta_btn = page.locator("button:has-text('Try another way'), button:has-text('Coba cara lain'), a:has-text('Try another way'), a:has-text('Coba cara lain')")
                    if ta_btn.count() > 0 and ta_btn.first.is_visible(timeout=250):
                        try_another_clicks += 1
                        ta_btn.first.click()
                        time.sleep(3.0)
                        continue

                # Email input
                email_el = page.locator("input[type='email'], input[id='identifierId'], input[name='identifier']").first
                if email_el.is_visible(timeout=300) and email_tries < 3 and time.time() - last_action > 5:
                    log(f"Filling email for '{email}' (attempt {email_tries + 1}/3)...")
                    email_el.click()
                    email_el.fill("")
                    email_el.press_sequentially(email, delay=40)
                    page.keyboard.press("Enter")
                    time.sleep(0.5)
                    nxt = page.locator("#identifierNext, button:has-text('Next'), button:has-text('Selanjutnya'), button:has-text('Berikutnya')").first
                    if nxt.is_visible(timeout=400):
                        nxt.click()
                    email_tries += 1
                    last_action = time.time()
                    time.sleep(3.5)
                    continue

                # Password input
                pw_el = page.locator("input[type='password'], input[name='password'], input[name='Passwd']").first
                if pw_el.is_visible(timeout=300) and pw_tries < 3 and time.time() - last_action > 5:
                    log(f"Filling password for '{email}' (attempt {pw_tries + 1}/3)...")
                    pw_el.click()
                    pw_el.fill("")
                    pw_el.press_sequentially(password, delay=40)
                    page.keyboard.press("Enter")
                    time.sleep(0.5)
                    nxt = page.locator("#passwordNext, button:has-text('Next'), button:has-text('Selanjutnya'), button:has-text('Berikutnya')").first
                    if nxt.is_visible(timeout=400):
                        nxt.click()
                    pw_tries += 1
                    last_action = time.time()
                    time.sleep(4.0)
                    continue

                # Post-login optional prompts (aligned with browser_login.py)
                if "make sure that you can always sign in" in body_text or "pastikan anda selalu dapat login" in body_text or "recovery info" in body_text:
                    recovery_cancel_attempts += 1
                    if recovery_cancel_attempts <= 2:
                        if click_dismiss_button(page, ["Cancel", "Batal", "Not now", "Lain kali", "Bukan sekarang"], log_func=log):
                            time.sleep(2.5)
                            continue
                    page.goto(target_url, wait_until="domcontentloaded", timeout=30000)
                    time.sleep(3.0)
                    continue

                if "gds.google.com" in cur_url or "set a home address" in body_text or "tetapkan alamat rumah" in body_text:
                    gds_skip_attempts += 1
                    if gds_skip_attempts <= 2:
                        if click_dismiss_button(page, ["Skip", "Lewati", "Not now", "Lain kali", "Cancel", "Batal", "No thanks"], log_func=log):
                            time.sleep(2.5)
                            continue
                    page.goto(target_url, wait_until="domcontentloaded", timeout=30000)
                    time.sleep(3.0)
                    continue

                if click_dismiss_button(
                    page,
                    ["Skip", "Lewati", "Cancel", "Batal", "Not now", "Lain kali", "I agree", "Saya setuju", "Confirm", "Konfirmasi", "Done", "Selesai", "Continue"],
                    log_func=log,
                ):
                    time.sleep(2.5)
                    continue

                time.sleep(1.2)

            return _handover(
                "timeout",
                "Login otomatis belum selesai dalam 120 detik. Selesaikan langsung di layar noVNC lalu klik 'Selesai & Simpan Profil'.",
            )
    finally:
        if not keep_vnc_open:
            _close_chrome_gracefully(browser, chrome, profile_dir)
            if use_vnc:
                vnc_helper.stop_vnc(tts_dir=tts_dir)


def run_check_profiles(tts_dir: Path, requested_profile: str = "") -> dict[str, Any]:
    """
    Open each Chrome profile against https://aistudio.google.com/generate-speech?model=gemini-3.8-flash-tts
    and verify whether the Google session is still actively logged in (not redirected to accounts.google.com
    and showing the AI Studio Generate Speech workspace).
    """
    cfg = load_profiles_cfg(tts_dir)
    all_profs = list(cfg["profiles"])
    if requested_profile:
        if requested_profile not in all_profs:
            return {"ok": False, "error": f"Profil '{requested_profile}' tidak ditemukan."}
        targets = [requested_profile]
    else:
        targets = all_profs

    if not targets:
        return {"ok": True, "results": [], "active_profile": "", "profiles": []}

    url = URL_TMPL.format(model="gemini-3.8-flash-tts")
    results: list[dict[str, Any]] = []

    for prof in targets:
        profile_dir = tts_dir / "profiles" / prof
        if not profile_dir.is_dir():
            results.append({"profile": prof, "logged_in": False, "status": "needs_login", "note": "Folder profil tidak ada"})
            continue

        if not _cleanup_stale_chrome_locks(profile_dir):
            results.append({"profile": prof, "logged_in": True, "status": "ready", "note": "Profil sedang dibuka Chrome aktif"})
            continue

        port = find_free_port()
        log(f"Checking login status for profile '{prof}' on CDP port {port}...")
        chrome = subprocess.Popen(
            _build_chrome_launch_args(profile_dir, port=port, url=url, window_size="1280,800"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with _TRACKED_CHROME_LOCK:
            _TRACKED_CHROME_PROCS.append((chrome, profile_dir))
        logged_in = False
        status = "needs_login"
        final_url = ""
        detected_email = ""
        try:
            pref_file = profile_dir / "Default" / "Preferences"
            if pref_file.is_file():
                pref_data = json.loads(pref_file.read_text(encoding="utf-8", errors="ignore"))
                acct_info = pref_data.get("account_info")
                if isinstance(acct_info, list) and acct_info and isinstance(acct_info[0], dict):
                    detected_email = str(acct_info[0].get("email") or "").strip()
        except Exception:
            pass
        note = "Sesi belum login"
        browser = None
        oauth_unauth = {"hit": False}
        try:
            with sync_playwright() as pw:
                for _ in range(18):
                    time.sleep(0.6)
                    try:
                        browser = pw.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
                        if browser:
                            break
                    except Exception:
                        pass
                if not browser:
                    status = "error"
                    note = "Gagal terhubung ke Chrome CDP saat pengecekan"
                else:
                    ctx = browser.contexts[0] if browser.contexts else browser.new_context()
                    page = ctx.pages[0] if ctx.pages else ctx.new_page()

                    def _on_check_resp(resp) -> None:
                        try:
                            if resp.status == 401 and "GenerateAccessToken" in (resp.url or ""):
                                if "unauthorized_client" in (resp.text() or "").lower():
                                    oauth_unauth["hit"] = True
                        except Exception:
                            pass

                    try:
                        page.on("response", _on_check_resp)
                    except Exception:
                        pass
                    if "aistudio.google.com" not in (page.url or "") and "accounts.google.com" not in (page.url or ""):
                        page.goto(url, wait_until="domcontentloaded", timeout=35000)

                    deadline = time.time() + 26
                    accounts_hits = 0
                    signin_cta_hits = 0
                    speech_landed_at: float | None = None
                    while time.time() < deadline:
                        final_url = page.url or ""
                        low_url = final_url.lower()
                        if "accounts.google.com" in low_url:
                            speech_landed_at = None
                            accounts_hits += 1
                            if accounts_hits >= 3:
                                logged_in = False
                                status = "needs_login"
                                note = "Dialihkan ke halaman login Google (sesi habis / belum login)"
                                break
                            time.sleep(1.0)
                            continue
                        accounts_hits = 0

                        if "aistudio.google.com/generate-speech" in low_url:
                            if speech_landed_at is None:
                                speech_landed_at = time.time()
                            probe = page.evaluate(
                                """() => {
                                    const hasTextarea = Boolean(document.querySelector('textarea[aria-label="Speech block text"]'));
                                    const bodyTxt = (document.body?.innerText || '');
                                    const bodyLow = bodyTxt.toLowerCase();
                                    const hasTosGate = bodyLow.includes('welcome to google ai studio') && (
                                        bodyLow.includes('i acknowledge that i am at least 18 years old') ||
                                        bodyLow.includes('the fastest way to build with gemini')
                                    );
                                    const hasKeyOff = Array.from(document.querySelectorAll('button, mat-icon')).some(
                                        el => (el.innerText || '').trim() === 'key_off' && el.offsetParent !== null
                                    );
                                    const hasCreateDialog = bodyTxt.includes('Create new dialog');
                                    const hasRunBtn = Array.from(document.querySelectorAll('button')).some(
                                        b => b.offsetParent !== null && (b.innerText || '').trim().startsWith('Run')
                                    );
                                    const hasSignInCta = Array.from(document.querySelectorAll('a, button')).some(el => {
                                        const t = (el.innerText || '').trim().toLowerCase();
                                        return (t === 'sign in' || t === 'sign in to google ai studio') && el.offsetParent !== null;
                                    });
                                    // Try to extract signed-in email from Google Account button aria-label
                                    let email = '';
                                    for (const el of document.querySelectorAll('[aria-label*="@"]')) {
                                        const m = (el.getAttribute('aria-label') || '').match(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}/);
                                        if (m) { email = m[0]; break; }
                                    }
                                    return { hasTextarea, hasTosGate, hasKeyOff, hasCreateDialog, hasRunBtn, hasSignInCta, email };
                                }"""
                            )
                            if probe.get("email"):
                                detected_email = probe["email"]
                            if probe.get("hasTosGate"):
                                logged_in = False
                                status = "needs_login"
                                note = "Akun belum klik centang persetujuan 'Welcome to Google AI Studio' (18+) via noVNC"
                                break
                            if oauth_unauth["hit"] and (not probe.get("hasTextarea") or probe.get("hasKeyOff")):
                                logged_in = False
                                status = "needs_login"
                                note = "Login Google aktif tapi OAuth AI Studio ditolak (401 unauthorized_client / key_off). Perlu otorisasi ulang via noVNC."
                                break
                            # Allow async ToS modal & GenerateAccessToken RPC (~3.5s) to settle before declaring ready
                            settled = (time.time() - speech_landed_at) >= 3.5
                            if settled and (probe.get("hasTextarea") or probe.get("hasCreateDialog") or probe.get("hasRunBtn")):
                                logged_in = True
                                status = "ready"
                                note = "Login aktif di AI Studio Generate Speech (Gemini 3.8)"
                                break
                            if probe.get("hasSignInCta"):
                                signin_cta_hits += 1
                                if signin_cta_hits >= 3:
                                    logged_in = False
                                    status = "needs_login"
                                    note = "Halaman AI Studio menampilkan tombol Sign In (belum login)"
                                    break
                            else:
                                signin_cta_hits = 0
                        time.sleep(1.0)

                    # Final URL check if loop reached deadline
                    if not logged_in and status != "error" and "aistudio.google.com/generate-speech" in (final_url or "").lower():
                        if "accounts.google.com" not in final_url.lower():
                            # Wait check for explicit sign-in CTA or ToS/OAuth gate
                            final_blk = {"hasSignin": False, "hasTos": False, "hasTa": False}
                            try:
                                final_blk = page.evaluate(
                                    """() => {
                                        const bl = (document.body?.innerText || '').toLowerCase();
                                        const hasSignin = Array.from(document.querySelectorAll('a, button')).some(el => {
                                            const t = (el.innerText || '').trim().toLowerCase();
                                            return (t === 'sign in' || t === 'sign in to google ai studio') && el.offsetParent !== null;
                                        });
                                        const hasTos = bl.includes('welcome to google ai studio') && bl.includes('i acknowledge');
                                        const hasTa = Boolean(document.querySelector('textarea[aria-label="Speech block text"]'));
                                        return { hasSignin, hasTos, hasTa };
                                    }"""
                                )
                            except Exception:
                                pass
                            if final_blk.get("hasTos"):
                                logged_in = False
                                status = "needs_login"
                                note = "Akun belum klik centang persetujuan 'Welcome to Google AI Studio' (18+) via noVNC"
                            elif oauth_unauth["hit"] and not final_blk.get("hasTa"):
                                logged_in = False
                                status = "needs_login"
                                note = "OAuth AI Studio ditolak (401 unauthorized_client / key_off). Perlu otorisasi ulang via noVNC."
                            elif not final_blk.get("hasSignin"):
                                logged_in = True
                                status = "ready"
                                note = "Login aktif (masuk ke aistudio.google.com/generate-speech)"
        finally:
            with _TRACKED_CHROME_LOCK:
                _TRACKED_CHROME_PROCS[:] = [item for item in _TRACKED_CHROME_PROCS if item[0] is not chrome]
            _close_chrome_gracefully(browser, chrome, profile_dir)

        # Persist checked status into profiles.json
        cfg_now = load_profiles_cfg(tts_dir)
        info = cfg_now.setdefault("profiles_info", {})
        prev = info.get(prof, {"created_at": datetime.datetime.now().isoformat()})
        prev["status"] = status
        prev["last_checked"] = datetime.datetime.now().isoformat()
        prev["last_note"] = note
        if detected_email and not prev.get("email"):
            prev["email"] = detected_email
        info[prof] = prev
        save_profiles_cfg(tts_dir, cfg_now)

        results.append(
            {
                "profile": prof,
                "logged_in": logged_in,
                "status": status,
                "email": prev.get("email", ""),
                "url": final_url,
                "note": note,
            }
        )

    return {
        "ok": True,
        "checked_count": len(results),
        "results": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AI Studio TTS isolated worker")
    ap.add_argument("--tts-dir", default=str(DEFAULT_TTS_DIR))
    ap.add_argument("--mode", choices=("batch", "login", "check"), default="batch")
    ap.add_argument("--use-vnc", action="store_true", help="Run login Chrome inside live noVNC display :99")
    ap.add_argument("--job-json", required=True, help="Path to JSON job spec")
    args = ap.parse_args()

    tts_dir = Path(args.tts_dir)
    job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))

    if args.mode in ("login", "check"):
        LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
        with LOCK_FILE.open("w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                if args.mode == "login":
                    res = run_login_account(
                        tts_dir=tts_dir,
                        email=job.get("email", ""),
                        password=job.get("password", ""),
                        totp_secret=job.get("totp_secret", ""),
                        profile_name=job.get("profile_name", ""),
                        use_vnc=bool(args.use_vnc or job.get("use_vnc", False)),
                    )
                else:
                    res = run_check_profiles(
                        tts_dir=tts_dir,
                        requested_profile=job.get("profile_name", ""),
                    )
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    else:
        # Parallel batch mode: uses fine-grained per-profile OS flock locks instead of 1 global lock
        res = run_batch_with_profiles(
            tts_dir=tts_dir,
            items=job["items"],
            model=job.get("model", "gemini-3.8-flash-tts"),
            requested_profile=job.get("profile", ""),
            cooldown_sec=float(job.get("cooldown_sec", 3.0)),
            fallback_to_25=bool(job.get("fallback_to_25", True)),
            strict_model=bool(job.get("strict_model", False)),
            lock_model_across_batch=bool(job.get("lock_model_across_batch", True)),
            temperature=float(job.get("temperature", 0.18)),
            max_items_per_profile=int(job.get("max_items_per_profile", 20)),
            fallback_to_natural_hd=False,
            retry_backoff_sec=float(job.get("retry_backoff_sec", 15.0)),
            fallback_to_9route=bool(job.get("fallback_to_9route", True)),
            hard_refresh=bool(job.get("hard_refresh", True)),
        )

    print(json.dumps(res, ensure_ascii=False))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
