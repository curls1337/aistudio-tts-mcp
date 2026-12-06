#!/usr/bin/env python3
"""
Audio Studio v2 for Video Remotion Studio:
1. init-sfx      : Download CC0 studio Foley/SFX + synthesize rich stereo BGM & ambience beds -> 50 mastered 44.1kHz Stereo WAVs + catalog.json.
2. concat-dialog : Stitch multi-speaker dialog clips with optional character FX (ghost/phone/cabin/radio) + emit frame-accurate dialogue_timeline.json.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
import urllib.request
import wave
from pathlib import Path
from typing import Any
import numpy as np

SR = 44100
WYZOWL_BASE = "https://raw.githubusercontent.com/wyzowl/sfx-kit/main/sounds"
SOUNDCN_BASE = "https://raw.githubusercontent.com/kapishdima/soundcn/main/assets"


# ---------------------------------------------------------------------------
# Low-level Stereo PCM & FFmpeg Helpers
# ---------------------------------------------------------------------------

def to_stereo(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=1)
    if arr.shape[1] == 1:
        return np.repeat(arr, 2, axis=1)
    return arr[:, :2]


def write_stereo_wav(path: Path, samples: np.ndarray, sr: int = SR) -> None:
    st = to_stereo(samples)
    st = np.clip(st, -0.96, 0.96)
    pcm = (st * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def read_audio_stereo(path: Path, sr: int = SR) -> np.ndarray:
    """Decode any audio file (.wav/.ogg/.mp3) to normalized float32 stereo (N, 2) via ffmpeg."""
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(path),
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(sr),
            "pipe:1",
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    arr = np.frombuffer(proc.stdout, dtype=np.float32)
    if len(arr) < 2:
        return np.zeros((int(sr * 0.2), 2), dtype=np.float32)
    n = (len(arr) // 2) * 2
    return arr[:n].reshape(-1, 2).copy()


def peak_master(st: np.ndarray, target_peak: float = 0.84, trim_silence: bool = True) -> np.ndarray:
    st = to_stereo(st)
    if len(st) == 0:
        return np.zeros((int(SR * 0.2), 2), dtype=np.float32)
    if trim_silence:
        mag = np.max(np.abs(st), axis=1)
        idx = np.where(mag > 0.0015)[0]
        if len(idx) > 0:
            s0 = max(0, int(idx[0]) - int(SR * 0.006))
            s1 = min(len(st), int(idx[-1]) + int(SR * 0.025))
            st = st[s0:s1]
    peak = float(np.max(np.abs(st)))
    if peak > 1e-6:
        st = st * (target_peak / peak)
    # Soft saturation safety + micro fade edges so zero clicks
    st = np.tanh(st * 1.05) / np.tanh(1.05)
    fade_in = min(int(SR * 0.004), len(st) // 6)
    fade_out = min(int(SR * 0.010), len(st) // 4)
    if fade_in > 1:
        st[:fade_in] *= np.linspace(0.0, 1.0, fade_in)[:, None]
    if fade_out > 1:
        st[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)[:, None]
    return st


def apply_ffmpeg_fx_stereo(st: np.ndarray, af: str) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="sfx_fx_") as td:
        src = Path(td) / "in.wav"
        dst = Path(td) / "out.wav"
        write_stereo_wav(src, st)
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-af", af, "-ac", "2", "-ar", str(SR), "-c:a", "pcm_s16le", str(dst)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return read_audio_stereo(dst)


def place_clip(canvas: np.ndarray, clip: np.ndarray, onset_sec: float, gain: float = 1.0, pan: float = 0.0) -> None:
    """Mix clip into stereo canvas at onset_sec with stereo pan (-1..+1)."""
    st = to_stereo(clip)
    idx = max(0, int(round(onset_sec * SR)))
    end = min(len(canvas), idx + len(st))
    if end <= idx:
        return
    lg = math.sqrt(max(0.0, 0.5 * (1.0 - pan))) * gain
    rg = math.sqrt(max(0.0, 0.5 * (1.0 + pan))) * gain
    chunk = st[:end - idx]
    canvas[idx:end, 0] += chunk[:, 0] * lg
    canvas[idx:end, 1] += chunk[:, 1] * rg


def biquad_lowpass(x: np.ndarray, cutoff_hz: float, sr: int = SR) -> np.ndarray:
    """Fast stereo lowpass via FFmpeg (avoids slow Python loops on long beds)."""
    st = to_stereo(x)
    if len(st) < 4096:
        alpha = min(0.99, max(0.002, (2.0 * math.pi * cutoff_hz) / (2.0 * math.pi * cutoff_hz + sr)))
        out = np.empty_like(st)
        acc0 = 0.0
        acc1 = 0.0
        l0 = st[:, 0]
        l1 = st[:, 1]
        for i in range(len(st)):
            acc0 += alpha * (l0[i] - acc0)
            acc1 += alpha * (l1[i] - acc1)
            out[i, 0] = acc0
            out[i, 1] = acc1
        return out
    return apply_ffmpeg_fx_stereo(st, f"lowpass=f={cutoff_hz:.1f}")


def make_seamless_loop(st_with_tail: np.ndarray, loop_sec: float, target_lufs: float = -18.5) -> np.ndarray:
    """Equal-power crossfade overlap tail onto head + EBU R128 loudness leveling for loops."""
    st = to_stereo(st_with_tail)
    n_loop = int(round(loop_sec * SR))
    if len(st) > n_loop + int(SR * 0.2):
        ov = min(int(SR * 1.0), len(st) - n_loop)
        t = np.linspace(0.0, math.pi / 2.0, ov)[:, None]
        head_w = np.sin(t)
        tail_w = np.cos(t)
        core = st[:n_loop].copy()
        core[:ov] = core[:ov] * head_w + st[n_loop:n_loop + ov] * tail_w
    else:
        core = st[:n_loop].copy()
        ov = int(SR * 0.04)
        core[:ov] *= np.linspace(0.0, 1.0, ov)[:, None]
        core[-ov:] *= np.linspace(1.0, 0.0, ov)[:, None]

    return apply_ffmpeg_fx_stereo(core, f"highpass=f=28,loudnorm=I={target_lufs}:TP=-1.5:LRA=9")


def download_cc0(rel_url: str, dest: Path, cache_dir: Path) -> Path | None:
    cache_name = rel_url.replace("https://", "").replace("/", "__")
    cached = cache_dir / cache_name
    if cached.is_file() and cached.stat().st_size > 256:
        return cached
    try:
        subprocess.run(
            ["curl", "-4", "-fsSL", "--max-time", "15", "-A", "DevCurlAudioBot/2.0", "-o", str(cached), rel_url],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if cached.is_file() and cached.stat().st_size > 256:
            return cached
        return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Musical Synthesis Helpers for 5 Modern Stereo BGM Beds & 5 Stereo Ambiences
# ---------------------------------------------------------------------------

def synth_warm_note(freq: float, dur: float, mode: str = "rhodes", rng: np.random.Generator | None = None) -> np.ndarray:
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    if mode == "rhodes":
        mod = np.sin(2 * math.pi * freq * 2.0 * t) * np.exp(-t * 6.5) * 0.6
        tone = (
            np.sin(2 * math.pi * freq * t + mod) * 0.65
            + np.sin(2 * math.pi * freq * 2.0 * t) * 0.16 * np.exp(-t * 4.5)
            + np.sin(2 * math.pi * freq * 3.0 * t) * 0.06 * np.exp(-t * 9.0)
        )
        env = np.minimum(1.0, t / 0.015) * np.exp(-t * 1.25)
    elif mode == "felt_piano":
        tone = (
            np.sin(2 * math.pi * freq * t) * 0.72
            + np.sin(2 * math.pi * freq * 2.0 * t) * 0.20 * np.exp(-t * 3.5)
            + np.sin(2 * math.pi * freq * 3.0 * t) * 0.06 * np.exp(-t * 6.5)
        )
        env = np.minimum(1.0, t / 0.022) * np.exp(-t * 1.45)
    elif mode == "marimba":
        tone = (
            np.sin(2 * math.pi * freq * t) * 0.80
            + np.sin(2 * math.pi * freq * 3.98 * t) * 0.18 * np.exp(-t * 18.0)
        )
        env = np.minimum(1.0, t / 0.006) * np.exp(-t * 7.5)
    elif mode == "pluck_bass":
        tone = (
            np.sin(2 * math.pi * freq * t) * 0.75
            + np.sin(2 * math.pi * freq * 2.0 * t) * 0.30 * np.exp(-t * 10.0)
            + np.sin(2 * math.pi * freq * 3.0 * t) * 0.10 * np.exp(-t * 16.0)
        )
        env = np.minimum(1.0, t / 0.008) * np.exp(-t * 4.8)
    else:  # warm_pad
        det1 = np.sin(2 * math.pi * (freq * 0.997) * t)
        det2 = np.sin(2 * math.pi * (freq * 1.003) * t)
        tone = (det1 + det2) * 0.45 + np.sin(2 * math.pi * freq * 2.0 * t) * 0.12
        env = np.minimum(1.0, t / 0.45) * np.minimum(1.0, (dur - t) / 0.55)
    sig = tone * env
    # Subtle stereo width via tiny L/R phase drift
    pan = ((freq * 17.3) % 0.4) - 0.2
    lg = math.sqrt(0.5 * (1.0 - pan))
    rg = math.sqrt(0.5 * (1.0 + pan))
    return np.stack([sig * lg, sig * rg], axis=1).astype(np.float32)


def synth_drum_hit(kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "kick":
        t = np.linspace(0, 0.24, int(SR * 0.24), endpoint=False)
        f = 125.0 * np.exp(-t * 28.0) + 46.0
        sig = np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-t * 14.0) * 0.85
        return to_stereo(sig)
    if kind == "rim":
        t = np.linspace(0, 0.09, int(SR * 0.09), endpoint=False)
        sig = (
            np.sin(2 * math.pi * 410.0 * t) * 0.5
            + np.sin(2 * math.pi * 920.0 * t) * 0.35
            + biquad_lowpass(rng.normal(0, 0.3, len(t)), 2400)[:, 0] * np.exp(-t * 38.0)
        ) * np.exp(-t * 32.0)
        return np.stack([sig * 0.72, sig * 0.65], axis=1)
    # brushed hihat / shaker
    t = np.linspace(0, 0.07, int(SR * 0.07), endpoint=False)
    n = rng.normal(0, 0.35, len(t))
    hi = n - biquad_lowpass(n, 4500)[:, 0]
    sig = hi * np.exp(-t * 48.0) * 0.45
    return np.stack([sig * 0.65, sig * 0.75], axis=1)


def build_modern_bgm_tracks(out_dir: Path, rng: np.random.Generator) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}

    # 1. dark_tension_bgm.wav (24s + 1s crossfade tail, D minor moody thriller)
    total_s = 25.0
    canvas = np.zeros((int(SR * total_s), 2), dtype=np.float32)
    pad_prog = [
        (0.0, 6.5, [73.42, 146.83, 174.61, 220.00, 329.63]),    # Dm9
        (6.0, 6.5, [58.27, 116.54, 174.61, 220.00, 261.63]),    # Bbmaj9
        (12.0, 6.5, [49.00, 146.83, 196.00, 233.08, 293.66]),   # Gm9
        (18.0, 7.0, [55.00, 110.00, 164.81, 220.00, 277.18]),   # A7
    ]
    for s0, d, freqs in pad_prog:
        for f in freqs:
            place_clip(canvas, synth_warm_note(f, d, "warm_pad", rng), s0, gain=0.14)
    # Sparse dark piano drops & deep sub pulse every 1.5s
    piano_notes = [(0.5, 587.33), (3.25, 523.25), (6.5, 440.0), (9.5, 392.0), (12.5, 587.33), (15.5, 466.16), (18.5, 440.0), (21.5, 415.30)]
    for onset, pf in piano_notes:
        place_clip(canvas, synth_warm_note(pf, 2.8, "felt_piano", rng), onset, gain=0.22, pan=-0.22 if int(onset) % 2 else 0.22)
    for beat_t in np.arange(0.0, 24.0, 1.5):
        place_clip(canvas, synth_warm_note(48.99, 0.85, "pluck_bass", rng), float(beat_t), gain=0.26)
    canvas = apply_ffmpeg_fx_stereo(canvas, "lowpass=f=3400,aecho=0.8:0.88:120|240:0.28|0.16")
    write_stereo_wav(out_dir / "dark_tension_bgm.wav", make_seamless_loop(canvas, 24.0, -18.5))
    meta["dark_tension_bgm.wav"] = {"cat": "bgm", "desc": "BGM thriller/misteri modern (pad minor hangat + piano gelap + pulse sub)", "best_for": "Horor, misteri, thriller"}

    # 2. editorial_lofi_bgm.wav (24s, warm Rhodes + lofi groove)
    canvas = np.zeros((int(SR * total_s), 2), dtype=np.float32)
    lofi_chords = [
        (0.0, 3.2, [130.81, 261.63, 329.63, 392.00, 493.88]),   # Cmaj7
        (3.0, 3.2, [110.00, 220.00, 261.63, 329.63, 392.00]),   # Am7
        (6.0, 3.2, [87.31, 174.61, 220.00, 261.63, 349.23]),    # Fmaj7
        (9.0, 3.2, [98.00, 196.00, 246.94, 293.66, 392.00]),    # G6
        (12.0, 3.2, [130.81, 261.63, 329.63, 392.00, 493.88]),
        (15.0, 3.2, [110.00, 220.00, 261.63, 329.63, 440.00]),
        (18.0, 3.2, [87.31, 174.61, 220.00, 261.63, 329.63]),
        (21.0, 4.0, [98.00, 196.00, 246.94, 293.66, 349.23]),
    ]
    for s0, d, freqs in lofi_chords:
        for idx, f in enumerate(freqs):
            place_clip(canvas, synth_warm_note(f, d, "rhodes", rng), s0 + idx * 0.025, gain=0.14)
    step_dt = 60.0 / 80.0 / 2.0  # eighth notes at 80 BPM (0.375s; 64 steps = 24.0s exact!)
    for step in range(66):
        bt = step * step_dt
        if bt >= total_s - 0.1:
            break
        m = step % 8
        if m in (0, 3):
            place_clip(canvas, synth_drum_hit("kick", rng), bt, gain=0.22)
        if m in (2, 6):
            place_clip(canvas, synth_drum_hit("rim", rng), bt, gain=0.14, pan=-0.12)
        if step % 2 == 1 or m == 0:
            place_clip(canvas, synth_drum_hit("hat", rng), bt + (0.015 if m % 2 else 0.0), gain=0.07, pan=0.18)
    canvas = apply_ffmpeg_fx_stereo(canvas, "lowpass=f=4800,chorus=0.6:0.9:45:0.3:0.25:1.5,aecho=0.8:0.75:65:0.15")
    write_stereo_wav(out_dir / "editorial_lofi_bgm.wav", make_seamless_loop(canvas, 24.0, -18.5))
    meta["editorial_lofi_bgm.wav"] = {"cat": "bgm", "desc": "BGM Lo-Fi Chillhop hangat (Rhodes 7th chord + ketukan lembut)", "best_for": "Slice-of-life, kafe, edukasi santai"}

    # 3. investigative_doc_bgm.wav (24s, 100 BPM Vox/documentary plucked pulse)
    canvas = np.zeros((int(SR * total_s), 2), dtype=np.float32)
    doc_step = 0.30  # 100 BPM eighth-notes -> 80 steps = 24.0s exact!
    roots = [82.41, 65.41, 98.00, 73.42]  # E, C, G, D
    arp = [329.63, 392.00, 493.88, 392.00, 329.63, 440.00, 493.88, 392.00]
    for step in range(84):
        bt = step * doc_step
        if bt >= total_s - 0.15:
            break
        bar = (step // 16) % 4
        rf = roots[bar]
        if step % 2 == 0:
            place_clip(canvas, synth_warm_note(rf, 0.45, "pluck_bass", rng), bt, gain=0.26)
        if step % 4 == 0:
            place_clip(canvas, synth_drum_hit("kick", rng), bt, gain=0.18)
        place_clip(canvas, synth_drum_hit("hat", rng), bt, gain=0.08 if step % 2 else 0.05, pan=0.22 if step % 2 else -0.22)
        place_clip(canvas, synth_warm_note(arp[step % len(arp)], 0.35, "marimba", rng), bt, gain=0.13, pan=-0.28 if step % 2 == 0 else 0.28)
    for bar_idx in range(5):
        if bar_idx * 4.8 < total_s - 0.5:
            rf = roots[bar_idx % 4]
            for f in (rf * 2, rf * 3, rf * 4):
                place_clip(canvas, synth_warm_note(f, 5.2, "warm_pad", rng), bar_idx * 4.8, gain=0.08)
    canvas = apply_ffmpeg_fx_stereo(canvas, "aecho=0.8:0.8:90|180:0.20|0.12")
    write_stereo_wav(out_dir / "investigative_doc_bgm.wav", make_seamless_loop(canvas, 24.0, -18.5))
    meta["investigative_doc_bgm.wav"] = {"cat": "bgm", "desc": "BGM investigasi/dokumenter ala Vox (bass petik + marimba arpeggio ritmis)", "best_for": "Investigasi, berita, bisnis, detektif"}

    # 4. emotional_drama_bgm.wav (24s, felt-piano arpeggio + warm string swell)
    canvas = np.zeros((int(SR * total_s), 2), dtype=np.float32)
    drama_bars = [
        [220.00, 261.63, 329.63, 392.00, 329.63, 261.63],  # Am7
        [174.61, 220.00, 261.63, 349.23, 261.63, 220.00],  # Fmaj7
        [130.81, 196.00, 261.63, 329.63, 261.63, 196.00],  # C
        [196.00, 246.94, 293.66, 392.00, 293.66, 246.94],  # G
    ]
    for b in range(9):
        b0 = b * 3.0
        if b0 >= total_s - 0.2:
            break
        notes = drama_bars[b % 4]
        for f in (notes[0] * 0.5, notes[1], notes[2]):
            place_clip(canvas, synth_warm_note(f, 3.4, "warm_pad", rng), b0, gain=0.10)
        for ni, nf in enumerate(notes):
            t_on = b0 + ni * 0.5
            if t_on < total_s - 0.15:
                place_clip(canvas, synth_warm_note(nf, 1.8, "felt_piano", rng), t_on, gain=0.22, pan=(ni - 2.5) * 0.1)
    canvas = apply_ffmpeg_fx_stereo(canvas, "lowpass=f=5200,aecho=0.8:0.86:95|190:0.26|0.14")
    write_stereo_wav(out_dir / "emotional_drama_bgm.wav", make_seamless_loop(canvas, 24.0, -18.5))
    meta["emotional_drama_bgm.wav"] = {"cat": "bgm", "desc": "BGM drama emosional (felt-piano arpeggio hangat + pad strings)", "best_for": "Drama keluarga, pengakuan, kisah menyentuh"}

    # 5. upbeat_comedy_bgm.wav (24s, playful marimba + pizzicato bounce)
    canvas = np.zeros((int(SR * total_s), 2), dtype=np.float32)
    up_bars = [
        [261.63, 329.63, 392.00, 523.25],  # C
        [196.00, 246.94, 293.66, 392.00],  # G
        [220.00, 261.63, 329.63, 440.00],  # Am
        [174.61, 220.00, 261.63, 349.23],  # F
    ]
    up_step = 0.25  # 120 BPM eighth-notes -> 96 steps = 24.0s exact!
    for step in range(100):
        bt = step * up_step
        if bt >= total_s - 0.1:
            break
        chord = up_bars[(step // 12) % 4]
        if step % 4 == 0:
            place_clip(canvas, synth_drum_hit("kick", rng), bt, gain=0.18)
            place_clip(canvas, synth_warm_note(chord[0] * 0.5, 0.35, "pluck_bass", rng), bt, gain=0.22)
        if step % 4 == 2:
            place_clip(canvas, synth_drum_hit("rim", rng), bt, gain=0.15)
        if step % 2 == 0 or step % 3 == 0:
            place_clip(canvas, synth_warm_note(chord[step % 4], 0.28, "marimba", rng), bt, gain=0.16, pan=-0.2 if step % 2 else 0.2)
    canvas = apply_ffmpeg_fx_stereo(canvas, "aecho=0.8:0.75:55:0.16")
    write_stereo_wav(out_dir / "upbeat_comedy_bgm.wav", make_seamless_loop(canvas, 24.0, -18.5))
    meta["upbeat_comedy_bgm.wav"] = {"cat": "bgm", "desc": "BGM ceria/satir modern (marimba lincah + bass hangat)", "best_for": "Komedi, tetangga, dongeng, konten ceria"}

    return meta


def build_modern_ambiences(out_dir: Path, rng: np.random.Generator) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    dur = 13.0
    n = int(SR * dur)

    # 1. rain_loop.wav (stereo layered rainfall + scattered window droplets)
    rain_bed = biquad_lowpass(rng.normal(0, 0.28, (n, 2)), 4200)
    rain_bed = apply_ffmpeg_fx_stereo(rain_bed, "highpass=f=320,lowpass=f=4800")
    for _ in range(95):
        t0 = float(rng.uniform(0.05, dur - 0.15))
        df = float(rng.uniform(900, 2600))
        tk = np.linspace(0, 0.04, int(SR * 0.04), endpoint=False)
        drop = np.sin(2 * math.pi * df * (1.0 + tk * 3.0) * tk) * np.exp(-tk * 85.0)
        place_clip(rain_bed, drop, t0, gain=float(rng.uniform(0.03, 0.08)), pan=float(rng.uniform(-0.85, 0.85)))
    write_stereo_wav(out_dir / "rain_loop.wav", make_seamless_loop(rain_bed, 12.0, -20.5))
    meta["rain_loop.wav"] = {"cat": "ambience", "desc": "Suasana hujan stereo berlapis dengan titik air kaca jendela", "best_for": "Malam hujan, vila, horor, drama"}

    # 2. cafe_ambience.wav (warm stereo espresso room air + subtle ceramic clinks)
    cafe = biquad_lowpass(rng.normal(0, 0.18, (n, 2)), 1400)
    cafe = apply_ffmpeg_fx_stereo(cafe, "highpass=f=120,lowpass=f=1800,chorus=0.5:0.8:30:0.2:0.2:1.2")
    for _ in range(18):
        t0 = float(rng.uniform(0.3, dur - 0.5))
        cf = float(rng.uniform(1600, 2600))
        tk = np.linspace(0, 0.14, int(SR * 0.14), endpoint=False)
        clink = (np.sin(2 * math.pi * cf * tk) * 0.6 + np.sin(2 * math.pi * cf * 1.48 * tk) * 0.3) * np.exp(-tk * 30.0)
        place_clip(cafe, clink, t0, gain=float(rng.uniform(0.03, 0.07)), pan=float(rng.uniform(-0.8, 0.8)))
    write_stereo_wav(out_dir / "cafe_ambience.wav", make_seamless_loop(cafe, 12.0, -21.0))
    meta["cafe_ambience.wav"] = {"cat": "ambience", "desc": "Suasana kafe stereo hangat dengan denting cangkir halus di kejauhan", "best_for": "Kafe, ngobrol santai, dapur"}

    # 3. city_night_ambience.wav (deep urban stereo wind + distant soft city wash)
    t_arr = np.linspace(0, dur, n, endpoint=False)
    wind_mod = 0.55 + 0.45 * np.sin(2 * math.pi * 0.15 * t_arr)[:, None]
    city = biquad_lowpass(rng.normal(0, 0.25, (n, 2)), 520) * wind_mod
    city = apply_ffmpeg_fx_stereo(city, "highpass=f=55,lowpass=f=680")
    write_stereo_wav(out_dir / "city_night_ambience.wav", make_seamless_loop(city, 12.0, -21.5))
    meta["city_night_ambience.wav"] = {"cat": "ambience", "desc": "Suasana kota malam stereo lembut (angin malam & deru jauh)", "best_for": "Balkon, eksterior malam, jalan kota"}

    # 4. office_ambience.wav (clean modern HVAC air + very subtle distant muted keystrokes)
    off = biquad_lowpass(rng.normal(0, 0.14, (n, 2)), 780)
    off = apply_ffmpeg_fx_stereo(off, "highpass=f=90,lowpass=f=920")
    for _ in range(28):
        t0 = float(rng.uniform(0.2, dur - 0.3))
        tk = np.linspace(0, 0.035, int(SR * 0.035), endpoint=False)
        tap = biquad_lowpass(rng.normal(0, 0.2, len(tk)), 2200)[:, 0] * np.exp(-tk * 95.0)
        place_clip(off, tap, t0, gain=float(rng.uniform(0.03, 0.08)), pan=float(rng.uniform(-0.85, 0.85)))
    write_stereo_wav(out_dir / "office_ambience.wav", make_seamless_loop(off, 12.0, -22.0))
    meta["office_ambience.wav"] = {"cat": "ambience", "desc": "Suasana ruang kantor modern (AC ruangan halus + ketikan samar)", "best_for": "Kantor modern, ruang kerja, ruang rapat"}

    # 5. elevator_cab_ambience.wav (subtle electric motor hum + cabin air vent)
    t_arr = np.linspace(0, dur, n, endpoint=False)
    hum = (
        np.sin(2 * math.pi * 98.0 * t_arr) * 0.08
        + np.sin(2 * math.pi * 147.0 * t_arr) * 0.04
    )[:, None]
    vent = apply_ffmpeg_fx_stereo(biquad_lowpass(rng.normal(0, 0.12, (n, 2)), 640), "highpass=f=85,lowpass=f=760")
    cab = vent + hum
    write_stereo_wav(out_dir / "elevator_cab_ambience.wav", make_seamless_loop(cab, 12.0, -22.5))
    meta["elevator_cab_ambience.wav"] = {"cat": "ambience", "desc": "Suasana kabin lift (dengung motor halus + ventilasi udara)", "best_for": "Dalam kabin lift, lobi lift"}

    return meta


# ---------------------------------------------------------------------------
# Main init-sfx (50 Modern Studio Stereo Files + catalog.json)
# ---------------------------------------------------------------------------

def init_sfx(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261127)
    catalog: list[dict[str, Any]] = []
    cc0_hits = 0
    cc0_misses = 0

    with tempfile.TemporaryDirectory(prefix="remotion_cc0_dl_") as td:
        cache = Path(td)

        def fetch_st(rel: str, is_wyzowl: bool = True) -> np.ndarray | None:
            nonlocal cc0_hits, cc0_misses
            base = WYZOWL_BASE if is_wyzowl else SOUNDCN_BASE
            p = download_cc0(f"{base}/{rel}", cache / rel.replace("/", "_"), cache)
            if p is not None:
                cc0_hits += 1
                return read_audio_stereo(p)
            cc0_misses += 1
            return None

        # --- Direct 1:1 CC0 Mapped Studio Files ---
        direct_specs: list[tuple[str, str, bool, str, str, str, str | None]] = [
            # (out_name, remote_rel, is_wyzowl, cat, desc, best_for, optional_af)
            ("whoosh.wav", "whooshes/whoosh-medium-soft.wav", True, "transition", "Transisi whoosh sinematik lembut modern", "Pindah scene standar", None),
            ("whoosh_fast.wav", "whooshes/whoosh-fast-medium.wav", True, "transition", "Transisi whoosh cepat & tegas", "Cut aksi cepat", None),
            ("swipe_soft.wav", "swipes/swipe-medium-soft.wav", True, "transition", "Geser layar/kartu halus tanpa kasar", "Transisi elegan / pembuka halus", None),
            ("reverse_whoosh.wav", "reverse-whooshes/reverse-whoosh-medium-soft.wav", True, "transition", "Hisapan reverse whoosh menjelang klimaks", "Masuk ke plot twist / lokasi baru", None),
            ("pop.wav", "pops/pop-medium-bubble.wav", True, "ui", "Pop gelembung organik modern", "Muncul elemen UI / teks", None),
            ("ding.wav", "notifications/notification-attention-soft.wav", True, "ui", "Lonceng perhatian bersih & modern", "Fakta penting / clue muncul", None),
            ("text_msg_pop.wav", "notifications/notification-alert-clear.wav", True, "phone", "Notifikasi chat masuk jernih", "Chat WA / SMS muncul di layar", None),
            ("thunder_hit.wav", "cinematic-hits/cinematic-thunder-big.wav", True, "impact", "Dentuman petir sinematik besar", "Malam badai / kejutan horor besar", None),
            ("cinematic_hit.wav", "cinematic-hits/cinematic-slam-big.wav", True, "impact", "Benturan bass sinematik dramatis", "Plot twist / pengungkapan pelaku", None),
            ("sub_drop.wav", "booms-and-bass/bass-sub-drop-medium.wav", True, "impact", "Bass sub-drop dalam & modern", "Hook opening / perubahan tensi", None),
            ("suspense_riser.wav", "risers-and-fallers/riser-2s-strong.wav", True, "tension", "Riser ketegangan 2 detik menanjak", "Menuju klimaks / cliffhanger", None),
            ("tension_faller.wav", "risers-and-fallers/faller-2s-strong.wav", True, "tension", "Penurunan bass pasca-kejutan", "Meredakan momen setelah twist", None),
            ("phone_ring.wav", "phone/phone-ring-modern.wav", True, "phone", "Nada dering telepon modern", "Telepon masuk penting", None),
            ("phone_vibrate.wav", "phone/phone-vibrate-table.wav", True, "phone", "Getaran ponsel di atas meja", "Ponsel bergetar diam-diam", None),
            ("lock_click.wav", "mechanical/mechanical-lock-heavy.wav", True, "foley", "Bunyi kunci pengaman berat", "Mengunci pintu / bukti arsip", None),
            ("elevator_button_press.wav", "interface/click-button-firm.wav", True, "elevator", "Klik tombol panel lift yang mantap", "Menekan tombol panggil / lantai lift", "aecho=0.8:0.8:40|90:0.30|0.16"),
            ("keyboard_typing.wav", "keyboard/keyboard-typing-quick-medium.wav", True, "office", "Ketikan keyboard cepat di kantor", "Mengetik laporan / laptop kantor", None),
            ("paper_page_flip.wav", "everyday-props/props-page-turn.wav", True, "office", "Membalik halaman berkas/dokumen", "Membuka file audit / EvidenceInsetCard", None),
            ("marker_highlight.wav", "writing-and-drawing/writing-highlighter.wav", True, "office", "Goresan stabilo/spidol sorot bukti", "Menyorot kata kunci / grafik kantor", None),
            ("camera_shutter.wav", "mechanical/mechanical-shutter-light.wav", True, "foley", "Jepretan rana kamera DSLR", "Foto barang bukti / kilas balik", None),
            ("digital_glitch.wav", "digital/digital-glitch-subtle.wav", True, "transition", "Glitch digital/CCTV modern halus", "Transisi rekaman CCTV / flashback", None),
            ("clock_ticking.wav", "time/time-clock.wav", True, "tension", "Detik jam dinding realistis", "Menunggu tenggat waktu / kantor malam", None),
            ("money_cash.wav", "money/money-register.wav", True, "ui", "Mesin kasir / transaksi uang", "Kasus keuangan / bisnis / gaji", None),
            ("shimmer_reveal.wav", "shimmers/shimmer-short-soft.wav", True, "transition", "Kilau lembut pembuka fakta", "Pengungkapan positif / solusi", None),
            ("intro_airy.wav", "logo-stings/sting-airy-short.wav", True, "intro", "Opening sting ringan & lapang", "Pembuka drama, cerita malam, refleksi", None),
            ("intro_bold.wav", "logo-stings/sting-bold-short.wav", True, "intro", "Opening sting tegas & sinematik", "Pembuka thriller, kasus serius, investigasi", None),
            ("intro_tech.wav", "logo-stings/sting-tech-short.wav", True, "intro", "Opening sting digital modern", "Pembuka topik kantor, CCTV, bisnis, AI", None),
            ("intro_minimal.wav", "logo-stings/sting-minimal-short.wav", True, "intro", "Opening sting minimalis bersih", "Pembuka edukasi, dokumenter tenang", None),
            ("intro_playful.wav", "logo-stings/sting-playful-short.wav", True, "intro", "Opening sting ceria & dinamis", "Pembuka komedi, satir, kisah harian", None),
            ("intro_bright.wav", "logo-stings/sting-bright-short.wav", True, "intro", "Opening sting cerah & hangat", "Pembuka kisah pagi/sore, motivasi", None),
        ]

        for fname, rel, is_w, cat, desc, best_for, af in direct_specs:
            st = fetch_st(rel, is_w)
            if st is None:
                # Deterministic fallback tone
                t = np.linspace(0, 0.35, int(SR * 0.35), endpoint=False)
                st = to_stereo(np.sin(2 * math.pi * 440 * t) * np.exp(-t * 10))
            if af:
                st = apply_ffmpeg_fx_stereo(st, af)
            st = peak_master(st, 0.84)
            write_stereo_wav(out_dir / fname, st)
            catalog.append({"file": fname, "category": cat, "duration_sec": round(len(st) / SR, 2), "channels": 2, "description": desc, "best_for": best_for})

        # --- Multi-Layer Composite Foley (Built from Real CC0 Foley Samples!) ---

        # 1. footsteps_walk.wav (4 concrete footsteps in subtle stereo room)
        steps = []
        for idx in range(4):
            s = fetch_st(f"kenney_impact-sounds/footstep_concrete_00{idx}.ogg", False)
            if s is not None:
                steps.append(s)
        walk_can = np.zeros((int(SR * 2.2), 2), dtype=np.float32)
        for i in range(4):
            clip = steps[i % len(steps)] if steps else rng.normal(0, 0.2, int(SR * 0.1))
            place_clip(walk_can, clip, 0.08 + i * 0.52, gain=1.0, pan=-0.12 if i % 2 == 0 else 0.12)
        walk_can = apply_ffmpeg_fx_stereo(walk_can, "aecho=0.8:0.75:26|52:0.18|0.10")
        walk_can = peak_master(walk_can, 0.82)
        write_stereo_wav(out_dir / "footsteps_walk.wav", walk_can)
        catalog.append({"file": "footsteps_walk.wav", "category": "foley", "duration_sec": round(len(walk_can) / SR, 2), "channels": 2, "description": "4 langkah kaki realistis di lantai beton/koridor", "best_for": "Aktor action='walk'"})

        # 2. footsteps_run.wav (6 brisk running footsteps)
        run_can = np.zeros((int(SR * 1.75), 2), dtype=np.float32)
        for i in range(6):
            clip = steps[i % len(steps)] if steps else rng.normal(0, 0.25, int(SR * 0.08))
            place_clip(run_can, clip, 0.05 + i * 0.26, gain=1.08, pan=-0.16 if i % 2 == 0 else 0.16)
        run_can = apply_ffmpeg_fx_stereo(run_can, "aecho=0.8:0.75:22|44:0.16|0.09")
        run_can = peak_master(run_can, 0.84)
        write_stereo_wav(out_dir / "footsteps_run.wav", run_can)
        catalog.append({"file": "footsteps_run.wav", "category": "foley", "duration_sec": round(len(run_can) / SR, 2), "channels": 2, "description": "Langkah kaki berlari cepat panik", "best_for": "Aktor action='run'"})

        # 3. door_open_creak.wav (latch click + real wooden door opening)
        latch = fetch_st("mechanical/mechanical-latch-heavy.wav", True)
        door_o = fetch_st("kenney_rpg-audio/doorOpen_1.ogg", False)
        door_can = np.zeros((int(SR * 1.5), 2), dtype=np.float32)
        if latch is not None:
            place_clip(door_can, latch, 0.04, gain=0.9)
        if door_o is not None:
            place_clip(door_can, door_o, 0.16, gain=1.0)
        door_can = apply_ffmpeg_fx_stereo(door_can, "aecho=0.8:0.75:35|70:0.20|0.10")
        door_can = peak_master(door_can, 0.84)
        write_stereo_wav(out_dir / "door_open_creak.wav", door_can)
        catalog.append({"file": "door_open_creak.wav", "category": "foley", "duration_sec": round(len(door_can) / SR, 2), "channels": 2, "description": "Kait gagang & pintu kayu terbuka realistis", "best_for": "Aktor action='open_door'"})

        # 4. door_slam_heavy.wav (heavy door close + firm impact thud)
        door_c = fetch_st("kenney_rpg-audio/doorClose_1.ogg", False)
        thud = fetch_st("impacts/impact-heavy-firm.wav", True)
        slam_can = np.zeros((int(SR * 1.2), 2), dtype=np.float32)
        if door_c is not None:
            place_clip(slam_can, door_c, 0.04, gain=1.0)
        if thud is not None:
            place_clip(slam_can, thud, 0.10, gain=0.75)
        slam_can = apply_ffmpeg_fx_stereo(slam_can, "aecho=0.8:0.8:42|88:0.25|0.14")
        slam_can = peak_master(slam_can, 0.85)
        write_stereo_wav(out_dir / "door_slam_heavy.wav", slam_can)
        catalog.append({"file": "door_slam_heavy.wav", "category": "foley", "duration_sec": round(len(slam_can) / SR, 2), "channels": 2, "description": "Pintu ditutup keras bergema di lorong", "best_for": "Pintu terbanting / adegan konfrontasi"})

        # 5. knock_tok.wav (3 natural varied wood door knocks + hollow wood thump)
        wood_hit = fetch_st("foley/foley-wood-touch.wav", True)
        knock_can = np.zeros((int(SR * 1.1), 2), dtype=np.float32)
        for idx, onset in enumerate([0.05, 0.31, 0.58]):
            if wood_hit is not None:
                place_clip(knock_can, wood_hit, onset, gain=1.0 if idx != 1 else 0.85)
            tk = np.linspace(0, 0.12, int(SR * 0.12), endpoint=False)
            body = np.sin(2 * math.pi * (138 + idx * 8) * tk) * np.exp(-tk * 32.0) * 0.55
            place_clip(knock_can, body, onset, gain=0.75)
        knock_can = apply_ffmpeg_fx_stereo(knock_can, "aecho=0.8:0.75:28|58:0.22|0.12")
        knock_can = peak_master(knock_can, 0.84)
        write_stereo_wav(out_dir / "knock_tok.wav", knock_can)
        catalog.append({"file": "knock_tok.wav", "category": "foley", "duration_sec": round(len(knock_can) / SR, 2), "channels": 2, "description": "3 ketukan pintu kayu berongga realistis", "best_for": "Tamu mengetuk pintu"})

        # 6. cup_sip_clink.wav (ceramic/glass touch + subtle saucer clink)
        glass1 = fetch_st("foley/foley-glass-touch.wav", True)
        glass2 = fetch_st("kenney_impact-sounds/impactGlass_light_000.ogg", False)
        cup_can = np.zeros((int(SR * 0.8), 2), dtype=np.float32)
        if glass1 is not None:
            place_clip(cup_can, glass1, 0.04, gain=1.0, pan=-0.1)
        if glass2 is not None:
            place_clip(cup_can, glass2, 0.19, gain=0.65, pan=0.1)
        cup_can = peak_master(cup_can, 0.82)
        write_stereo_wav(out_dir / "cup_sip_clink.wav", cup_can)
        catalog.append({"file": "cup_sip_clink.wav", "category": "foley", "duration_sec": round(len(cup_can) / SR, 2), "channels": 2, "description": "Cangkir / gelas menyentuh meja/lepek", "best_for": "Aktor action='drink' di kafe/ruang tamu"})

        # 7. glass_shatter.wav (dramatic glass break)
        g_h = fetch_st("kenney_impact-sounds/impactGlass_heavy_000.ogg", False)
        g_m = fetch_st("kenney_impact-sounds/impactGlass_medium_001.ogg", False)
        sh_can = np.zeros((int(SR * 1.1), 2), dtype=np.float32)
        if g_h is not None:
            place_clip(sh_can, g_h, 0.02, gain=1.0)
        if g_m is not None:
            place_clip(sh_can, g_m, 0.14, gain=0.8, pan=0.2)
        sh_can = apply_ffmpeg_fx_stereo(sh_can, "aecho=0.8:0.75:35|75:0.20|0.10")
        sh_can = peak_master(sh_can, 0.84)
        write_stereo_wav(out_dir / "glass_shatter.wav", sh_can)
        catalog.append({"file": "glass_shatter.wav", "category": "foley", "duration_sec": round(len(sh_can) / SR, 2), "channels": 2, "description": "Pecahan kaca realistis", "best_for": "Gelas jatuh / jendela pecah"})

        # 8. elevator_door_slide.wav (hydraulic brushed-steel door slide with subtle echo)
        m_slide = fetch_st("mechanical/mechanical-slider-heavy.wav", True)
        scifi_d = fetch_st("kenney_sci-fi-sounds/doorOpen_000.ogg", False)
        el_slide = np.zeros((int(SR * 1.35), 2), dtype=np.float32)
        if m_slide is not None:
            place_clip(el_slide, m_slide, 0.04, gain=1.0)
        if scifi_d is not None:
            place_clip(el_slide, apply_ffmpeg_fx_stereo(scifi_d, "lowpass=f=2400"), 0.08, gain=0.45)
        el_slide = apply_ffmpeg_fx_stereo(el_slide, "lowpass=f=3800,aecho=0.8:0.8:40|85:0.22|0.12")
        el_slide = peak_master(el_slide, 0.82)
        write_stereo_wav(out_dir / "elevator_door_slide.wav", el_slide)
        catalog.append({"file": "elevator_door_slide.wav", "category": "elevator", "duration_sec": round(len(el_slide) / SR, 2), "channels": 2, "description": "Gesekan pintu baja lift membuka/menutup halus", "best_for": "elevator_lobby_realistic saat doorOpenProgress bergerak"})

        # 9. elevator_ding.wav (realistic warm hotel/office two-tone metallic chime + marble reverb)
        bell_hi = fetch_st("tones/tone-ding-high.wav", True)
        t_bell = np.linspace(0, 1.3, int(SR * 1.3), endpoint=False)
        ch1 = (np.sin(2 * math.pi * 880.0 * t_bell) * 0.6 + np.sin(2 * math.pi * 1760.0 * t_bell) * 0.18) * np.exp(-t_bell * 4.2)
        t2 = np.maximum(0.0, t_bell - 0.25)
        ch2 = np.where(t_bell >= 0.25, (np.sin(2 * math.pi * 1108.73 * t2) * 0.65 + np.sin(2 * math.pi * 2217.46 * t2) * 0.15) * np.exp(-t2 * 3.4), 0.0)
        el_ding = to_stereo((ch1 + ch2) * 0.7)
        if bell_hi is not None:
            place_clip(el_ding, bell_hi, 0.0, gain=0.25)
        el_ding = apply_ffmpeg_fx_stereo(el_ding, "aecho=0.8:0.86:55|110:0.32|0.18")
        el_ding = peak_master(el_ding, 0.82)
        write_stereo_wav(out_dir / "elevator_ding.wav", el_ding)
        catalog.append({"file": "elevator_ding.wav", "category": "elevator", "duration_sec": round(len(el_ding) / SR, 2), "channels": 2, "description": "Chime dua nada lift perkantoran dengan gema lobi marmer", "best_for": "Lift tiba di lantai"})

        # 10. heartbeat.wav (sub cinematic lub-dub built from boom-drop-soft)
        soft_boom = fetch_st("booms-and-bass/boom-drop-soft.wav", True)
        hb_can = np.zeros((int(SR * 1.25), 2), dtype=np.float32)
        if soft_boom is not None:
            lp_boom = apply_ffmpeg_fx_stereo(soft_boom[:int(SR * 0.35)], "lowpass=f=125")
            place_clip(hb_can, lp_boom, 0.04, gain=1.0)
            place_clip(hb_can, lp_boom[:int(SR * 0.26)], 0.33, gain=0.72)
        else:
            for on, g in [(0.04, 1.0), (0.33, 0.7)]:
                th = np.linspace(0, 0.24, int(SR * 0.24), endpoint=False)
                place_clip(hb_can, np.sin(2 * math.pi * 55 * th) * np.exp(-th * 14), on, gain=g)
        hb_can = peak_master(hb_can, 0.85)
        write_stereo_wav(out_dir / "heartbeat.wav", hb_can)
        catalog.append({"file": "heartbeat.wav", "category": "tension", "duration_sec": round(len(hb_can) / SR, 2), "channels": 2, "description": "Detak jantung sub-bass ganda sinematik", "best_for": "Ketegangan / kaget / ketakutan"})

    # --- 5 Modern Stereo BGM Beds & 5 Modern Stereo Ambiences ---
    bgm_meta = build_modern_bgm_tracks(out_dir, rng)
    amb_meta = build_modern_ambiences(out_dir, rng)
    for fname, info in {**bgm_meta, **amb_meta}.items():
        st_chk = read_audio_stereo(out_dir / fname)
        catalog.append({
            "file": fname,
            "category": info["cat"],
            "duration_sec": round(len(st_chk) / SR, 2),
            "channels": 2,
            "description": info["desc"],
            "best_for": info["best_for"],
        })

    catalog.sort(key=lambda x: (x["category"], x["file"]))
    (out_dir / "catalog.json").write_text(
        json.dumps({"total_files": len(catalog), "sample_rate": SR, "channels": 2, "items": catalog}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[audio_studio] Built {len(catalog)} modern stereo WAVs in {out_dir} (CC0 downloads OK: {cc0_hits}, fallback: {cc0_misses})")


# ---------------------------------------------------------------------------
# Dialog Stitcher (Preserved & Upgraded to Stereo-Friendly Loudnorm)
# ---------------------------------------------------------------------------

_STANDUP_MIC_FX = (
    # Authentic handheld comedy-club stage mic (Shure SM58 proximity + live vocal bite + intimate brick-room PA presence)
    "aresample=44100,highpass=f=85,"
    "equalizer=f=210:t=q:w=1.2:g=2.4,"
    "equalizer=f=440:t=q:w=1.5:g=-1.5,"
    "equalizer=f=3100:t=q:w=1.2:g=2.6,"
    "equalizer=f=7500:t=q:w=1.4:g=1.0,"
    "acompressor=threshold=-18dB:ratio=2.8:attack=6:release=85,"
    "aecho=0.88:0.75:16|34|58:0.14|0.08|0.04"
)

FX_FILTERS = {
    "none": "aresample=44100",
    # Live stand-up comedy handheld stage mic + intimate brick comedy club PA room presence
    "standup_mic": _STANDUP_MIC_FX,
    "standup": _STANDUP_MIC_FX,
    "standup_stage": _STANDUP_MIC_FX,
    # Close-mic studio broadcast narration: 100% dry, warm chest proximity + crisp clarity
    "narrator": (
        "aresample=44100,highpass=f=70,"
        "equalizer=f=185:t=q:w=1.2:g=2.4,"
        "equalizer=f=3400:t=q:w=1.3:g=1.8,"
        "acompressor=threshold=-20dB:ratio=2.4:attack=10:release=110"
    ),
    # Diegetic in-scene character conversation: lighter proximity bass + subtle early room reflection
    "in_scene": (
        "aresample=44100,highpass=f=115,lowpass=f=9000,"
        "equalizer=f=420:t=q:w=1.4:g=-1.4,"
        "aecho=0.88:0.78:15|27:0.14|0.08"
    ),
    "room": (
        "aresample=44100,highpass=f=115,lowpass=f=9000,"
        "equalizer=f=420:t=q:w=1.4:g=-1.4,"
        "aecho=0.88:0.78:15|27:0.14|0.08"
    ),
    "ghost": "asetrate=44100*0.88,aresample=44100,atempo=1.136,aecho=0.8:0.75:55|110:0.45|0.3,lowpass=f=3200",
    "phone": "aresample=44100,highpass=f=350,lowpass=f=3200,acompressor=threshold=-18dB:ratio=4",
    "cabin": "aresample=44100,aecho=0.8:0.5:22:0.18,lowpass=f=6500",
    "radio": "aresample=44100,highpass=f=450,lowpass=f=2800,acrusher=bits=10:mode=log:aa=1",
}


def _is_narrator_entry(item: dict[str, Any]) -> bool:
    if "is_narrator" in item and item["is_narrator"] is not None:
        return bool(item["is_narrator"])
    spk = str(item.get("speaker", "Narrator")).strip().lower()
    return spk in ("narrator", "narator", "host", "voiceover", "vo", "pencerita")


def ffprobe_duration(path: str) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path],
        text=True,
    ).strip()
    return float(out)


def compute_pacing_atempo(text: str, raw_dur: float, target_wpm: float = 128.0, max_wpm: float = 138.0, max_cps: float = 17.8) -> tuple[float, float]:
    """
    Measure raw spoken WPM & characters/sec for Indonesian narration.
    If the TTS engine rushed (> max_wpm or > max_cps), return a gentle pitch-preserving
    atempo (< 1.0, clamped to 0.82..0.96) so speech sounds calm, clear, and broadcast-natural.
    """
    clean = " ".join((text or "").split())
    words = len(clean.split())
    chars = len(clean)
    if raw_dur < 1.2 or words < 5:
        return 1.0, (words / raw_dur * 60.0) if raw_dur > 0 else 0.0
    actual_wpm = (words / raw_dur) * 60.0
    actual_cps = chars / raw_dur
    ratios = []
    if actual_wpm > max_wpm:
        ratios.append(target_wpm / actual_wpm)
    if actual_cps > max_cps:
        ratios.append((max_cps * 0.92) / actual_cps)
    if not ratios:
        return 1.0, actual_wpm
    tempo = min(ratios)
    tempo = max(0.82, min(0.96, round(tempo, 3)))
    return tempo, actual_wpm


def concat_dialog(manifest_path: Path, out_wav: Path, out_timeline: Path, fps: int, target_wpm: float = 128.0, max_wpm: float = 138.0, speed_override: float = 1.0) -> None:
    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    timeline = []
    cursor = 0.0

    # Assign subtle stereo conversation pan per non-narrator speaker so dialogue feels physically placed in-scene
    # while Narrator stays dead-center (0.0) close-mic studio broadcast
    pan_slots = [-0.18, 0.18, -0.10, 0.10, -0.22, 0.22]
    speaker_pan_map: dict[str, float] = {}
    for item in items:
        if _is_narrator_entry(item):
            continue
        sk = str(item.get("speaker", "")).strip().lower()
        if sk and sk not in speaker_pan_map:
            speaker_pan_map[sk] = pan_slots[len(speaker_pan_map) % len(pan_slots)]

    with tempfile.TemporaryDirectory(prefix="remotion_dialog_") as tmp:
        tmp_dir = Path(tmp)
        concat_list = []

        for idx, item in enumerate(items):
            src = Path(item["wav"]).resolve()
            is_nar = _is_narrator_entry(item)
            raw_fx = (item.get("fx") or "none").strip().lower()
            is_standup = bool(item.get("is_standup")) or raw_fx in ("standup", "standup_mic", "standup_stage")
            if is_standup and raw_fx in ("", "none", "default", "narrator", "standup", "standup_mic", "standup_stage"):
                fx_name = "standup_mic"
                is_nar = False
            elif raw_fx in ("", "none", "default"):
                fx_name = "narrator" if is_nar else "in_scene"
            else:
                fx_name = raw_fx
            af_base = FX_FILTERS.get(fx_name, FX_FILTERS["none"])
            raw_dur = ffprobe_duration(str(src))
            text_val = item.get("text", "")
            item_speed = float(item.get("speed", speed_override) or 1.0)
            if abs(item_speed - 1.0) > 0.01:
                tempo = max(0.70, min(1.30, round(item_speed, 3)))
                raw_wpm = (len(text_val.split()) / raw_dur * 60.0) if raw_dur > 0 else 0.0
            elif is_standup:
                # Stand-Up Comedy needs snappy punchy stage delivery — never sluggishly stretched!
                tempo, raw_wpm = compute_pacing_atempo(
                    text_val, raw_dur, target_wpm=165.0, max_wpm=190.0, max_cps=24.0
                )
            else:
                # Narration stays calm (~128 WPM), while in-scene dialogue keeps livelier spoken rhythm (~148 WPM)
                eff_target = target_wpm if is_nar else max(target_wpm, 148.0)
                eff_max = max_wpm if is_nar else max(max_wpm, 168.0)
                eff_cps = 17.8 if is_nar else 21.0
                tempo, raw_wpm = compute_pacing_atempo(
                    text_val, raw_dur, target_wpm=eff_target, max_wpm=eff_max, max_cps=eff_cps
                )
            tempo_chain = f",atempo={tempo:.3f}" if abs(tempo - 1.0) > 0.005 else ""
            # Stand-up comic is dead-center & forward (-15.0 LUFS); Narrator (-15.5 LUFS, center); in-scene (-16.5 LUFS, L/R pan)
            seg_lufs = -15.0 if is_standup else (-15.5 if is_nar else -16.5)
            spk_key = str(item.get("speaker", "")).strip().lower()
            pan_val = 0.0 if (is_standup or is_nar or fx_name in ("phone", "radio")) else speaker_pan_map.get(spk_key, 0.0)
            lg = math.sqrt(0.5 * (1.0 - pan_val))
            rg = math.sqrt(0.5 * (1.0 + pan_val))
            pan_filter = f",aformat=channel_layouts=mono,pan=stereo|c0={lg:.4f}*c0|c1={rg:.4f}*c0"
            af = f"{af_base}{tempo_chain},loudnorm=I={seg_lufs}:TP=-1.5:LRA=9{pan_filter}"
            proc_wav = tmp_dir / f"seg_{idx:03d}.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(src), "-ac", "2", "-ar", str(SR), "-af", af, str(proc_wav)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            dur = ffprobe_duration(str(proc_wav))
            if tempo_chain:
                final_wpm = (len(text_val.split()) / dur * 60.0) if dur > 0 else 0.0
                print(f"[audio_studio] Pace guard seg_{idx:03d}: {raw_wpm:.0f} WPM -> {final_wpm:.0f} WPM (atempo={tempo:.3f}, {raw_dur:.2f}s -> {dur:.2f}s)")
            start_s = round(cursor, 3)
            end_s = round(cursor + dur, 3)
            timeline.append({
                "index": idx,
                "speaker": item.get("speaker", "Narrator"),
                "is_narrator": is_nar,
                "is_standup": is_standup,
                "voice": item.get("voice", ""),
                "fx": fx_name,
                "pan": round(pan_val, 3),
                "text": text_val,
                "atempo": tempo,
                "startSec": start_s,
                "endSec": end_s,
                "startFrame": int(round(start_s * fps)),
                "endFrame": int(round(end_s * fps)),
            })
            concat_list.append(proc_wav)
            cursor += dur

            req_pause = float(item.get("pauseAfter", 0.45 if is_standup else (0.48 if is_nar else 0.22)))
            next_is_nar = _is_narrator_entry(items[idx + 1]) if idx < len(items) - 1 else is_nar
            switched_mode = (is_nar != next_is_nar)
            word_cnt = len(text_val.split())
            # Stand-Up Comedy: PRESERVE exact comedic timing pauses (0.35s setup beats & 1.1-1.8s punchline laugh beats!)
            if is_standup:
                pause = min(max(req_pause, 0.15), 2.50) if req_pause > 0.01 else 0.0
            elif switched_mode:
                pause = max(req_pause, 0.48) if req_pause > 0.01 else 0.42
            elif is_nar:
                min_p = 0.44 if word_cnt >= 16 else 0.32
                pause = max(req_pause, min_p) if req_pause > 0.01 else 0.0
            else:
                pause = min(max(req_pause, 0.16), 0.30) if req_pause > 0.01 else 0.0
            if pause > 0.01 and idx < len(items) - 1:
                sil_wav = tmp_dir / f"sil_{idx:03d}.wav"
                subprocess.run(
                    ["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=stereo", "-t", f"{pause:.3f}", str(sil_wav)],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                concat_list.append(sil_wav)
                cursor += pause

        list_file = tmp_dir / "list.txt"
        list_file.write_text("\n".join(f"file '{p}'" for p in concat_list), encoding="utf-8")
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        raw_concat = tmp_dir / "raw_concat.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c:a", "pcm_s16le", str(raw_concat)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_concat),
                "-af", "loudnorm=I=-15:TP=-1.5:LRA=11",
                "-ac", "2", "-ar", str(SR), "-c:a", "pcm_s16le", str(out_wav),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    out_timeline.parent.mkdir(parents=True, exist_ok=True)
    out_timeline.write_text(
        json.dumps({"fps": fps, "totalDurationSec": round(cursor, 3), "totalFrames": math.ceil(cursor * fps) + 30, "lines": timeline}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[audio_studio] Stitched {len(items)} dialog lines -> {out_wav} ({cursor:.2f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Video Remotion Studio Audio Engine v2")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sfx = sub.add_parser("init-sfx")
    default_sfx = str(Path(__file__).resolve().parent.parent / "sfx_library")
    p_sfx.add_argument("--out-dir", default=default_sfx)

    p_cat = sub.add_parser("concat-dialog")
    p_cat.add_argument("--manifest", required=True)
    p_cat.add_argument("--out-wav", required=True)
    p_cat.add_argument("--out-timeline", required=True)
    p_cat.add_argument("--fps", type=int, default=30)
    p_cat.add_argument("--target-wpm", type=float, default=128.0)
    p_cat.add_argument("--max-wpm", type=float, default=138.0)
    p_cat.add_argument("--speed", type=float, default=1.0)

    p_esfx = sub.add_parser("ensure-sfx", help="Check sfx_library cache or auto-search, master & cache missing SFX/ambience")
    p_esfx.add_argument("--query", required=True)
    p_esfx.add_argument("--kind", choices=["sfx", "ambience", "bgm"], default="sfx")
    p_esfx.add_argument("--save-as", default=None)
    p_esfx.add_argument("--category", default=None)
    p_esfx.add_argument("--max-dur", type=float, default=None)
    p_esfx.add_argument("--copy-to", default=None)
    p_esfx.add_argument("--allow-attribution", action="store_true")
    p_esfx.add_argument("--refresh", action="store_true")
    p_esfx.add_argument("--dry-run", action="store_true")
    p_esfx.add_argument("--library-dir", default=default_sfx)

    p_rbgm = sub.add_parser("research-bgm", help="Research & master tailored royalty-free BGM for topic & mood")
    p_rbgm.add_argument("--topic", required=True)
    p_rbgm.add_argument("--genre", default="")
    p_rbgm.add_argument("--mood", default="")
    p_rbgm.add_argument("--chapters", type=int, default=1)
    p_rbgm.add_argument("--download-top", type=int, default=1)
    p_rbgm.add_argument("--copy-to", default=None)
    p_rbgm.add_argument("--allow-attribution", action="store_true")
    p_rbgm.add_argument("--library-dir", default=default_sfx)

    p_sync = sub.add_parser("sync-script-audio", help="Resolve/cache all script SFX needs + tailored BGM into project")
    p_sync.add_argument("--sfx-needs", nargs="*", default=[])
    p_sync.add_argument("--topic", default="")
    p_sync.add_argument("--genre", default="")
    p_sync.add_argument("--mood", default="")
    p_sync.add_argument("--chapters", type=int, default=1)
    p_sync.add_argument("--project-dir", default=None)
    p_sync.add_argument("--library-dir", default=default_sfx)

    args = ap.parse_args()
    if args.cmd == "init-sfx":
        init_sfx(Path(args.out_dir))
    elif args.cmd == "concat-dialog":
        concat_dialog(
            Path(args.manifest),
            Path(args.out_wav),
            Path(args.out_timeline),
            args.fps,
            target_wpm=args.target_wpm,
            max_wpm=args.max_wpm,
            speed_override=args.speed,
        )
    else:
        import audio_research as ar

        lib = Path(args.library_dir)
        if args.cmd == "ensure-sfx":
            res = ar.cmd_ensure_sfx(
                query=args.query,
                kind=args.kind,
                save_as=args.save_as,
                category=args.category,
                max_dur=args.max_dur,
                copy_to=args.copy_to,
                allow_attribution=args.allow_attribution,
                refresh=args.refresh,
                dry_run=args.dry_run,
                library_dir=lib,
            )
        elif args.cmd == "research-bgm":
            res = ar.cmd_research_bgm(
                topic=args.topic,
                genre=args.genre,
                mood=args.mood,
                chapters=args.chapters,
                download_top=args.download_top,
                copy_to=args.copy_to,
                allow_attribution=args.allow_attribution,
                library_dir=lib,
            )
        else:
            needs: list[str] = []
            for item in args.sfx_needs:
                needs.extend([s.strip() for s in item.split(",") if s.strip()])
            res = ar.cmd_sync_script_audio(
                sfx_needs=needs,
                topic=args.topic,
                genre=args.genre,
                mood=args.mood,
                chapters=args.chapters,
                project_dir=args.project_dir,
                library_dir=lib,
            )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res.get("ok"):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
