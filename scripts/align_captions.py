#!/usr/bin/env python3
"""
Generate word-level timestamps & IG Reels 2-4 word caption chunks from any WAV/MP3.
Uses local Hugging Face faster-whisper-base (CPU int8) + ffprobe exact duration,
plus per-line dialogue clamping (`--dialogue-json` or auto-detected `<stem>_dialogue.json`)
so whispered/gasped horror lines NEVER drop, speakers NEVER bleed across chunks,
and Indonesian spelling stays 100% typo-free.
"""
import argparse
import difflib
import json
import math
import os
import re
import subprocess
from pathlib import Path
import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from faster_whisper import WhisperModel

EXPR_TAG_RE = re.compile(r"</?[a-zA-Z_-]+>")
NORM_RE = re.compile(r"[^a-z0-9]+")


def _norm_tok(tok: str) -> str:
    return NORM_RE.sub("", (tok or "").lower())


def decode_audio_ffmpeg(path: str, sr: int = 16000) -> np.ndarray:
    raw = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", path,
            "-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1",
        ]
    )
    return np.frombuffer(raw, dtype=np.float32)


def ffprobe_duration(path: str) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            path,
        ],
        text=True,
    ).strip()
    return float(out)


def _token_weight(tok: str) -> float:
    base = float(max(2, len(_norm_tok(tok)) or len(tok)))
    if re.search(r"[.!?…]$", tok):
        base += 2.2
    elif re.search(r"[,;:]$", tok):
        base += 1.2
    return base


def distribute_words_in_span(
    tokens: list[str],
    span_start: float,
    span_end: float,
    fps: int,
    speaker: str | None = None,
) -> list[dict]:
    if not tokens:
        return []
    span_len = max(0.08 * len(tokens), span_end - span_start)
    weights = [_token_weight(tok) for tok in tokens]
    total_w = float(sum(weights)) or 1.0
    cur_t = span_start
    out: list[dict] = []
    for idx, tok in enumerate(tokens):
        share = (weights[idx] / total_w) * span_len
        st = cur_t
        en = span_end if idx == len(tokens) - 1 else min(span_end, max(st + 0.04, cur_t + share))
        if en <= st:
            en = st + 0.04
        cur_t = en
        item = {
            "word": tok,
            "startSec": round(st, 3),
            "endSec": round(en, 3),
            "startFrame": max(0, int(round(st * fps))),
            "endFrame": max(1, int(round(en * fps))),
            "confidence": 1.0,
        }
        if speaker:
            item["speaker"] = speaker
        out.append(item)
    return out


def align_words_to_script(
    whisper_words: list[dict],
    script_text: str,
    fps: int,
    audio_duration: float,
    *,
    span_min: float = 0.0,
    span_max: float | None = None,
    speaker: str | None = None,
) -> list[dict]:
    """Map Whisper word timestamps onto exact ground-truth script tokens (zero-typo captions)."""
    clean_script = EXPR_TAG_RE.sub(" ", script_text or "")
    script_tokens = re.findall(r"\S+", clean_script)
    end_bound = audio_duration if span_max is None else span_max
    if not script_tokens:
        return whisper_words
    if not whisper_words:
        return distribute_words_in_span(script_tokens, span_min, end_bound, fps, speaker=speaker)

    w_norm = [_norm_tok(w["word"]) for w in whisper_words]
    s_norm = [_norm_tok(tok) for tok in script_tokens]

    sm = difflib.SequenceMatcher(None, w_norm, s_norm, autojunk=False)
    aligned: list[dict] = []
    n_w = len(whisper_words)

    def _span_for_whisper_slice(i1: int, i2: int) -> tuple[float, float]:
        if i1 < i2:
            st = max(span_min, float(whisper_words[i1]["startSec"]))
            en = min(end_bound, float(whisper_words[i2 - 1]["endSec"]))
            if en > st:
                return st, en
        prev_end = float(whisper_words[i1 - 1]["endSec"]) if i1 > 0 else span_min
        next_start = float(whisper_words[i1]["startSec"]) if i1 < n_w else end_bound
        prev_end = max(span_min, min(end_bound, prev_end))
        next_start = max(span_min, min(end_bound, next_start))
        if next_start <= prev_end:
            next_start = min(end_bound, prev_end + 0.12)
        return prev_end, next_start

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "delete":
            continue
        if tag == "equal":
            for wi, si in zip(range(i1, i2), range(j1, j2)):
                st = max(span_min, min(end_bound, float(whisper_words[wi]["startSec"])))
                en = max(st + 0.04, min(end_bound, float(whisper_words[wi]["endSec"])))
                item = {
                    "word": script_tokens[si],
                    "startSec": round(st, 3),
                    "endSec": round(en, 3),
                    "startFrame": max(0, int(round(st * fps))),
                    "endFrame": max(1, int(round(en * fps))),
                    "confidence": whisper_words[wi].get("confidence", 1.0),
                }
                if speaker:
                    item["speaker"] = speaker
                aligned.append(item)
        else:
            span_start, span_end = _span_for_whisper_slice(i1, i2)
            sub_tokens = script_tokens[j1:j2]
            aligned.extend(distribute_words_in_span(sub_tokens, span_start, span_end, fps, speaker=speaker))

    if not aligned:
        return distribute_words_in_span(script_tokens, span_min, end_bound, fps, speaker=speaker)

    # Guard against collapsed spans when Whisper missed most of a whispered/gasped line
    covered = aligned[-1]["endSec"] - aligned[0]["startSec"]
    expected = max(0.3, end_bound - span_min)
    if len(script_tokens) >= 4 and covered < expected * 0.35:
        return distribute_words_in_span(script_tokens, span_min + 0.03, max(span_min + 0.25, end_bound - 0.03), fps, speaker=speaker)

    return aligned


def group_chunks(words: list[dict], max_words: int = 4, max_chars: int = 26, pause_split: float = 0.38) -> list[dict]:
    chunks = []
    cur = []

    def flush():
        nonlocal cur
        if not cur:
            return
        chunk = {
            "text": " ".join(w["word"] for w in cur),
            "startSec": cur[0]["startSec"],
            "endSec": cur[-1]["endSec"],
            "startFrame": cur[0]["startFrame"],
            "endFrame": cur[-1]["endFrame"],
            "words": cur,
        }
        if cur[0].get("speaker"):
            chunk["speaker"] = cur[0]["speaker"]
        chunks.append(chunk)
        cur = []

    for w in words:
        if cur:
            gap = w["startSec"] - cur[-1]["endSec"]
            prev_text = cur[-1]["word"]
            cur_chars = sum(len(x["word"]) + 1 for x in cur) + len(w["word"])
            speaker_changed = bool(w.get("speaker") and cur[-1].get("speaker") and w["speaker"] != cur[-1]["speaker"])
            if (
                speaker_changed
                or len(cur) >= max_words
                or cur_chars > max_chars
                or gap >= pause_split
                or re.search(r"[.!?…,:;]$", prev_text)
            ):
                flush()
        cur.append(w)
    flush()
    return chunks


def _transcribe_per_dialogue_lines(
    model: WhisperModel,
    audio_arr: np.ndarray,
    dialogue_lines: list[dict],
    lang: str,
    fps: int,
    duration: float,
    sr: int = 16000,
) -> tuple[list[dict], list[dict]]:
    """
    Transcribe & align each dialogue line strictly inside its exact WAV timeline window.
    Disables VAD on individual trimmed dialogue windows so quiet whispers/gasps are never dropped!
    """
    all_words: list[dict] = []
    full_segments: list[dict] = []

    for line in dialogue_lines:
        raw_text = str(line.get("text") or "").strip()
        clean_text = EXPR_TAG_RE.sub(" ", raw_text).strip()
        clean_text = re.sub(r"\s+", " ", clean_text)
        if not clean_text:
            continue
        speaker = str(line.get("speaker") or "").strip() or None
        s_sec = max(0.0, float(line.get("startSec", 0.0)))
        e_sec = min(duration, float(line.get("endSec", s_sec + 0.5)))
        if e_sec <= s_sec:
            e_sec = min(duration, s_sec + 0.5)

        s_idx = max(0, int(round(s_sec * sr)))
        e_idx = min(len(audio_arr), int(round(e_sec * sr)))
        clip = audio_arr[s_idx:e_idx]

        line_whisper_words: list[dict] = []
        if len(clip) >= int(sr * 0.15):
            try:
                segs, _ = model.transcribe(
                    clip,
                    language=lang,
                    initial_prompt=clean_text[:400],
                    word_timestamps=True,
                    vad_filter=False,
                    condition_on_previous_text=False,
                )
                for seg in segs:
                    for w in (seg.words or []):
                        token = w.word.strip()
                        if not token:
                            continue
                        ws = max(s_sec, min(e_sec, s_sec + float(w.start)))
                        we = max(ws + 0.04, min(e_sec, s_sec + float(w.end)))
                        line_whisper_words.append(
                            {
                                "word": token,
                                "startSec": round(ws, 3),
                                "endSec": round(we, 3),
                                "startFrame": max(0, int(round(ws * fps))),
                                "endFrame": max(1, int(round(we * fps))),
                                "confidence": round(float(getattr(w, "probability", 1.0) or 1.0), 4),
                            }
                        )
            except Exception:
                line_whisper_words = []

        # Trim leading/trailing near-silence inside the clip to find true vocal active window
        active_start, active_end = s_sec, e_sec
        if len(clip) > 400:
            mag = np.abs(clip)
            peak = float(np.max(mag))
            if peak > 1e-4:
                nz = np.where(mag > peak * 0.04)[0]
                if len(nz) > 0:
                    active_start = max(s_sec, s_sec + float(nz[0]) / sr)
                    active_end = min(e_sec, s_sec + float(nz[-1]) / sr)
                    if active_end - active_start < 0.25:
                        active_start, active_end = s_sec, e_sec

        aligned_line = align_words_to_script(
            line_whisper_words,
            clean_text,
            fps,
            duration,
            span_min=active_start,
            span_max=active_end,
            speaker=speaker,
        )
        all_words.extend(aligned_line)
        full_segments.append(
            {
                "speaker": speaker or "",
                "text": clean_text,
                "startSec": round(aligned_line[0]["startSec"] if aligned_line else s_sec, 3),
                "endSec": round(aligned_line[-1]["endSec"] if aligned_line else e_sec, 3),
                "startFrame": aligned_line[0]["startFrame"] if aligned_line else int(round(s_sec * fps)),
                "endFrame": aligned_line[-1]["endFrame"] if aligned_line else int(round(e_sec * fps)),
            }
        )

    return all_words, full_segments


def main():
    ap = argparse.ArgumentParser(description="Word-level caption aligner for Remotion Reels")
    ap.add_argument("--audio", required=True, help="Path to WAV/MP3 audio file")
    ap.add_argument("--out", required=True, help="Output captions JSON path")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--lang", default="id", help="Language code (default: id)")
    ap.add_argument(
        "--model",
        default=os.environ.get(
            "FASTER_WHISPER_MODEL",
            "/home/devcurl/apps/video-remotion-studio/models/faster-whisper-base"
            if Path("/home/devcurl/apps/video-remotion-studio/models/faster-whisper-base").is_dir()
            else "base",
        ),
        help="Local faster-whisper model dir or size (tiny/base/small)",
    )
    ap.add_argument("--max-words", type=int, default=4, help="Max words per Reels caption chunk")
    ap.add_argument("--buffer-frames", type=int, default=30, help="Trailing buffer frames")
    ap.add_argument("--prompt", default="", help="Optional original script text to guide exact Indonesian spelling")
    ap.add_argument(
        "--dialogue-json",
        default="",
        help="Optional per-line dialogue timeline JSON (auto-detects <stem>_dialogue.json next to audio if omitted)",
    )
    args = ap.parse_args()

    audio_path = str(Path(args.audio).resolve())
    duration = ffprobe_duration(audio_path)
    audio_arr = decode_audio_ffmpeg(audio_path, sr=16000)

    # Auto-detect companion <stem>_dialogue.json when not explicitly passed
    dialogue_path: Path | None = None
    if args.dialogue_json.strip():
        cand = Path(args.dialogue_json).resolve()
        if cand.is_file():
            dialogue_path = cand
    else:
        ap_path = Path(audio_path)
        auto_cand = ap_path.with_name(f"{ap_path.stem}_dialogue.json")
        if auto_cand.is_file():
            dialogue_path = auto_cand

    dialogue_lines: list[dict] = []
    if dialogue_path is not None:
        try:
            d_obj = json.loads(dialogue_path.read_text(encoding="utf-8"))
            if isinstance(d_obj, dict) and isinstance(d_obj.get("lines"), list) and len(d_obj["lines"]) > 0:
                dialogue_lines = d_obj["lines"]
        except Exception:
            dialogue_lines = []

    model_name_or_path = args.model
    if "/" in model_name_or_path and not Path(model_name_or_path).exists():
        model_name_or_path = "base"
    model = WhisperModel(model_name_or_path, device="cpu", compute_type="int8")

    per_line_aligned = False
    script_aligned = False
    detected_lang = args.lang

    if dialogue_lines:
        words, full_segments = _transcribe_per_dialogue_lines(
            model, audio_arr, dialogue_lines, args.lang, args.fps, duration, sr=16000
        )
        per_line_aligned = True
        script_aligned = True
    else:
        initial_hint = EXPR_TAG_RE.sub(" ", args.prompt).strip()[:600] or None
        segments, info = model.transcribe(
            audio_arr,
            language=args.lang,
            initial_prompt=initial_hint,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 250},
        )
        detected_lang = info.language

        words = []
        full_segments = []
        for seg in segments:
            for w in (seg.words or []):
                token = w.word.strip()
                if not token:
                    continue
                start_s = round(float(w.start), 3)
                end_s = round(float(w.end), 3)
                words.append(
                    {
                        "word": token,
                        "startSec": start_s,
                        "endSec": end_s,
                        "startFrame": max(0, int(round(float(w.start) * args.fps))),
                        "endFrame": max(1, int(round(float(w.end) * args.fps))),
                        "confidence": round(float(getattr(w, "probability", 1.0) or 1.0), 4),
                    }
                )
            full_segments.append({
                "text": seg.text.strip(),
                "startSec": round(float(seg.start), 3),
                "endSec": round(float(seg.end), 3),
                "startFrame": max(0, int(round(float(seg.start) * args.fps))),
                "endFrame": max(1, int(round(float(seg.end) * args.fps))),
            })

        if args.prompt.strip() and words:
            words = align_words_to_script(words, args.prompt, args.fps, duration)
            script_aligned = True

    remotion_captions = []
    clean_words = []
    for idx, item in enumerate(words):
        start_ms = int(round(float(item["startSec"]) * 1000))
        end_ms = int(round(float(item["endSec"]) * 1000))
        clean_item = {
            "word": item["word"],
            "startSec": item["startSec"],
            "endSec": item["endSec"],
            "startFrame": item["startFrame"],
            "endFrame": item["endFrame"],
        }
        if item.get("speaker"):
            clean_item["speaker"] = item["speaker"]
        clean_words.append(clean_item)
        remotion_captions.append({
            "text": item["word"] if idx == 0 else f" {item['word']}",
            "startMs": start_ms,
            "endMs": end_ms,
            "timestampMs": int((start_ms + end_ms) / 2),
            "confidence": item.get("confidence", 1.0),
        })

    chunks = group_chunks(clean_words, max_words=args.max_words)
    payload = {
        "audioFile": Path(audio_path).name,
        "language": detected_lang,
        "fps": args.fps,
        "durationSec": round(duration, 3),
        "durationInFrames": math.ceil(duration * args.fps) + args.buffer_frames,
        "scriptAligned": script_aligned,
        "perLineAligned": per_line_aligned,
        "wordCount": len(clean_words),
        "chunkCount": len(chunks),
        "segments": full_segments,
        "chunks": chunks,
        "words": clean_words,
        "remotionCaptions": remotion_captions,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[align_captions] OK -> {out_path} ({duration:.2f}s, {len(clean_words)} words, "
        f"{len(chunks)} chunks, scriptAligned={script_aligned}, perLineAligned={per_line_aligned})"
    )


if __name__ == "__main__":
    main()
