#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
longform.py - paragraph-by-paragraph generation for long Khmer texts.

A 2 B TTS model degrades on very long inputs, so a long article is split into
speakable units, each unit is synthesised on its own, and the resulting clips
are stitched back into one continuous WAV.

Splitting rules
  1. paragraphs      blank line, else a single newline (see split_paragraphs)
  2. sentences       ។  ៕  ៖  ?  !  and a Latin '.' followed by whitespace
  3. units           short sentences are merged up to MAX_CHARS, long ones are
                     hard-wrapped on a space so no single request gets huge

Pauses when stitching: 120 ms between sentences of the same paragraph,
320 ms between paragraphs (both tunable).
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import soundfile as sf

from voxcpm_khmer import KhmerTTS, normalize_khmer

# Khmer sentence enders (khan, reahmuk, camnuc pii kuuh) plus ? and !
SENT_RE = re.compile(r"(?<=[\u17D4\u17D5\u17D6?!])\s*|(?<=[^.]\.)\s+(?=\S)|\n+")
PARA_RE = re.compile(r"\n\s*\n+")

MAX_CHARS = 110     # shorter units keep the AudioVAE decode inside 8 GB of VRAM
MIN_CHARS = 12

# Duration sanity check. Khmer narration runs ~13 characters per second of audio;
# a take outside [MIN_RATIO, MAX_RATIO] × that is treated as a badcase (EOS too
# early, or a runaway take that repeats itself) and regenerated with a new seed.
CHARS_PER_SEC = 13.0
TOKENS_PER_SEC = 6.25          # VoxCPM2 audio token rate
MIN_RATIO = 0.55
MAX_RATIO = 1.9
MAX_TRIES = 3


def _expected_seconds(text: str) -> float:
    return max(1.0, len(text) / CHARS_PER_SEC)


@dataclass
class Unit:
    index: int          # 1-based position in the whole text
    paragraph: int      # 1-based paragraph number
    text: str

    def as_dict(self) -> dict:
        return asdict(self)


def split_paragraphs(text: str) -> list[str]:
    """Blank line first; if the text has none, every non-empty line is a paragraph."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = [b.strip() for b in PARA_RE.split(text)]
    blocks = [b for b in blocks if b]
    if len(blocks) == 1:
        lines = [ln.strip() for ln in blocks[0].split("\n")]
        lines = [ln for ln in lines if ln]
        if len(lines) > 1:
            blocks = lines
    return blocks


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in SENT_RE.split(text)]
    return [p for p in parts if p]


def _wrap(block: str, max_chars: int) -> list[str]:
    out = []
    while len(block) > max_chars:
        cut = block.rfind(" ", 0, max_chars)
        if cut < max_chars // 2:
            cut = max_chars
        out.append(block[:cut].strip())
        block = block[cut:].strip()
    if block:
        out.append(block)
    return out


def plan(text: str, max_chars: int = MAX_CHARS, min_chars: int = MIN_CHARS) -> list[Unit]:
    """Turn raw text into an ordered list of synthesis units."""
    text = normalize_khmer(text)
    if not text:
        return []

    units: list[Unit] = []
    for p_no, para in enumerate(split_paragraphs(text), start=1):
        pending = ""
        for sent in split_sentences(para):
            for piece in _wrap(sent, max_chars):
                if pending:
                    if len(pending) + len(piece) + 1 <= max_chars:
                        pending = f"{pending} {piece}"
                        continue
                    units.append(Unit(len(units) + 1, p_no, pending))
                    pending = ""
                if len(piece) < min_chars:
                    pending = piece          # too short to stand alone; merge forward
                else:
                    units.append(Unit(len(units) + 1, p_no, piece))
        if pending:
            units.append(Unit(len(units) + 1, p_no, pending))
    return units


def synthesize(tts: KhmerTTS, units: list[Unit], out_dir: str | Path, *,
               voice: str | None = None, design: str = "", style: str = "",
               cfg: float = 2.0, steps: int = 10, seed: int = 42,
               gap_in_para: float = 0.12, gap_para: float = 0.32,
               on_progress=None, should_cancel=None) -> dict:
    """Generate every unit, stitch the clips, return a manifest dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lead = ""
    if design:
        lead += f"({design})"
    if style:
        lead += f"({style})"

    clips: list[dict] = []
    pieces: list[np.ndarray] = []
    sr = None
    t_start = time.time()

    for i, u in enumerate(units, start=1):
        if should_cancel and should_cancel():
            return {"status": "cancelled", "clips": clips, "dir": str(out_dir),
                    "total_seconds": 0.0}

        clip = out_dir / f"p{u.index:03d}.wav"
        expected = _expected_seconds(u.text)
        # cap the tokens the model may emit so a runaway take cannot drone for 20 s
        cap = int(expected * TOKENS_PER_SEC * MAX_RATIO) + 30

        t0 = time.time()
        best = None
        for attempt in range(MAX_TRIES):
            tts.say(lead + u.text, out=clip, voice=voice, cfg=cfg, steps=steps,
                    seed=seed + attempt * 7919, long_form=False, gap=0.0, max_len=cap)
            info = sf.info(str(clip))
            secs = float(info.duration)
            ratio = secs / expected if expected else 1.0
            score = abs(math.log(max(ratio, 1e-3)))          # best = closest to expected
            if best is None or score < best["score"]:
                audio, rate = sf.read(str(clip), dtype="float32")
                best = {"score": score, "ratio": ratio, "seconds": secs,
                        "tries": attempt + 1, "audio": audio, "rate": rate}
            if MIN_RATIO <= ratio <= MAX_RATIO:
                break

        sf.write(str(clip), best["audio"], best["rate"], subtype="PCM_16")
        sr = sr or best["rate"]

        clips.append({**u.as_dict(), "file": str(clip),
                      "seconds": round(best["seconds"], 2),
                      "tries": best["tries"], "ratio": round(best["ratio"], 2),
                      "compute_seconds": round(time.time() - t0, 1)})
        if on_progress:
            on_progress(len(clips), len(units), clips[-1])

        pieces.append(np.asarray(best["audio"], dtype=np.float32).reshape(-1))
        if i < len(units):
            nxt = units[i]
            gap = gap_para if nxt.paragraph != u.paragraph else gap_in_para
            pieces.append(np.zeros(int(rate * gap), dtype=np.float32))

    if not pieces:
        raise ValueError("nothing to synthesise")

    audio = np.concatenate(pieces)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.98:
        audio = audio / peak * 0.95

    full = out_dir / "full.wav"
    sf.write(str(full), audio, sr, subtype="PCM_16")

    manifest = {
        "status": "done",
        "output": str(full),
        "dir": str(out_dir),
        "sample_rate": sr,
        "total_seconds": round(len(audio) / sr, 2),
        "compute_seconds": round(time.time() - t_start, 1),
        "paragraphs": len({u.paragraph for u in units}),
        "units": clips,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
