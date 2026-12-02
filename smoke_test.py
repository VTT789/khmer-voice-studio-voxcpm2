#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
smoke_test.py - verify the install end to end and produce demo audio.

    python smoke_test.py --out C:\\temp\\demo [--ref path\\to\\reference.wav]

Checks, in order:
  1. torch sees the GPU and how much VRAM it has
  2. the model loads and reports its sample rate
  3. plain Khmer synthesis (invented voice)
  4. voice design from a text description
  5. cloning from a reference clip, if one is given
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"C:\voxcpm2-khmer-runtime\outputs\smoke")
    ap.add_argument("--ref", default="")
    ap.add_argument("--text", default="សួស្តី! នេះជាសំឡេងខ្មែរដែលបង្កើតដោយ VoxCPM2។")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 66)
    import torch
    print("torch", torch.__version__, "| cuda build", torch.version.cuda,
          "| available", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"gpu: {p.name}  {p.total_memory / 1024**3:.1f} GB  sm_{p.major}{p.minor}")
        free, total = torch.cuda.mem_get_info()
        print(f"free VRAM: {free / 1024**3:.2f} / {total / 1024**3:.2f} GB")
    print("=" * 66)

    from voxcpm_khmer import KhmerTTS, normalize_khmer

    tts = KhmerTTS(load_denoiser=False)
    t0 = time.time()
    tts.load()
    print(f"load: {time.time() - t0:.1f}s | sample rate {tts.sample_rate}")

    print("generate() accepts:", sorted(tts._kwargs or []))

    cases = [("01-default", {}, a.text),
             ("02-design", {"design": "a warm, gentle female voice in her 30s, calm"}, a.text)]
    if a.ref:
        cases.append(("03-clone", {"reference": a.ref}, a.text))
        cases.append(("04-clone-style", {"reference": a.ref, "style": "slow, soft"}, a.text))

    for name, kw, text in cases:
        try:
            t = time.time()
            p = tts.say(normalize_khmer(text), out=out / f"{name}.wav", **kw)
            print(f"[ok] {name:14s} {p}  ({time.time() - t:.1f}s)")
        except Exception:
            print(f"[FAIL] {name}")
            traceback.print_exc()

    if torch.cuda.is_available():
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
    print("done ->", out)


if __name__ == "__main__":
    sys.exit(main())
