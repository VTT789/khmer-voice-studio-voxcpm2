#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
fetch.py - resumable multi-connection HTTP(S) downloader.

pip/huggingface downloads are single-stream, which caps us at the per-connection
speed of the CDN (~1.3 MB/s here) even when the line can do 3+ MB/s. This splits
the file into N ranges and fetches them in parallel, writing straight into a
pre-allocated file so no concatenation step is needed.

    python fetch.py URL DEST [--conns 8] [--retries 5]
    python fetch.py --check DEST          # report size on disk
"""
from __future__ import annotations

import argparse
import os
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

CTX = ssl.create_default_context()
CHUNK = 262144
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) fetch/1.0"


def head_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, context=CTX, timeout=30) as r:
        n = r.headers.get("Content-Length")
        return int(n) if n else None


def fetch_range(url: str, dest: Path, start: int, end: int, counter: dict, lock, retries=5):
    """Download [start, end] inclusive into dest at the right offsets."""
    pos = start
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={pos}-{end}", "User-Agent": UA})
            with urllib.request.urlopen(req, context=CTX, timeout=60) as r, \
                    open(dest, "r+b") as f:
                f.seek(pos)
                while pos <= end:
                    block = r.read(min(CHUNK, end - pos + 1))
                    if not block:
                        break
                    f.write(block)
                    pos += len(block)
                    with lock:
                        counter["done"] += len(block)
            if pos > end:
                return
        except Exception as e:
            if attempt == retries:
                counter["errors"].append(f"range {start}-{end}: {type(e).__name__}: {e}")
                return
            time.sleep(min(2 * attempt, 10))


def download(url: str, dest: Path, conns: int = 8, retries: int = 5) -> Path:
    size = head_size(url)
    if not size:
        # no Content-Length: fall back to a plain streaming download
        print("[fetch] no length; single stream", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, context=CTX, timeout=60) as r, open(dest, "wb") as f:
            while True:
                b = r.read(CHUNK * 4)
                if not b:
                    break
                f.write(b)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        print(f"[fetch] already complete: {dest} ({size / 1e9:.2f} GB)", flush=True)
        return dest

    print(f"[fetch] {dest.name}: {size / 1e9:.2f} GB over {conns} connections", flush=True)
    with open(dest, "wb") as f:
        f.truncate(size)

    step = (size + conns - 1) // conns
    ranges = [(i * step, min(size - 1, (i + 1) * step - 1)) for i in range(conns)]
    counter = {"done": 0, "errors": []}
    lock = threading.Lock()

    def report():
        last, t0, last_t = 0, time.time(), time.time()
        while any(t.is_alive() for t in threads):
            time.sleep(2)
            with lock:
                done = counter["done"]
            now = time.time()
            speed = (done - last) / 1e6 / max(now - last_t, 1e-6)
            last, last_t = done, now
            pct = done / size * 100
            eta = (size - done) / max(speed * 1e6, 1)
            print(f"[fetch] {pct:5.1f}%  {done / 1e9:5.2f}/{size / 1e9:.2f} GB  "
                  f"{speed:5.2f} MB/s  eta {eta / 60:4.1f} min", flush=True)

    threads = [threading.Thread(target=fetch_range, args=(url, dest, a, b, counter, lock, retries),
                                daemon=True) for a, b in ranges]
    for t in threads:
        t.start()
    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    for t in threads:
        t.join()
    reporter.join(timeout=3)

    got = dest.stat().st_size
    if counter["errors"]:
        print("[fetch] errors: " + "; ".join(counter["errors"][:3]), flush=True)
        return dest
    print(f"[fetch] done: {got / 1e9:.2f} GB", flush=True)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?")
    ap.add_argument("dest", nargs="?")
    ap.add_argument("--conns", type=int, default=8)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--check")
    a = ap.parse_args()
    if a.check:
        p = Path(a.check)
        print(f"{p}: {p.stat().st_size / 1e9:.2f} GB" if p.exists() else "missing")
        return 0
    if not a.url or not a.dest:
        ap.error("need URL and DEST")
    download(a.url, Path(a.dest), conns=a.conns, retries=a.retries)
    return 0


if __name__ == "__main__":
    sys.exit(main())
