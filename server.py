#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
server.py - local web UI for Khmer TTS + voice cloning (VoxCPM2).

    start_webui.bat            (Windows, double-click)
    python server.py --port 7861

Everything is stdlib + the installed voxcpm stack; no internet, no CDN.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import threading
import time
import traceback
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from voxcpm_khmer import (HERE, KhmerTTS, Voice, VoiceStore, normalize_khmer,
                          split_sentences, AllocatorError)
import longform

WEB_DIR = HERE / "web"
TTS = KhmerTTS(load_denoiser=False)
LOCK = threading.Lock()          # the model is not re-entrant
STARTED = time.time()

# The HTTP socket is opened before the 2B model is loaded (which takes 30-60 s),
# so the page is reachable immediately and can show a "loading" state instead of
# the browser hitting a refused connection.
READY = threading.Event()
LOAD_STATE = {"error": ""}


def _load_model_bg():
    try:
        TTS.load()
        READY.set()
    except Exception as e:
        LOAD_STATE["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()


def _require_ready(handler) -> bool:
    if READY.is_set():
        return True
    handler._json({
        "error": "model still loading - try again in a moment",
        "loading": True,
        "detail": LOAD_STATE["error"],
    }, 503)
    return False


# --------------------------------------------------------------- long-form jobs

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _recover_allocator():
    """Reload the model after a CUDA allocator fault (no in-process repair exists)."""
    print("[web] CUDA allocator fault - reloading model", flush=True)
    with JOBS_LOCK:
        READY.clear()
    try:
        KhmerTTS.reset()
    except Exception:
        traceback.print_exc()
    threading.Thread(target=_load_model_bg, daemon=True).start()


class _LockedTTS:
    """Serialise each unit's generation against the interactive endpoints."""

    def __init__(self, tts):
        self._tts = tts

    def say(self, *a, **kw):
        with LOCK:
            return self._tts.say(*a, **kw)


def _run_long(job: dict, units, opts: dict):
    out = Path(job["dir"])

    def progress(done, total, clip):
        with JOBS_LOCK:
            job["done"] = done
            job["units"].append(clip)
            job["elapsed"] = round(time.time() - job["t0"], 1)

    try:
        res = longform.synthesize(_LockedTTS(TTS), units, out, on_progress=progress,
                                  should_cancel=lambda: job["cancel"], **opts)
        with JOBS_LOCK:
            job["elapsed"] = round(time.time() - job["t0"], 1)
            if res.get("status") == "cancelled":
                job["status"] = "cancelled"
            else:
                job["status"] = "done"
                job["output"] = res["output"]
                job["total_seconds"] = res["total_seconds"]
                job["paragraphs"] = res.get("paragraphs", 0)
    except Exception as e:
        traceback.print_exc()
        if isinstance(e, AllocatorError):
            _recover_allocator()
        with JOBS_LOCK:
            job["status"] = "error"
            job["error"] = f"{type(e).__name__}: {e}"
            job["elapsed"] = round(time.time() - job["t0"], 1)


def _public_job(job: dict) -> dict:
    with JOBS_LOCK:
        return {
            "id": job["id"],
            "status": job["status"],
            "total": job["total"],
            "done": job["done"],
            "elapsed": job.get("elapsed", 0),
            "units": list(job["units"]),
            "output": job["output"],
            "error": job["error"],
            "total_seconds": job.get("total_seconds", 0),
            "paragraphs": job.get("paragraphs", 0),
        }


# --------------------------------------------------------------------------- helpers

def wav_to_b64(path: Path) -> dict:
    data = path.read_bytes()
    with wave.open(io.BytesIO(data)) as w:
        sr, frames = w.getframerate(), w.getnframes()
    return {
        "audio": base64.b64encode(data).decode("ascii"),
        "mime": "audio/wav",
        "sample_rate": sr,
        "seconds": round(frames / sr, 2) if sr else 0,
    }


def b64_to_wav(b64: str, dest: Path) -> Path:
    raw = base64.b64decode(b64.split(",")[-1])
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    return dest


def voice_catalog() -> list[dict]:
    out = []
    for v in VoiceStore().list():
        kind = "clone" if v.reference else ("design" if v.design else "unknown")
        out.append({
            "name": v.name,
            "kind": kind,
            "reference": v.reference,
            "transcript": v.transcript,
            "style": v.style,
            "design": v.design,
            "note": v.note,
        })
    return out


# --------------------------------------------------------------------------- handler

class ExclusiveHTTPServer(ThreadingHTTPServer):
    """Refuse a second instance.

    Windows lets two sockets bind the same port when SO_REUSEADDR is set, which
    silently starts a *second* copy of the 2B model on the same GPU - that is what
    exhausts 8 GB of VRAM and triggers the CUDA allocator assert. SO_EXCLUSIVEADDRUSE
    makes the duplicate bind fail loudly instead.
    """

    allow_reuse_address = False

    def server_bind(self):
        if os.name == "nt":
            import socket
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class Handler(BaseHTTPRequestHandler):
    server_version = "KhmerVox/1.0"

    # -- plumbing
    def log_message(self, fmt, *args):
        print(f"[web] {self.address_string()} {fmt % args}", flush=True)

    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    # -- routes
    def do_GET(self):
        p = urlparse(self.path).path
        if p in ("/", "/index.html"):
            f = WEB_DIR / "index.html"
            if not f.exists():
                return self._send(500, b"web/index.html missing", "text/plain")
            return self._send(200, f.read_bytes(), "text/html; charset=utf-8")
        if p == "/api/voices":
            return self._json({"voices": voice_catalog()})
        if p.startswith("/api/long/"):
            return self.api_long_get(p)
        if p.startswith("/api/buzz/"):
            return self.api_buzz_status(p)
        if p == "/api/health":
            vram = {}
            try:
                import torch
                if torch.cuda.is_available():
                    free, total = torch.cuda.mem_get_info()
                    vram = {"vram_free_mb": round(free / 1024**2),
                            "vram_total_mb": round(total / 1024**2)}
            except Exception:
                pass
            return self._json({"ok": True, "uptime": round(time.time() - STARTED, 1),
                               "model_loaded": READY.is_set(),
                               "loading": not READY.is_set(),
                               "detail": LOAD_STATE["error"], **vram})
        if p == "/favicon.ico":
            return self._send(204, b"")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        p = urlparse(self.path).path
        try:
            body = self._read_json()
        except Exception as e:
            return self._json({"error": f"bad json: {e}"}, 400)

        try:
            if p == "/api/tts":
                return self.api_tts(body)
            if p == "/api/voices":
                return self.api_enroll(body)
            if p == "/api/long":
                return self.api_long_start(body)
            if p == "/api/long/cancel":
                return self.api_long_cancel(body)
            if p == "/api/preview":
                return self.api_preview(body)
            if p == "/api/reset":
                _recover_allocator()
                return self._json({"ok": True, "loading": True})
            if p == "/api/buzz":
                return self.api_buzz(body)
            self._json({"error": "not found"}, 404)
        except AllocatorError as e:
            traceback.print_exc()
            _recover_allocator()
            self._json({"error": str(e), "loading": True, "recovered": True}, 503)
        except Exception as e:
            traceback.print_exc()
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    # -- endpoints
    def api_tts(self, body: dict):
        if not _require_ready(self):
            return
        text = normalize_khmer(body.get("text", ""))
        if not text:
            return self._json({"error": "empty text"}, 400)
        voice = (body.get("voice") or "").strip()
        if voice.lower() in ("none", "default", "—"):
            voice = ""
        out = Path(os.environ.get("VOXCPM_OUTPUTS", r"C:\voxcpm2-khmer-runtime\outputs"))
        out.mkdir(parents=True, exist_ok=True)
        dest = out / f"ui-{time.strftime('%Y%m%d-%H%M%S')}.wav"

        t0 = time.time()
        with LOCK:
            TTS.say(
                text,
                out=dest,
                voice=voice or None,
                design=(body.get("design") or "").strip(),
                style=(body.get("style") or "").strip(),
                cfg=float(body.get("cfg") or 2.0),
                steps=int(body.get("steps") or 10),
                seed=int(body["seed"]) if body.get("seed") not in (None, "") else 42,
            )
        info = wav_to_b64(dest)
        info.update({"elapsed": round(time.time() - t0, 2), "text": text,
                     "chunks": len(split_sentences(text)), "file": str(dest)})
        self._json(info)

    def api_preview(self, body: dict):
        """Speak a short sample of an existing voice without saving anything."""
        if not _require_ready(self):
            return
        voice = (body.get("voice") or "").strip()
        text = normalize_khmer(body.get("text") or "សួស្តី ខ្ញុំឈ្មោះ វីអូអេក ស៊ីភីអឹម។")
        dest = Path(os.environ.get("VOXCPM_OUTPUTS", r"C:\voxcpm2-khmer-runtime\outputs")) / \
            f"preview-{time.strftime('%H%M%S')}.wav"
        with LOCK:
            TTS.say(text, out=dest, voice=voice or None, long_form=False)
        self._json(wav_to_b64(dest))

    def api_enroll(self, body: dict):
        if not _require_ready(self):
            return
        name = (body.get("name") or "").strip()
        wav_b64 = body.get("wav") or ""
        if not name:
            return self._json({"error": "name required"}, 400)
        if not wav_b64:
            return self._json({"error": "recording required"}, 400)

        refs = Path(os.environ.get("VOXCPM_REFS", r"C:\voxcpm2-khmer-runtime\refs"))
        refs.mkdir(parents=True, exist_ok=True)
        from voxcpm_khmer import slugify

        # keep the real container extension (mp3 stays mp3) so decoding is unambiguous
        src_name = (body.get("filename") or "").strip()
        ext = Path(src_name).suffix.lower() if src_name else ".wav"
        if ext not in (".wav", ".mp3", ".flac", ".ogg", ".opus", ".aiff", ".aif"):
            ext = ".wav"
        dest = refs / f"{slugify(name)}{ext}"
        b64_to_wav(wav_b64, dest)

        # verify the clip actually decodes before it becomes a selectable voice
        try:
            import soundfile as sf
            info = sf.info(str(dest))
            seconds = info.frames / float(info.samplerate or 1)
        except Exception as e:
            dest.unlink(missing_ok=True)
            return self._json({"error": f"cannot decode audio: {e}"}, 400)
        if seconds < 1.0:
            dest.unlink(missing_ok=True)
            return self._json({"error": f"clip too short ({seconds:.1f}s), need at least 1s"}, 400)

        with LOCK:
            v = TTS.enroll(name, dest, transcript=(body.get("transcript") or ""),
                           style=(body.get("style") or ""),
                           design=(body.get("design") or ""),
                           note=(body.get("note") or ""), copy_audio=False)
        self._json({"ok": True, "voice": v.name, "reference": v.reference,
                    "seconds": round(seconds, 2)})

    # -- Buzz (transcription) ---------------------------------------------
    def api_buzz(self, body: dict):
        raw = (body.get("path") or "").strip()
        if not raw:
            return self._json({"error": "path required"}, 400)
        path = Path(raw).resolve()
        if not path.is_file():
            return self._json({"error": f"file not found: {path}"}, 404)
        try:
            path.relative_to(OUTPUTS.resolve())
        except ValueError:
            return self._json({"error": "only audio generated by this studio can be sent"}, 400)
        if not BUZZ_EXE.is_file():
            return self._json({"error": f"Buzz not found at {BUZZ_EXE}"}, 400)

        if _buzz_running() and not body.get("force"):
            return self._json({
                "error": "Buzz is already open. Close it first (two instances fight over "
                         "its log file), then press again.",
                "buzz_running": True,
            }, 409)

        size = (body.get("model_size") or "small").lower()
        if size not in BUZZ_MODELS:
            size = "small"

        # whisper runs much faster with the 5.5 GB TTS model out of the way: with the
        # model resident a 10 s clip took 87 s, without it 42 s (measured).
        freed = False
        want_free = body.get("free_vram", True)
        if want_free or size in ("small", "medium", "large"):
            with LOCK:
                KhmerTTS.reset()
            READY.clear()
            freed = True

        cmd = [str(BUZZ_EXE), "add", "--txt", "--hide-gui",
               "--language", "km", "--model-type", "whisper",
               "--model-size", size, str(path)]
        print("[web] buzz:", " ".join(cmd), flush=True)

        log_path = path.parent / f"buzz-{time.strftime('%Y%m%d-%H%M%S')}-{size}.log"
        log_fh = open(log_path, "wb")
        proc = subprocess.Popen(cmd, cwd=str(BUZZ_EXE.parent),
                                stdout=log_fh, stderr=subprocess.STDOUT)

        job = {
            "id": str(proc.pid),
            "pid": proc.pid,
            "proc": proc,
            "file": str(path),
            "dir": str(path.parent),
            "prefix": path.stem,
            "model": size,
            "log": str(log_path),
            "status": "running",
            "started": time.time(),
            "freed_vram": freed,
            "exit_code": None,
            "transcript": "",
            "text": "",
        }
        with BUZZ_LOCK:
            BUZZ_JOBS[job["id"]] = job
        threading.Thread(target=_buzz_watch, args=(job,), daemon=True).start()

        if freed:
            def _after():
                proc.wait()
                threading.Thread(target=_load_model_bg, daemon=True).start()
            threading.Thread(target=_after, daemon=True).start()

        self._json({
            "ok": True,
            "id": job["id"],
            "model": size,
            "output_directory": str(path.parent),
            "name_prefix": path.stem,
            "freed_vram": freed,
            "buzz_pid": proc.pid,
            "log": str(log_path),
            "note": "Buzz writes '<name> (transcribed on <date>).txt' next to the audio.",
        })

    def api_buzz_status(self, path: str):
        jid = path.strip("/").split("/")[-1]
        with BUZZ_LOCK:
            job = BUZZ_JOBS.get(jid)
        if not job:
            return self._json({"error": "unknown buzz job"}, 404)
        tail = ""
        try:
            p = Path(job["log"])
            if p.exists():
                with open(p, "rb") as f:
                    f.seek(max(0, p.stat().st_size - 1500))
                    lines = f.read().decode("utf-8", "replace").strip().splitlines()
                tail = "\n".join(lines[-3:])
        except Exception:
            pass
        with BUZZ_LOCK:
            out = {
                "id": job["id"],
                "status": job["status"],
                "model": job["model"],
                "elapsed": round(time.time() - job["started"], 1),
                "exit_code": job["exit_code"],
                "transcript": job["transcript"],
                "text": job["text"],
                "log": job["log"],
                "freed_vram": job.get("freed_vram", False),
                "tail": tail,
            }
        self._json(out)

    # -- long-form --------------------------------------------------------
    def api_long_start(self, body: dict):
        if not _require_ready(self):
            return
        units = longform.plan(body.get("text") or "")
        if not units:
            return self._json({"error": "empty text"}, 400)
        if len(units) > 400:
            return self._json({"error": f"{len(units)} sentences is too many for one run, "
                                        "split the text in two"}, 400)

        with JOBS_LOCK:
            for j in JOBS.values():
                if j["status"] == "running":
                    return self._json(
                        {"error": "another long job is still running", "id": j["id"]}, 409)

        import uuid
        job_id = uuid.uuid4().hex[:8]
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_dir = OUTPUTS / f"long-{stamp}-{job_id}"
        voice = (body.get("voice") or "").strip() or None
        job = {
            "id": job_id, "status": "running", "total": len(units), "done": 0,
            "units": [], "output": "", "error": "", "t0": time.time(), "cancel": False,
            "dir": str(out_dir),
        }
        with JOBS_LOCK:
            JOBS[job_id] = job

        opts = {
            "voice": voice,
            "design": (body.get("design") or "").strip(),
            "style": (body.get("style") or "").strip(),
            "cfg": float(body.get("cfg") or 2.0),
            "steps": int(body.get("steps") or 10),
            "gap_para": float(body.get("gap_para") or 0.32),
        }
        threading.Thread(target=_run_long, args=(job, units, opts), daemon=True).start()
        self._json({"id": job_id, "total": len(units),
                    "paragraphs": len({u.paragraph for u in units})})

    def api_long_cancel(self, body: dict):
        job = JOBS.get((body.get("id") or "").strip())
        if not job:
            return self._json({"error": "unknown job"}, 404)
        job["cancel"] = True
        self._json({"ok": True, "status": job["status"]})

    def api_long_get(self, path: str):
        parts = path.strip("/").split("/")      # api, long, <id>[, clip, <n>]
        if len(parts) < 3:
            return self._json({"error": "bad request"}, 400)
        job = JOBS.get(parts[2])
        if not job:
            return self._json({"error": "unknown job"}, 404)

        if len(parts) == 3:
            return self._json(_public_job(job))

        if len(parts) == 5 and parts[3] == "clip":
            want = parts[4]
            for u in list(job["units"]):
                if str(u.get("index")) == want:
                    f = Path(u["file"])
                    if f.exists():
                        return self._send(200, f.read_bytes(), "audio/wav")
            return self._json({"error": "clip not ready"}, 404)

        if len(parts) == 4 and parts[3] == "full":
            out = job.get("output")
            if out and Path(out).exists():
                return self._send(200, Path(out).read_bytes(), "audio/wav")
            return self._json({"error": "not ready"}, 404)

        self._json({"error": "not found"}, 404)


OUTPUTS = Path(os.environ.get("VOXCPM_OUTPUTS", r"C:\voxcpm2-khmer-runtime\outputs"))
BUZZ_EXE = Path(os.environ.get("BUZZ_EXE", r"D:\Buzz\Buzz\Buzz.exe"))
BUZZ_MODELS = ("tiny", "base", "small", "medium", "large")
BUZZ_JOBS: dict[str, dict] = {}
BUZZ_LOCK = threading.Lock()


def _buzz_find_transcript(directory: Path, stem: str) -> Path | None:
    """Buzz writes '<stem> (transcribed on <date>).txt' next to the audio."""
    best = None
    for p in Path(directory).glob("*.txt"):
        if p.name.startswith(stem) and "(transcribed on" in p.name:
            if best is None or p.stat().st_mtime > best.stat().st_mtime:
                best = p
    return best


def _buzz_watch(job: dict):
    proc = job["proc"]
    try:
        code = proc.wait()
    except Exception:
        code = -1
    found = None
    for _ in range(12):                      # give the writer a moment to flush
        found = _buzz_find_transcript(Path(job["dir"]), job["prefix"])
        if found:
            break
        time.sleep(0.5)
    text = ""
    if found:
        try:
            text = found.read_text(encoding="utf-8", errors="replace").strip()[:4000]
        except Exception:
            pass
    with BUZZ_LOCK:
        job.update({
            "status": "done" if found else "failed",
            "exit_code": code,
            "transcript": str(found) if found else "",
            "text": text,
            "finished": time.time(),
        })
    print(f"[web] buzz finished: status={job['status']} exit={code} "
          f"file={job.get('transcript', '')}", flush=True)


def _buzz_running() -> bool:
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Buzz.exe", "/NH"],
                             capture_output=True, text=True, timeout=10)
        return "buzz.exe" in (out.stdout or "").lower()
    except Exception:
        return False


def wav_seconds(p: Path) -> float:
    try:
        with wave.open(str(p)) as w:
            return w.getnframes() / float(w.getframerate() or 1)
    except Exception:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-preload", action="store_true",
                    help="do not start the model load until the first request")
    a = ap.parse_args()

    # Bind the socket first so the page is reachable while the model loads.
    try:
        srv = ExclusiveHTTPServer((a.host, a.port), Handler)
    except OSError as e:
        print(f"[web] cannot listen on {a.host}:{a.port} - {e}", flush=True)
        print(f"[web] is Khmer Voice Studio already running? open http://{a.host}:{a.port}", flush=True)
        return 1

    url = f"http://{a.host}:{a.port}"
    print(f"[web] Khmer TTS listening at {url}", flush=True)

    if not a.no_preload:
        print("[web] loading VoxCPM2 in the background (20-60 s, page is already usable)...",
              flush=True)
        threading.Thread(target=_load_model_bg, daemon=True).start()
    else:
        READY.set()          # load lazily on the first generation request

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] bye", flush=True)
    return 0


if __name__ == "__main__":
    main()
