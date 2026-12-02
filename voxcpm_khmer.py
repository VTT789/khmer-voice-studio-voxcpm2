#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
voxcpm_khmer.py - Khmer text-to-speech and voice cloning on VoxCPM2.

Two ways to use it:

  1. From the command line:
        python voxcpm_khmer.py say "សួស្តី! តើអ្នកសុខសប្បាយទេ?" -o hello.wav
        python voxcpm_khmer.py say "..." --voice my-voice
        python voxcpm_khmer.py say "..." --design "a warm female voice in her 30s"
        python voxcpm_khmer.py enroll --name my-voice --audio ref.wav --transcript "..."
        python voxcpm_khmer.py list

  2. From Python:
        from voxcpm_khmer import KhmerTTS
        tts = KhmerTTS()
        tts.say("សួស្តី", out="hello.wav", voice="my-voice")

The model (openbmb/VoxCPM2, 2B, 48 kHz, 30 languages incl. Khmer) is loaded lazily
and cached for the life of the process, so server.py only pays the load cost once.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass, asdict
from pathlib import Path

# --------------------------------------------------------------------------- paths

HERE = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("VOXCPM_RUNTIME", r"C:\voxcpm2-khmer-runtime"))
MODEL_DIR = Path(os.environ.get("VOXCPM_MODEL", RUNTIME / "models" / "VoxCPM2"))
# Profiles live with the runtime: writing new files under the OneDrive-synced
# workspace path fails with ENOENT for Python processes on this machine.
VOICES_DIR = Path(os.environ.get("VOXCPM_VOICES", RUNTIME / "voices"))
OUTPUT_DIR = Path(os.environ.get("VOXCPM_OUTPUTS", RUNTIME / "outputs"))
REFS_DIR = Path(os.environ.get("VOXCPM_REFS", RUNTIME / "refs"))

# HuggingFace cache must point at the runtime, not the (OneDrive) workspace.
os.environ.setdefault("HF_HOME", str(RUNTIME / "cache"))
# NOTE: do NOT enable expandable_segments here. On an 8 GB card that is already
# ~70% full it turns a recoverable CUDA OOM into a fatal
# "!handles_.at(i) INTERNAL ASSERT FAILED at CUDACachingAllocator.cpp" crash
# inside the AudioVAE decoder. Plain allocation fails cleanly instead.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.9,max_split_size_mb:256")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SAMPLE_RATE_FALLBACK = 48000


class AllocatorError(RuntimeError):
    """CUDA allocator gave up; the model has to be reloaded."""


# --------------------------------------------------------------------------- text

# Khmer sentence enders: ។ (khan) ៕ (reahmuk) ៖ (camnuc pii kuuh)
_SENT_END = re.compile(r"(?<=[\u17D4\u17D5\u17D6])\s*|\n+")

# Characters that confuse the tokenizer / add nothing when spoken.
_JUNK = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)


def normalize_khmer(text: str) -> str:
    """Clean Khmer text without changing its meaning.

    - drops zero-width spaces/joiners (very common in copy-pasted Khmer)
    - normalises Unicode form (NFC) so vowel signs are composed consistently
    - collapses runs of whitespace
    Digits and Latin words are left alone; VoxCPM2 reads them in Khmer context.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_JUNK)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def split_sentences(text: str, max_chars: int = 110) -> list[str]:
    """Split Khmer text into speakable chunks at sentence enders.

    Khmer has no spaces between words, so we cut only at ។ ៕ ៖ and newlines,
    then glue short sentences back together and hard-wrap anything oversized.
    """
    parts: list[str] = []
    for block in _SENT_END.split(text):
        block = block.strip()
        if not block:
            continue
        while len(block) > max_chars:
            cut = block.rfind(" ", 0, max_chars)
            if cut < max_chars // 2:
                cut = max_chars
            parts.append(block[:cut].strip())
            block = block[cut:].strip()
        if block:
            parts.append(block)

    merged: list[str] = []
    for p in parts:
        if merged and len(merged[-1]) + len(p) + 1 <= max_chars:
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return merged


# --------------------------------------------------------------------------- voice profiles


@dataclass
class Voice:
    name: str
    reference: str = ""      # wav used for zero-shot cloning
    transcript: str = ""     # exact words spoken in `reference` (enables "ultimate" cloning)
    style: str = ""          # default style tag, e.g. "calm, slow"
    design: str = ""         # default voice-design description
    note: str = ""

    @property
    def slug(self) -> str:
        return slugify(self.name)


def slugify(name: str) -> str:
    """Filename-safe id that keeps Khmer script intact.

    Khmer vowel signs and diacritics are combining marks (category Mn/Mc), so a
    plain ``\\w`` filter silently drops them and different names collapse to the
    same consonant skeleton. Keep alphanumerics and combining marks.
    """
    s = unicodedata.normalize("NFC", name or "")
    kept = [ch for ch in s
            if ch.isalnum() or unicodedata.category(ch).startswith("M") or ch in " -_"]
    s = "".join(kept).strip().lower()
    s = re.sub(r"[\s_]+", "-", s).strip("-.")
    if not s:
        import hashlib
        s = "voice-" + hashlib.sha1((name or "").encode("utf-8")).hexdigest()[:6]
    return s[:64]


class VoiceStore:
    """Voice profiles live as one small JSON file per voice in VOICES_DIR."""

    def __init__(self, root: Path = VOICES_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.root / f"{slugify(name)}.json"

    def list(self) -> list[Voice]:
        out = []
        for f in sorted(self.root.glob("*.json")):
            try:
                out.append(Voice(**json.loads(f.read_text(encoding="utf-8"))))
            except Exception:
                continue
        return out

    def get(self, name: str) -> Voice | None:
        if not name:
            return None
        f = self.path(name)
        if f.exists():
            return Voice(**json.loads(f.read_text(encoding="utf-8")))
        for v in self.list():               # fall back to case-insensitive match
            if v.name.lower() == name.lower() or v.slug == slugify(name):
                return v
        return None

    def save(self, voice: Voice) -> Path:
        f = self.path(voice.name)
        f.write_text(json.dumps(asdict(voice), ensure_ascii=False, indent=2), encoding="utf-8")
        return f

    def delete(self, name: str) -> bool:
        f = self.path(name)
        if f.exists():
            f.unlink()
            return True
        return False


# --------------------------------------------------------------------------- engine


def _patch_audio_loading() -> bool:
    """Replace librosa.load with a soundfile+soxr implementation.

    VoxCPM2 loads reference/prompt audio through ``librosa.load``. On this
    Windows + librosa 1.0.1 + numpy 2.5 stack that call hangs indefinitely
    (busy CPU, no output), which made every cloning request freeze. soundfile
    and soxr do the same job in milliseconds, so we swap the function out once
    at model-load time. Returns True if the patch is active.
    """
    try:
        import librosa
        import numpy as np
        import soundfile as sf
        import soxr
    except Exception:
        return False
    if getattr(librosa.load, "_voxcpm_khmer_fast", False):
        return True

    def fast_load(path, *, sr=22050, mono=True, offset=0.0, duration=None,
                  dtype=np.float32, res_type="soxr_hq"):
        with sf.SoundFile(str(path)) as f:
            file_sr = f.samplerate
            if offset:
                f.seek(int(offset * file_sr))
            frames = int(duration * file_sr) if duration else -1
            y = f.read(frames=frames, dtype="float32", always_2d=True)
        if y.size == 0:
            raise ValueError(f"no audio frames in {path}")
        if mono:
            y = y.mean(axis=1)
        elif y.shape[1] == 1:
            y = y[:, 0]
        if sr is not None and int(sr) != file_sr:
            y = soxr.resample(y, file_sr, int(sr), quality="HQ")
        return np.ascontiguousarray(y, dtype=dtype), (int(sr) if sr else file_sr)

    fast_load._voxcpm_khmer_fast = True
    librosa.load = fast_load
    return True


class KhmerTTS:
    """Thin, defensive wrapper around voxcpm.VoxCPM."""

    _model = None
    _cpu_model = None
    _cpu_kwargs = None
    _load_lock = threading.Lock()

    def __init__(self, model_dir: str | Path | None = None, device: str | None = None,
                 load_denoiser: bool = False, verbose: bool = True):
        self.model_dir = str(model_dir or MODEL_DIR)
        # VOXCPM_DEVICE=cpu forces the CPU path (no VRAM at all, ~10x slower)
        self.device = device or os.environ.get("VOXCPM_DEVICE") or None
        self.load_denoiser = load_denoiser
        self.verbose = verbose
        self.store = VoiceStore()
        self._kwargs = None

    # -- model ------------------------------------------------------------
    def log(self, msg: str):
        if self.verbose:
            print(f"[voxcpm] {msg}", file=sys.stderr, flush=True)

    _load_lock = threading.Lock()

    def load(self):
        """Load the model once, even if several threads ask at the same time."""
        if KhmerTTS._model is not None:
            return KhmerTTS._model
        with KhmerTTS._load_lock:
            if KhmerTTS._model is not None:
                return KhmerTTS._model
            return self._load_impl()

    def _load_impl(self):
        import torch  # imported late so --help stays instant
        if not torch.cuda.is_available():
            self.log("CUDA not available - falling back to CPU (slow, ~1/10 speed)")
            os.environ["CUDA_VISIBLE_DEVICES"] = ""

        _patch_audio_loading()

        from voxcpm import VoxCPM

        t0 = time.time()
        self.log(f"loading {self.model_dir} ...")
        kwargs = {}
        sig = inspect.signature(VoxCPM.from_pretrained)
        if "load_denoiser" in sig.parameters:
            kwargs["load_denoiser"] = self.load_denoiser
        if self.device and "device" in sig.parameters:
            kwargs["device"] = self.device

        model = VoxCPM.from_pretrained(self.model_dir, **kwargs)
        if hasattr(model, "eval"):
            model.eval()
        # generate() is a thin wrapper over _generate(); inspect the real signature
        target = getattr(model, "_generate", model.generate)
        self._kwargs = set(inspect.signature(target).parameters)
        KhmerTTS._model = model
        if torch.cuda.is_available():
            self.log(f"ready in {time.time() - t0:.1f}s | "
                     f"VRAM {torch.cuda.memory_allocated() / 1024**3:.2f} GB allocated")
        else:
            self.log(f"ready in {time.time() - t0:.1f}s (CPU)")
        return model

    @property
    def sample_rate(self) -> int:
        try:
            return int(KhmerTTS._model.tts_model.sample_rate)
        except Exception:
            return SAMPLE_RATE_FALLBACK

    # -- generation -------------------------------------------------------
    def _generate(self, text: str, *, reference: str = "", transcript: str = "",
                  prompt_wav: str = "", cfg: float = 2.0, steps: int = 10,
                  seed: int | None = 42, max_len: int | None = None):
        import numpy as np
        import torch
        model = self.load()
        allowed = self._kwargs or set()
        kw = {}

        def put(key, value):
            if key in allowed and value not in (None, "", 0):
                kw[key] = value

        put("text", text)
        put("cfg_value", cfg)
        put("inference_timesteps", steps)
        put("max_len", max_len)
        # ultimate cloning: continuation from prompt audio + its transcript
        put("prompt_wav_path", prompt_wav or None)
        put("prompt_text", transcript or None)
        # isolated reference channel (timbre only)
        put("reference_wav_path", reference or None)

        if seed is not None:                     # no seed kwarg: seed the RNG instead
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        t0 = time.time()
        try:
            torch.cuda.empty_cache()          # release cached blocks before a big alloc
            wav = model.generate(**kw)
        except Exception as e:
            msg = str(e)
            low = msg.lower()
            if "internal assert" in low or "handles_" in low:
                raise AllocatorError(
                    "GPU memory allocator crashed. The model is being reloaded - "
                    "press generate again in ~30 s.") from e
            oom = ("out of memory" in low or "cudaerrormemoryallocation" in low
                   or "acceleratorerror" in low or "cuda error" in low)
            if not oom:
                raise

            # attempt 1: clear the cache and retry with a shorter cap
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            self.log(f"CUDA OOM ({free / 1024**2:.0f} MB free of {total / 1024**2:.0f} MB)"
                     " - clearing cache and retrying with a shorter cap")
            short = dict(kw)
            if short.get("max_len"):
                short["max_len"] = max(40, int(short["max_len"] * 0.6))
            short["inference_timesteps"] = max(4, int(short.get("inference_timesteps", 10)) - 3)
            try:
                wav = model.generate(**short)
            except Exception:
                # attempt 2: nothing left on the GPU - run this request on the CPU instead
                self.log("GPU still full - falling back to CPU for this request (slow)")
                wav = self._generate_on_cpu(kw)

        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if hasattr(wav, "detach"):                      # torch tensor (possibly on GPU)
            wav = wav.detach().float().cpu().numpy()
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        dur = wav.size / self.sample_rate
        self.log(f"{dur:.2f}s audio in {time.time() - t0:.2f}s")
        return wav

    # -- recovery ---------------------------------------------------------
    def _generate_on_cpu(self, kw: dict):
        """Last-resort path: run this request on the CPU when the GPU is full.

        Loaded once and cached. Slow (roughly 10x), but it never fails for lack
        of VRAM, which is what matters when a browser is holding half the card.
        """
        import torch
        from voxcpm import VoxCPM

        if KhmerTTS._cpu_model is None:
            self.log("loading a CPU copy of the model (one time, ~5 GB RAM)")
            KhmerTTS._cpu_model = VoxCPM.from_pretrained(
                self.model_dir, load_denoiser=False, device="cpu")
            target = getattr(KhmerTTS._cpu_model, "_generate", KhmerTTS._cpu_model.generate)
            KhmerTTS._cpu_kwargs = set(inspect.signature(target).parameters)

        allowed = KhmerTTS._cpu_kwargs or set()
        kw2 = {k: v for k, v in kw.items() if k in allowed}
        kw2["inference_timesteps"] = max(4, int(kw2.get("inference_timesteps", 10)) - 2)
        if kw2.get("max_len"):
            kw2["max_len"] = max(40, int(kw2["max_len"] * 0.7))
        with torch.no_grad():
            return KhmerTTS._cpu_model.generate(**kw2)

    @classmethod
    def reset(cls):
        """Drop the model and release its VRAM; the next call reloads it."""
        import gc
        KhmerTTS._model = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def say(self, text: str, out: str | Path | None = None, *, voice: str | Voice | None = None,
            reference: str = "", transcript: str = "", design: str = "", style: str = "",
            cfg: float = 2.0, steps: int = 10, seed: int | None = 42,
            long_form: bool = True, gap: float = 0.18, max_len: int | None = None) -> Path:
        """Synthesise `text` and write a 48 kHz wav. Returns the output path.

        `voice`   - profile name (or Voice object), or a path to a wav/mp3 to use directly
        `reference`/`transcript` - explicit clone source, overrides the profile
        `design`  - voice description, e.g. "warm female voice in her 30s"
        `style`   - style tag, e.g. "slow, gentle"
        """
        import numpy as np
        import soundfile as sf

        text = normalize_khmer(text)
        if not text:
            raise ValueError("empty text")

        prof = voice if isinstance(voice, Voice) else None
        if prof is None and isinstance(voice, str) and voice:
            if Path(voice).is_file():                  # a recording, not a profile name
                reference = reference or voice
            else:
                prof = self.store.get(voice)
        if prof:
            reference = reference or prof.reference or ""
            transcript = transcript or prof.transcript or ""
            design = design or prof.design
            style = style or prof.style
        if reference and not Path(reference).exists():
            raise FileNotFoundError(f"reference audio missing: {reference}")

        lead = ""
        if design:
            lead += f"({design})"
        if style:
            lead += f"({style})"

        chunks = split_sentences(text) if long_form else [text]
        if not chunks:
            raise ValueError("nothing to speak")

        pieces = []
        sr = None
        for i, chunk in enumerate(chunks):
            spoken = (lead if i == 0 else "") + chunk
            # continuation mode (prompt audio + its transcript) only makes sense for
            # the first chunk; later chunks clone timbre from the reference channel
            continuation = bool(reference and transcript) and i == 0
            wav = self._generate(
                spoken,
                reference=reference,
                transcript=transcript if continuation else "",
                prompt_wav=reference if continuation else "",
                cfg=cfg, steps=steps, seed=seed, max_len=max_len,
            )
            sr = self.sample_rate
            pieces.append(np.asarray(wav, dtype=np.float32).reshape(-1))
            if i < len(chunks) - 1 and gap > 0:
                pieces.append(np.zeros(int(sr * gap), dtype=np.float32))

        audio = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0.98:                       # keep a little headroom, avoid hard clipping
            audio = audio / peak * 0.95

        if out is None:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            out = OUTPUT_DIR / f"khmer-{stamp}.wav"
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), audio, sr, subtype="PCM_16")
        self.log(f"saved {out}  ({len(audio) / sr:.2f}s @ {sr} Hz)")
        return out

    # -- enrolment --------------------------------------------------------
    def enroll(self, name: str, audio: str | Path, transcript: str = "", style: str = "",
               design: str = "", copy_audio: bool = True, note: str = "") -> Voice:
        """Create/update a voice profile from a reference recording.

        A clean 5-15 s single-speaker clip is plenty. Supplying the exact transcript
        enables "ultimate cloning" (audio continuation), which tracks the reference
        voice more faithfully than timbre-only cloning.
        """
        src = Path(audio)
        if not src.exists():
            raise FileNotFoundError(src)
        REFS_DIR.mkdir(parents=True, exist_ok=True)
        dest = src
        if copy_audio:
            suffix = src.suffix.lower() or ".wav"
            dest = REFS_DIR / f"{slugify(name)}{suffix}"
            if src.resolve() != dest.resolve():
                dest.write_bytes(src.read_bytes())

        v = Voice(name=name, reference=str(dest), transcript=transcript.strip(),
                  style=style.strip(), design=design.strip(), note=note.strip())
        self.store.save(v)
        self.log(f"voice '{name}' saved ({dest})")
        return v


# --------------------------------------------------------------------------- CLI


def cmd_say(a):
    tts = KhmerTTS(load_denoiser=False)
    out = tts.say(a.text, out=a.out, voice=a.voice, design=a.design, style=a.style,
                  cfg=a.cfg, steps=a.steps, seed=a.seed)
    print(out)


def cmd_enroll(a):
    tts = KhmerTTS(verbose=True)
    v = tts.enroll(a.name, a.audio, transcript=a.transcript, style=a.style, design=a.design)
    print(json.dumps(asdict(v), ensure_ascii=False, indent=2))


def cmd_long(a):
    import longform
    text = Path(a.file).read_text(encoding="utf-8") if a.file else a.text
    units = longform.plan(text)
    if not units:
        raise SystemExit("nothing to speak")
    print(f"{len(units)} units, {len({u.paragraph for u in units})} paragraphs", file=sys.stderr)

    tts = KhmerTTS()
    out_dir = Path(a.out).with_suffix("") if a.out else (OUTPUT_DIR / time.strftime("long-%Y%m%d-%H%M%S"))

    def prog(done, total, clip):
        print(f"  [{done}/{total}] {clip['seconds']:5.2f}s  {clip['text'][:48]}", file=sys.stderr, flush=True)

    res = longform.synthesize(tts, units, out_dir, voice=a.voice, design=a.design,
                              style=a.style, cfg=a.cfg, steps=a.steps, seed=a.seed,
                              gap_para=a.gap_para, on_progress=prog)
    print(json.dumps({k: res[k] for k in ("status", "output", "total_seconds")},
                     ensure_ascii=False))
    return res


def cmd_list(a):
    for v in VoiceStore().list():
        kind = "clone" if v.reference else ("design" if v.design else "?")
        print(f"{v.name:<28} {kind:<7} ref={v.reference or '-'}")


def cmd_delete(a):
    print("deleted" if VoiceStore().delete(a.name) else "not found")


def main(argv=None):
    p = argparse.ArgumentParser(description="Khmer TTS + voice cloning with VoxCPM2")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("say", help="synthesise Khmer text")
    s.add_argument("text")
    s.add_argument("-o", "--out", default=None)
    s.add_argument("--voice", default=None, help="voice profile name to clone")
    s.add_argument("--design", default="", help='voice description, e.g. "warm female voice"')
    s.add_argument("--style", default="", help='style tag, e.g. "slow, gentle"')
    s.add_argument("--cfg", type=float, default=2.0)
    s.add_argument("--steps", type=int, default=10)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_say)

    e = sub.add_parser("enroll", help="create a voice profile from a recording")
    e.add_argument("--name", required=True)
    e.add_argument("--audio", required=True)
    e.add_argument("--transcript", default="")
    e.add_argument("--style", default="")
    e.add_argument("--design", default="")
    e.set_defaults(func=cmd_enroll)

    l = sub.add_parser("list", help="list voice profiles")
    l.set_defaults(func=cmd_list)

    g = sub.add_parser("long", help="generate a long text paragraph by paragraph, then stitch")
    src = g.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", help="UTF-8 text file")
    src.add_argument("--text", help="text passed on the command line")
    g.add_argument("-o", "--out", default=None, help="output folder (full.wav goes inside)")
    g.add_argument("--voice", default=None)
    g.add_argument("--design", default="")
    g.add_argument("--style", default="")
    g.add_argument("--cfg", type=float, default=2.0)
    g.add_argument("--steps", type=int, default=10)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--gap-para", type=float, default=0.32, help="pause between paragraphs (s)")
    g.set_defaults(func=cmd_long)

    d = sub.add_parser("delete", help="delete a voice profile")
    d.add_argument("name")
    d.set_defaults(func=cmd_delete)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
