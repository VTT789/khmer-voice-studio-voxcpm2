#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
install2.py - finish the VoxCPM2 runtime using fetch.py for the big files.

The plain `pip install torch --index-url .../cu126` stalled here (single-stream
CDN was giving ~1.3 MB/s and produced no bytes on disk after 20 minutes), so the
2.6 GB wheel and the 4.5 GB checkpoint are pulled with parallel range requests
instead, then installed from disk.

    python install2.py            # resumable: re-run after any interruption
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import download  # noqa: E402

RUNTIME = Path(os.environ.get("VOXCPM_RUNTIME", r"C:\voxcpm2-khmer-runtime"))
PY = RUNTIME / "venv" / "Scripts" / "python.exe"
DL = RUNTIME / "downloads"
MODEL = RUNTIME / "models" / "VoxCPM2"
CONNS = int(os.environ.get("VOXCPM_CONNS", "8"))

TORCH_WHEEL = ("https://download.pytorch.org/whl/cu126/"
               "torch-2.14.1%2Bcu126-cp312-cp312-win_amd64.whl")
TORCH_DEST = DL / "torch-2.14.1+cu126-cp312-cp312-win_amd64.whl"

HF = "https://huggingface.co/openbmb/VoxCPM2/resolve/main/"
MODEL_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenization_voxcpm2.py",
    "audiovae.pth",
    "model.safetensors",
]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(RUNTIME / "install2.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def pip(*args, timeout=3600):
    log("pip " + " ".join(args))
    r = subprocess.run([str(PY), "-m", "pip", *args, "--progress-bar", "off"],
                       capture_output=False, timeout=timeout)
    if r.returncode != 0:
        raise SystemExit(f"pip failed ({r.returncode}): {' '.join(args)}")


def torch_ok() -> bool:
    try:
        out = subprocess.run([str(PY), "-c", "import torch;print(torch.__version__)"],
                             capture_output=True, text=True, timeout=120)
        return out.returncode == 0 and "+cu" in out.stdout
    except Exception:
        return False


def main():
    DL.mkdir(parents=True, exist_ok=True)
    MODEL.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(RUNTIME / "cache"))

    # 1 -- torch wheel -------------------------------------------------------
    if torch_ok():
        log("torch already installed with CUDA, skipping wheel download")
    else:
        if not (TORCH_DEST.exists() and TORCH_DEST.stat().st_size > 2_000_000_000):
            download(TORCH_WHEEL, TORCH_DEST, conns=CONNS)
        log(f"installing {TORCH_DEST.name}")
        pip("install", "--no-cache-dir", str(TORCH_DEST))
        # torchaudio must match the torch build
        pip("install", "--no-cache-dir", "torchaudio", "--index-url",
            "https://download.pytorch.org/whl/cu126")

    # 2 -- voxcpm ------------------------------------------------------------
    log("installing voxcpm (transformers, librosa, soundfile, ...)")
    try:
        pip("install", "--no-cache-dir", "voxcpm")
    except SystemExit as e:
        # torchcodec / funasr / gradio occasionally have no wheel for a given
        # Windows + Python combo; the inference path only needs the core set.
        log(f"full install failed ({e}); installing core deps only")
        pip("install", "--no-cache-dir", "--no-deps", "voxcpm")
        pip("install", "--no-cache-dir",
            "transformers>=4.36.2", "einops", "soundfile", "librosa", "safetensors",
            "huggingface-hub", "pydantic", "tqdm", "simplejson", "sortedcontainers",
            "addict", "inflect", "wetext", "numpy", "scipy", "torchaudio")

    # 3 -- checkpoint --------------------------------------------------------
    for name in MODEL_FILES:
        dest = MODEL / name
        if dest.exists() and dest.stat().st_size > 0:
            continue
        log(f"model file {name}")
        download(HF + name, dest, conns=CONNS if name in ("model.safetensors", "audiovae.pth") else 2)

    # 4 -- verify ------------------------------------------------------------
    log("verifying")
    code = (
        "import torch, voxcpm, soundfile\n"
        "print('torch', torch.__version__, 'cuda', torch.cuda.is_available())\n"
        "print('voxcpm', getattr(voxcpm,'__version__','?'))\n"
        "from voxcpm import VoxCPM\n"
        f"m = VoxCPM.from_pretrained(r'{MODEL}', load_denoiser=False)\n"
        "print('sample_rate', m.tts_model.sample_rate)\n"
        "import inspect; print('generate args', list(inspect.signature(m.generate).parameters))\n"
    )
    r = subprocess.run([str(PY), "-c", code], text=True, timeout=1800)
    log(f"verify exit {r.returncode}")
    log("DONE" if r.returncode == 0 else "DONE WITH ERRORS")


if __name__ == "__main__":
    main()
