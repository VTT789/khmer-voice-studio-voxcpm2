# Khmer Voice Studio — VoxCPM2

Khmer text-to-speech **and** voice cloning on your own GPU, fully offline — a local web studio
with paragraph-by-paragraph long-form generation, bulk voice import, and optional Whisper
verification through [Buzz](https://github.com/chidiwilliams/buzz).

Built on [VoxCPM2](https://github.com/OpenBMB/VoxCPM) (OpenBMB, 2B params, 48 kHz, 30 languages — Khmer included).

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Model: VoxCPM2 Apache-2.0](https://img.shields.io/badge/model-VoxCPM2%20·%20Apache--2.0-blue.svg)](https://huggingface.co/openbmb/VoxCPM2)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%20–%203.12-blue.svg)](requirements.txt)
[![No API key](https://img.shields.io/badge/API%20key-not%20required-brightgreen.svg)](#requirements)
[![Runs offline](https://img.shields.io/badge/runs-100%25%20offline-success.svg)](#requirements)

**Free and open source, no strings:** MIT for this code, Apache-2.0 for the VoxCPM2 weights
(ungated — no Hugging Face token, no account, no API key, no usage limits, no telemetry from this
app). The only cost is your own GPU and electricity. Commercial use is allowed by both licences.

| | |
|---|---|
| **Model** | `openbmb/VoxCPM2` — 2B, tokenizer-free, 48 kHz output |
| **Khmer quality** | 2.05 % CER on VoxCPM2's own 30-language ASR benchmark |
| **Voice cloning** | zero-shot from a 5–30 s clip, plus "ultimate" mode when you also give the transcript |
| **Runtime** | `C:\voxcpm2-khmer-runtime` (venv + CUDA PyTorch + weights, ~12 GB) — not in this repo |
| **Tested on** | Windows 11 · RTX 4060 Laptop 8 GB · Python 3.12 · torch 2.14+cu126 |

## Requirements

- Windows 10/11 (the launchers are `.bat`; the Python side is portable)
- NVIDIA GPU with **≥ 8 GB VRAM** (~5.6 GB used at 48 kHz bf16)
- Python 3.10–3.12
- ~13 GB free disk for the runtime + weights

## Install from scratch

```bat
rem 1. CUDA PyTorch that matches your driver (cu126 shown)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126

rem 2. the app + the VoxCPM2 stack
pip install -r requirements.txt

rem 3. weights (~5 GB)
huggingface-cli download openbmb/VoxCPM2 --local-dir C:\voxcpm2-khmer-runtime\models\VoxCPM2
```

`setup_runtime.ps1` automates all three (venv, parallel downloader, weights) if you prefer:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_runtime.ps1
```

Then double-click `start_webui.bat`.

### Configuration

Everything has a default; override with environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `VOXCPM_RUNTIME` | `C:\voxcpm2-khmer-runtime` | venv, weights, voices, outputs |
| `VOXCPM_MODEL` | `<runtime>\models\VoxCPM2` | checkpoint directory |
| `VOXCPM_VOICES` | `<runtime>\voices` | voice profiles |
| `VOXCPM_OUTPUTS` | `<runtime>\outputs` | generated audio |
| `BUZZ_EXE` | `D:\Buzz\Buzz\Buzz.exe` | Buzz binary for the 🎧 button |

---

## Quick start

1. **Double-click `start_webui.bat`.**
   It launches http://127.0.0.1:7861 — the first start loads the 2B model (20–60 s).
2. Type Khmer text → **▶ បង្កើតសំឡេង**.
3. To clone your voice: scroll to **២ · ក្លូនសំឡេងខ្ញុំ**, press **● ចាប់ផ្តើមថត**, read the 5 sentences,
   press **■ បញ្ចប់ការថត**, name it, **រក្សាទុកសំឡេង**. Then pick that voice in the dropdown and generate anything.

No internet is used at synthesis time. Close the console window to stop the server.

---

## Command line

```bat
rem plain Khmer TTS with an invented voice
python voxcpm_khmer.py say "សួស្តី! តើអ្នកសុខសប្បាយទេ?" -o hello.wav

rem voice design (describe the voice, no recording)
python voxcpm_khmer.py say "..." --design "a warm female voice in her 30s, calm" --style "slow"

rem clone a saved profile
python voxcpm_khmer.py say "..." --voice my-voice -o clone.wav

rem register a recording you already have
python voxcpm_khmer.py enroll --name my-voice --audio C:\path\ref.wav --transcript "what was said"

python voxcpm_khmer.py list
python voxcpm_khmer.py delete my-voice
```

Batch helpers: `speak.bat "អត្ថបទ" my-voice` and `enroll.bat`.

### Verify a clip with Buzz (transcription)

Every generated clip, the stitched result, and the single-clip player have a **🎧 Buzz** button.
It runs:

```
Buzz.exe add --txt --hide-gui --language km --model-type whisper --model-size <model> <file>
```

and writes `"<name> (transcribed on <date>).txt"` **next to the audio** (Buzz appends the timestamp,
so it never overwrites an earlier transcript). The model is chosen in the toolbar
(`small` default, `base`, `medium`, `tiny`); the first use of a size downloads it.

- `small` / `medium` / `large` need more VRAM than is free beside the TTS model, so the app unloads
  the TTS model first and reloads it (~30 s) after Buzz exits. **Measured:** a 10 s clip took
  **87 s** with the TTS model resident and **42 s** without it, hence the
  **ដោះ TTS មុន (លឿន)** checkbox, which is on by default.
- The UI now polls the job and shows `🎧 Buzz (tiny) កំពុងធ្វើ… 24s`; when it finishes the transcript
  appears in a panel (with a copy button) instead of nothing happening for a minute and a half.
  A crash shows the exit code and the last line of Buzz's own stdout, captured in
  `outputs\buzz-<time>-<model>.log`.
- If Buzz is already open the request returns **409** instead of starting a second instance —
  two Buzz processes fight over `logs.txt` and one dies with `PermissionError`.
- **Accuracy warning:** Whisper's Khmer is weak. Measured on a clean sample:
  - `tiny` → `《Khan Kralnih Khy Jika Bob Rae》 …` (romanised nonsense)
  - `base` → `3. Via la Paradea bicycle 40.7- Labor`
  - `small`/`medium` are better but still not a proofreader.
  Treat this as a smoke test that *something* was spoken, not as ground truth.

### Long text: paragraph by paragraph, then stitched

Section **៤ · អត្ថបទវែង** takes an article, splits it, generates each piece, and glues the
clips back into one WAV:

1. **Splitting**
   - paragraphs: blank line (if the text has none, every line is a paragraph)
   - sentences: `។` `៕` `៖` `?` `!` and a Latin `.` followed by whitespace
   - units: short sentences are merged (≤ 180 chars), long ones are wrapped on a space,
     so no single request is oversized
2. **Generation** — one unit at a time, with a live progress bar (`done/total`), a ▶ preview
   per finished clip, and a **■ បញ្ឈប់** cancel button that keeps what was already made.
3. **Stitching** — 120 ms between sentences of the same paragraph, 320 ms between paragraphs
   (configurable), then peak-normalised to one 48 kHz WAV.

Output folder: `<runtime>\outputs\long-<timestamp>-<id>\`

```
p001.wav … p0NN.wav   individual clips
full.wav              the stitched result
manifest.json         text, paragraph number, duration and compute time per clip
```

CLI equivalent:

```bat
python voxcpm_khmer.py long --file article.txt --voice my-voice -o C:\out\article
```

Only one long job runs at a time (it owns the GPU); interactive requests queue behind each
unit rather than blocking the whole run.

### Bulk import (many voices at once)

In the web UI, section **៣ · បន្ថែមសំឡេងក្លូនជាច្រើន**:

1. Press **＋ ជ្រើសរើសឯកសារ** and multi-select `wav` / `mp3` / `flac` / `ogg` files
   (Ctrl+A inside a folder works).
2. Each row shows the **voice name taken from the file name** (`chan-thai-01.wav` → `chan thai 01`),
   the clip duration, and an editable name box. Rename any row before importing.
3. Press **⬆ នាំចូលសំឡេង**. Files are enrolled one by one with a ✓/✗ per row, so a bad
   file (corrupt, too short, wrong container) never blocks the rest.
4. The new voices appear in the dropdown immediately, ready to clone.

Clipped-duration guidance: 3–30 s per file, one speaker, no music. Files under 3 s are flagged
amber; anything under 1 s is rejected. Clips land in `<runtime>\refs` under a filename-safe
id that keeps Khmer characters (e.g. `ចាន់ថៃ.wav`), and profiles in `<runtime>\voices`.

Python API:

```python
from voxcpm_khmer import KhmerTTS
tts = KhmerTTS()
tts.say("សួស្តី", out="out.wav")                 # designed/default voice
tts.say("សួស្តី", out="out.wav", voice="my-voice")  # cloned voice
```

---

## Speed and parallelism

VoxCPM2 2B in bf16 occupies **~5.1–5.7 GB of VRAM**. This laptop has 8 GB, so:

| Approach | Works here? | Why |
|---|---|---|
| 2 GPU workers (2 model instances) | ❌ | 2 × 5.6 GB > 8 GB → CUDA OOM |
| 2 threads on one model instance | ❌ no gain | one GPU time-shares its SMs; concurrent `generate()` also races on the model state |
| 2 CPU workers (torch on CPU) | ❌ slower | CPU inference is roughly 10× slower than this GPU, so 2 CPU workers still lose to 1 GPU worker |
| Fewer diffusion steps (`10 → 6`) | ✅ ~1.4× | the UI exposes it as **គុណភាព / ល្បឿន** |
| Batched serving (Nano-vLLM / vLLM-Omni) | ⚠️ Linux + Triton | one model, many concurrent requests — the proper 2–3× path |
| Q8 GGUF via llama.cpp-omni | ⚠️ needs a C++ build | ~half the VRAM, so 2 instances could fit in 8 GB |

Measured single-worker throughput on this machine: **RTF ≈ 2.1–2.3** (a 12.5 s clip takes ~29 s),
so a 5-minute article is ~11–12 minutes at 10 steps, roughly 8 minutes at 6 steps.

A long job is deliberately single-worker: it takes the GPU unit by unit, and interactive
requests queue behind each unit rather than competing for VRAM.

## How cloning works here

VoxCPM2 has three generation modes; this app uses the best one automatically:

| Mode | When | What it gives you |
|---|---|---|
| Voice Design | no reference, `--design "..."` | a brand-new voice from a text description |
| Reference-only | profile with audio, no transcript | clones **timbre** |
| Ultimate (continuation) | profile with audio **+ transcript** | clones timbre *and* rhythm/emotion — noticeably closer |

The web recorder fills in the transcript for you because you read known sentences.

**Recording tips (they matter more than the model):**

- 5–30 s, one speaker, no music, no echo (a small room with soft furniture beats a tiled bathroom).
- Normal speaking volume, ~20 cm from the mic, steady pace — read it like you are talking to a person.
- Avoid "reading voice"; the clone copies the style of the reference.
- 16 kHz mono is enough — VoxCPM2 upsamples to 48 kHz itself.

---

## Files

```
voxcpm2-khmer/
├─ start_webui.bat        ← double-click to run the studio
├─ speak.bat / enroll.bat CLI helpers
├─ setup_runtime.ps1      one-time installer (venv, torch, voxcpm, weights)
├─ install2.py / fetch.py resumable parallel downloader used by the installer
├─ voxcpm_khmer.py        engine + CLI (text normalisation, Khmer sentence splitting, voices)
├─ server.py              local web server (stdlib only)
├─ web/index.html         the UI (Khmer, no CDN, works offline)
├─ smoke_test.py          end-to-end check, writes demo wavs
└─ .tmp/                  scratch (ignore)
```

Runtime layout (`C:\voxcpm2-khmer-runtime`):

```
venv\        Python + CUDA PyTorch + voxcpm
models\VoxCPM2\   the 2B checkpoint (4.6 GB safetensors + audio VAE)
voices\      one JSON per voice profile + its reference wav
refs\        enrolled reference recordings
outputs\     every generated wav
cache\       HuggingFace cache
```

Voice profiles live in the runtime (not in this folder) because this OneDrive path
rejects newly created files from Python processes; the runtime is a plain local
folder and never triggers OneDrive sync for multi-GB weights.

---

## Khmer text tips

- Sentence enders `។` `៕` `៖` are used for chunking long text — without them the model guesses pauses.
- Zero-width spaces (U+200B) pasted from web pages are stripped automatically.
- Latin words and digits are read in a Khmer accent; spell them out in Khmer script if pronunciation matters
  (e.g. `២០២៦` instead of `2026` for years is fine, but names are safer transliterated).
- One sentence per generation is most stable; long paragraphs are split automatically (~180 chars/chunk).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `!handles_.at(i) INTERNAL ASSERT FAILED at CUDACachingAllocator.cpp` | two copies of the server were running (two models = 11 GB on an 8 GB card). Close **all** Khmer Voice Studio windows (or end every `python.exe` in Task Manager) and start once. The app now refuses a second instance on the same port. |
| `CUDA out of memory` | close other GPU apps (browser video, games). 8 GB is the official minimum; use 6–8 steps and shorter units. |
| First generation very slow | model is loading (`20–60 s`) — later ones are ~0.3× real time. |
| `Runtime not found` | run `setup_runtime.ps1` first (right-click → Run with PowerShell). |
| Voice sounds like the reference but "off" | add the exact transcript to the profile (`enroll --transcript`), re-record with less echo. |
| UI opens but no audio | the server window must stay open; check it printed `Khmer TTS running at …`. |
| Model re-downloads | set `HF_HOME` to `C:\voxcpm2-khmer-runtime\cache` (the .bat files already do). |

## Demo

`demo/` contains short WAVs produced by this app (48 kHz, PCM-16):

| File | What it shows |
|---|---|
| `01-default.wav` | Khmer with a built-in voice, no reference |
| `02-design.wav` | voice design from a text description |
| `03-clone.wav` | cloning from a 9 s reference clip |
| `04-clone-style.wav` | clone + style tag (`slow, soft`) |
| `05-ui-clone.wav` | generated through the web UI |
| `06-long-stitched.wav` | 3 units / 2 paragraphs, stitched by the long-form mode |

## Credits

- **VoxCPM2** — OpenBMB / ModelBest / THUHCSI, Apache-2.0 — <https://github.com/OpenBMB/VoxCPM>
- **Buzz** — Chidi Williams, MIT — <https://github.com/chidiwilliams/buzz> (optional transcription check)
- **PyTorch** — BSD-3-Clause

Full dependency and model-terms list: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Licence & ethics

This repository's own code is **MIT** (see [LICENSE](LICENSE)). The VoxCPM2 weights it downloads are
**Apache-2.0** and are not redistributed here.

Clone only voices you own or have explicit permission to use, and label synthetic audio when you
publish it. VoxCPM's authors explicitly forbid impersonation, fraud and disinformation.

## Publishing updates

Git for Windows cannot create `.git` inside this Japanese-named OneDrive folder
(`fatal: could not open '...\.git' for writing`), so the repo is mirrored to an ASCII
staging folder and pushed from there:

```powershell
powershell -ExecutionPolicy Bypass -File .\publish.ps1 -Message "what changed"
```

It copies the working folder (skipping models/outputs/venv), commits and pushes.
