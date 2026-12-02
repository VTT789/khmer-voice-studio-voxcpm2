# Third-party notices

This repository contains only its own source code. The components below are
downloaded or installed separately at runtime and are **not** redistributed here.

| Component | Licence | Link |
|---|---|---|
| VoxCPM2 model + code (OpenBMB / ModelBest / THUHCSI) | Apache-2.0 | <https://github.com/OpenBMB/VoxCPM> |
| PyTorch | BSD-3-Clause | <https://pytorch.org> |
| Hugging Face Transformers / Hub | Apache-2.0 | <https://huggingface.co> |
| soundfile (libsndfile) | BSD-3-Clause / LGPL | <https://python-soundfile.readthedocs.io> |
| soxr | LGPL-2.1 | <https://python-soxr.readthedocs.io> |
| Buzz (optional transcription check) | MIT | <https://github.com/chidiwilliams/buzz> |

## Model usage terms

The VoxCPM2 weights are Apache-2.0, but the model authors explicitly forbid using
them for impersonation, fraud or disinformation. If you clone a voice, make sure you
own it or have the speaker's explicit permission, and label synthetic audio when you
publish it.

## Demo audio

The WAV files under `demo/` were generated with this app for demonstration. They are
not covered by the MIT licence of the code; treat them as sample media and do not
reuse them to imply endorsement by any person whose voice was cloned.
