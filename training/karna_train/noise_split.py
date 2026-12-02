"""Which noise and room-impulse files training may use, and which only evaluation sees.

The pool is ``$KARNA_AUG_DIR`` (``diarization/train/v1/augmentation``):
- ``musan/``: 930 MUSAN noise files, mostly CC BY 4.0 or public domain
- ``rir/``: 1,917 RIRS_NOISES impulse responses, Apache 2.0
- ``esc50/``: 2,000 ESC-50 clips, CC BY-NC 3.0

Before 2026-11-29, ``scripts/realworld_eval.py`` drew from all of it, clip by clip. A training
set disjoint from what it uses can't be carved out of that, so the pool is split here once:

- **Rooms are split, not files.** The simulated ``RoomNNN`` responses of one room go to one
  side. Each real recording (RWCP, AIR, REVERB) is its own group.
- **MUSAN is split by file; ESC-50 is eval-only.** ESC-50's licence is non-commercial, and
  keeping it out of training makes its environmental sounds an unseen noise type at test time.
- A stable hash puts about 30 % of the groups on the eval side.
- ``rir/`` also holds 92 room *noise* recordings (RVB2014 ``*_noise_*``, RWCP ambient) of up to
  29 s, which are not impulse responses: convolving speech with one makes no room at all. They
  count as noise here, on whichever side their room falls.

Pure standard library, so the torch-free eval venv can import it.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

AUG_DIR = Path(os.environ.get("KARNA_AUG_DIR", "/run/media/pc/disk1/ml-data/datasets/diarization/train/v1/augmentation"))
EVAL_SHARE = 0.30
SALT = "karna-noise-split-v1"


def _group(path: Path) -> str:
    name = re.sub(r"^\d+_", "", path.stem)  # the pool's running index prefix
    m = re.match(r"(Room\d+)-\d+$", name)
    if m:
        return f"rir:{m.group(1)}"
    m = re.match(r"(RVB2014_type\d_)(?:rir|noise)_([a-z]+room\d)", name)
    if m:  # an RVB2014 room's impulse responses and its noise go to the same side
        return f"rir:RVB2014_{m.group(2)}"
    return f"{path.parent.name}:{name}"


def _is_room_noise(path: Path) -> bool:
    return "_noise_" in path.name


def is_eval(path: Path) -> bool:
    if path.parent.name == "esc50":
        return True
    h = int(hashlib.sha1(f"{SALT}:{_group(path)}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < EVAL_SHARE


def files(kind: str, side: str, aug_dir: Path = AUG_DIR) -> list[Path]:
    """Sorted files of ``kind`` (``noise`` or ``rir``) on ``side`` (``train`` or ``eval``)."""
    room_noise = [p for p in (aug_dir / "rir").glob("*.wav") if _is_room_noise(p)]
    if kind == "noise":
        pool = [*(aug_dir / "musan").glob("*.wav"), *(aug_dir / "esc50").glob("*.wav"), *room_noise]
    elif kind == "rir":
        pool = [p for p in (aug_dir / "rir").glob("*.wav") if not _is_room_noise(p)]
    else:
        raise ValueError(kind)
    want = side == "eval"
    return sorted(p for p in pool if is_eval(p) == want)
