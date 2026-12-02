"""On-the-fly acoustic augmentation for training (CPU, in the DataLoader workers).

Each clip gets at most one acoustic condition, drawn by ``weights``:

| condition | what |
| --- | --- |
| clean | unchanged |
| noise | MUSAN background at ``snr_noise`` dB |
| reverb | a simulated or real room, plus background at ``snr_reverb`` dB |
| far | a room plus background at ``snr_far`` dB (a distant talker) |
| phone | background at ``snr_phone`` dB, then 300–3400 Hz band, 8 kHz and mu-law |

Independently of that, the speed changes by a factor from ``speeds`` with probability ``p_speed``
(sox-style, so the pitch changes too).

Files come only from the training side of ``noise_split``. The rooms, MUSAN files and ESC-50
sounds that ``scripts/realworld_eval.py`` uses are never heard in training. The level doesn't
matter: the trainer normalises every utterance to zero mean and unit variance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import soundfile as sf

from . import noise_split

RATE = 16_000


@dataclass
class AugConfig:
    weights: dict = field(default_factory=lambda: {"clean": 0.40, "noise": 0.30, "reverb": 0.15,
                                                   "far": 0.10, "phone": 0.05})
    snr_noise: tuple = (0.0, 20.0)
    snr_reverb: tuple = (15.0, 30.0)
    snr_far: tuple = (0.0, 10.0)
    snr_phone: tuple = (10.0, 25.0)
    p_speed: float = 0.3
    speeds: tuple = (0.9, 1.1)
    aug_dir: str | None = None


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-9


def add_noise(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    return (x + noise * (_rms(x) / _rms(noise) / 10 ** (snr_db / 20))).astype(np.float32)


def convolve(x: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """``x`` in the room of ``rir``, aligned on the direct path, at the same RMS."""
    from scipy.signal import oaconvolve

    peak = int(np.argmax(np.abs(rir)))
    rir = rir[peak:] / (abs(float(rir[peak])) + 1e-9)
    y = oaconvolve(x, rir)[: len(x)]
    return (y * (_rms(x) / _rms(y))).astype(np.float32)


def phone_band(x: np.ndarray) -> np.ndarray:
    """300–3400 Hz, through 8 kHz and 8-bit mu-law, back at 16 kHz."""
    import soxr
    from scipy.signal import butter, sosfilt

    y = soxr.resample(x, RATE, 8000)
    y = sosfilt(butter(4, [300, 3400], btype="bandpass", fs=8000, output="sos"), y)
    peak = max(float(np.abs(y).max()), 1e-6)
    mu = 255
    q = np.sign(y) * np.log1p(mu * np.abs(y / peak)) / np.log1p(mu)
    q = np.round((q + 1) / 2 * mu) / mu * 2 - 1
    y = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu * peak
    out = soxr.resample(y.astype(np.float32), 8000, RATE)
    return np.ascontiguousarray(np.pad(out, (0, max(0, len(x) - len(out))))[: len(x)], dtype=np.float32)


class Augmenter:
    def __init__(self, cfg: AugConfig) -> None:
        self.cfg = cfg
        aug = noise_split.AUG_DIR if cfg.aug_dir is None else type(noise_split.AUG_DIR)(cfg.aug_dir)
        self.noises = noise_split.files("noise", "train", aug)
        self.rirs = noise_split.files("rir", "train", aug)
        if not self.noises or not self.rirs:
            raise FileNotFoundError(f"no training noise / RIR files under {aug}")
        self._frames: dict[int, int] = {}
        self._rir_cache: dict[int, np.ndarray] = {}
        names = list(cfg.weights)
        w = np.array([cfg.weights[k] for k in names], dtype=np.float64)
        self.conditions, self.probs = names, w / w.sum()

    def noise(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """``n`` samples of background from a random offset of a random file (looped if short)."""
        for _ in range(8):
            i = int(rng.integers(len(self.noises)))
            if i not in self._frames:
                info = sf.info(str(self.noises[i]))
                self._frames[i] = info.frames if info.samplerate == RATE else -1
            total = self._frames[i]
            if total < RATE // 4:  # too short, or not 16 kHz
                continue
            start = int(rng.integers(max(1, total - n))) if total > n else 0
            wav, _ = sf.read(str(self.noises[i]), start=start, frames=min(n, total), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1)
            if _rms(wav) < 1e-4:
                continue
            if len(wav) < n:
                wav = np.tile(wav, int(np.ceil(n / len(wav))))[:n]
            return wav
        return (rng.standard_normal(n) * 0.01).astype(np.float32)

    def rir(self, rng: np.random.Generator) -> np.ndarray:
        i = int(rng.integers(len(self.rirs)))
        if i not in self._rir_cache:
            wav, _ = sf.read(str(self.rirs[i]), dtype="float32", always_2d=True)
            self._rir_cache[i] = wav[:, 0].copy()
        return self._rir_cache[i]

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, str]:
        c = self.cfg
        tag = []
        if c.p_speed > 0 and rng.random() < c.p_speed:
            import soxr

            s = float(rng.choice(c.speeds))
            x = soxr.resample(x, RATE, RATE / s).astype(np.float32)
            tag.append(f"speed{s:g}")
        cond = self.conditions[int(rng.choice(len(self.conditions), p=self.probs))]
        if cond == "noise":
            x = add_noise(x, self.noise(rng, len(x)), rng.uniform(*c.snr_noise))
        elif cond == "reverb":
            x = add_noise(convolve(x, self.rir(rng)), self.noise(rng, len(x)), rng.uniform(*c.snr_reverb))
        elif cond == "far":
            x = add_noise(convolve(x, self.rir(rng)), self.noise(rng, len(x)), rng.uniform(*c.snr_far))
        elif cond == "phone":
            x = phone_band(add_noise(x, self.noise(rng, len(x)), rng.uniform(*c.snr_phone)))
        tag.append(cond)
        return np.ascontiguousarray(x, dtype=np.float32), "+".join(tag)
