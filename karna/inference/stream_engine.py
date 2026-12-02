"""Native streaming: chunk-by-chunk recognition with a cached ONNX step graph (numpy + ONNX Runtime).

For models trained with dynamic chunks (``netra-model.json`` has a ``streaming`` entry and a
``stream.onnx``). Each chunk of audio is encoded once, when it has arrived, against the keys and values
of the last ``left`` frames, so the text of earlier chunks never changes (CTC ids are final) and the
cost per chunk does not grow with the stream. Its output equals the PyTorch streaming mode
(``training/karna_train/stream_engine.py::ChunkStreamer``), which the tests compare.

What is kept between chunks, all in this class: the running sums of the samples (the model's input
normalisation uses the statistics of everything heard so far, or of an exponentially decaying window
with ``norm_tau_s``), the normalised samples the next chunk still needs, and the step graph's caches.

    from karna.inference import Recognizer
    from karna.inference.stream_engine import NativeStreamer

    st = NativeStreamer(Recognizer("karna-base-stream"), chunk_ms=640)
    for block in microphone:               # float32, 16 kHz, any block size
        st.push(block)
        print(st.text)                     # grows; earlier text does not change
    st.finish()
"""

from __future__ import annotations

import numpy as np

from .bias import language_bias
from .hub import model_file
from .session import Session

HOP, WIN, RATE = 320, 400, 16000  # conv front end: frame t reads samples [320 t, 320 t + 400)
FRAME_MS = 20


def has_streaming(recognizer) -> bool:
    return "streaming" in recognizer.config


class NativeStreamer:
    def __init__(self, recognizer, chunk_ms: int | None = None, norm_tau_s: float | None = None,
                 language: str | None = "auto") -> None:
        cfg = recognizer.config.get("streaming")
        if not cfg:
            raise ValueError(f"{recognizer.root} has no streaming graph: it was not trained for chunks")
        self.rec = recognizer
        self.vocab = recognizer.vocab
        self.chunk = (int(chunk_ms) // FRAME_MS) if chunk_ms else int(cfg.get("chunk_frames", 32))
        if self.chunk < 1:
            raise ValueError("chunk_ms must be at least 20")
        self.left = int(cfg["left_frames"])
        self.layers, self.heads, self.head_dim = cfg["layers"], cfg["heads"], cfg["head_dim"]
        self.model_dim, self.pos_frames = int(cfg["model_dim"]), int(cfg["pos_frames"])
        self.norm_tau = norm_tau_s
        self.session = Session(model_file(recognizer.root, cfg["graph"]), recognizer.device)
        self._names = [(f"k_{i}", f"v_{i}") for i in self.layers]
        self.bias = (np.zeros(len(self.vocab), np.float32) if language is None
                     else language_bias(self.vocab.pieces, language))
        self.reset()

    def reset(self) -> None:
        self.raw: list[np.ndarray] = []   # samples not normalised yet, from absolute index ``raw_base``
        self.raw_base = 0
        self.n_raw = 0
        self.s1 = self.s2 = self.cnt = 0.0
        self.normed = np.zeros(0, np.float64)  # normalised samples still needed, from ``normed_base``
        self.normed_base = 0
        self.frames_done = 0
        self.pos_cache = np.zeros((1, self.model_dim, self.pos_frames), np.float32)
        self.kv = {n: np.zeros((1, h, 0, d), np.float32)
                   for names, h, d in zip(self._names, self.heads, self.head_dim) for n in names}
        self.ids: list[int] = []

    # ---- input

    def push(self, samples: np.ndarray) -> list[int]:
        """Add raw 16 kHz samples; encodes every chunk whose audio is complete. Returns the new ids."""
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size:
            self.raw.append(samples)
            self.n_raw += samples.size
        out: list[int] = []
        c = self.chunk * HOP
        while True:
            need = (self.frames_done // self.chunk + 1) * c + (WIN - HOP)
            if self.n_raw < need:
                break
            out += self._step(need, self.chunk)
        return out

    def finish(self) -> list[int]:
        """End of the stream: encode the last, shorter chunk."""
        total = int(self.rec.frame_lengths(np.array([self.n_raw]))[0]) if self.n_raw >= WIN else 0
        out: list[int] = []
        while self.frames_done < total:
            out += self._step(self.n_raw, min(self.chunk, total - self.frames_done))
        return out

    @property
    def text(self) -> str:
        return self.vocab.greedy(self.ids)

    # ---- one chunk

    def _raw_upto(self, n: int) -> np.ndarray:
        if len(self.raw) > 1:
            self.raw = [np.concatenate(self.raw)]
        return self.raw[0][: n - self.raw_base] if self.raw else np.zeros(0, np.float32)

    def _normalise_to(self, end: int) -> None:
        start = self.normed_base + len(self.normed)
        if end <= start:
            return
        new = self._raw_upto(end).astype(np.float64)[start - self.raw_base: end - self.raw_base]
        if self.norm_tau:
            d = float(np.exp(-len(new) / (self.norm_tau * RATE)))
            self.s1, self.s2, self.cnt = self.s1 * d, self.s2 * d, self.cnt * d
        self.s1 += float(new.sum())
        self.s2 += float((new * new).sum())
        self.cnt += len(new)
        mean = self.s1 / self.cnt
        var = max(self.s2 / self.cnt - mean * mean, 0.0)
        block = ((new - mean) / max(np.sqrt(var), 1e-7)).astype(np.float32).astype(np.float64)
        self.normed = np.concatenate([self.normed, block])

    def _step(self, block_end: int, n_frames: int) -> list[int]:
        a = self.frames_done
        self._normalise_to(block_end)
        lo, hi = a * HOP, (a + n_frames - 1) * HOP + WIN
        wav = self.normed[lo - self.normed_base: hi - self.normed_base].astype(np.float32)[None]
        feed = {"wav": wav, "pos_cache": self.pos_cache, "token_bias": self.bias, **self.kv}
        out = self.session.run(feed)
        ids = out["ids"][0].tolist()
        self.pos_cache = out["pos_cache_out"]
        for names in self._names:
            for n in names:
                self.kv[n] = out[f"{n}_out"]
        self.frames_done += n_frames
        self.ids += ids
        self._trim()
        return ids

    def _trim(self) -> None:
        """Drop the samples no later chunk reads, so a stream of any length holds a few seconds of audio."""
        keep = self.frames_done * HOP
        if keep > self.normed_base:
            self.normed = self.normed[keep - self.normed_base:]
            self.normed_base = keep
        done = self.normed_base + len(self.normed)
        if self.raw and done > self.raw_base:
            self.raw = [self.raw[0][done - self.raw_base:]]
            self.raw_base = done
