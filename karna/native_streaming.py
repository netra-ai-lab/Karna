"""Live transcription with a chunk-trained model: native streaming (numpy + ONNX Runtime).

Models trained with dynamic chunks (``netra-model.json`` has a ``streaming`` entry) encode each chunk of
audio once against a bounded cache, so their text is settled as it arrives: nothing is re-decoded and
nothing is rewritten (``karna.inference.stream_engine``). This class adds the line structure the
``StreamingTranscriber`` has, with the same events and ``feed`` / ``finish`` / ``text``:

- the model runs continuously, with no reset between utterances;
- an ``Endpointer`` finds the pauses; the text of the frames of a segment is its line. A segment
  is finished as soon as the model has heard its last frame (at most one chunk later);
- ``final="native"`` (default) keeps that text, which is what was already shown. ``final="rescore"``
  decodes the closed segment once more in full context (and with beam search + LM when the recognizer
  has one), which is more accurate and may rewrite the line: the S3 system of README section 4.1.

    live = karna.load_model("karna-base-stream").stream()      # native when the model supports it
    for chunk in chunks:
        for event in live.feed(chunk):
            print(event["type"], event["text"])
    live.finish()
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .streaming import Endpointer, Segment, final_event

FRAME_S = 0.02


class NativeTranscriber:
    def __init__(self, streamer, post: Callable[[str], str] = lambda t: t,
                 rescore: Callable[[np.ndarray], str] | None = None, sample_rate: int = 16000,
                 **endpointer_opts) -> None:
        self.st = streamer
        self.post = post
        self.rescore = rescore
        self.sample_rate = sample_rate
        self.endpointer = Endpointer(sample_rate=sample_rate, **endpointer_opts)
        self.finals: list[dict] = []
        self._waiting: list[Segment] = []     # closed, the model has not heard all of them yet
        self._shown: dict[int, str] = {}      # last partial text per open segment id

    @property
    def text(self) -> str:
        return " ".join(f["text"] for f in self.finals if f["text"])

    def _line(self, start_s: float, end_s: float | None) -> str:
        a = int(round(start_s / FRAME_S))
        b = len(self.st.ids) if end_s is None else int(round(end_s / FRAME_S))
        return self.post(self.st.vocab.greedy(self.st.ids[a:b]))

    def _final(self, seg: Segment) -> dict:
        if not seg.keep:
            text = ""
        elif self.rescore is not None:
            text = self.rescore(seg.audio)
        else:
            text = self._line(seg.start_s, seg.end_s)
        self._shown.pop(seg.id, None)
        event = final_event(seg, text)
        self.finals.append(event)
        return event

    def _ready(self, finishing: bool = False) -> list[dict]:
        heard = len(self.st.ids) * FRAME_S
        out, keep = [], []
        for seg in self._waiting:
            if finishing or heard >= seg.end_s:
                out.append(self._final(seg))
            else:
                keep.append(seg)
        self._waiting = keep
        return out

    def feed(self, samples: np.ndarray) -> list[dict]:
        samples = np.asarray(samples, np.float32).reshape(-1)
        self._waiting += self.endpointer.push(samples)
        new = self.st.push(samples)
        events = self._ready()
        ep = self.endpointer
        if new and ep.open_id is not None:
            text = self._line(ep.seg_start / self.sample_rate, None)
            if text and text != self._shown.get(ep.open_id):
                self._shown[ep.open_id] = text
                events.append({"type": "partial", "segment": ep.open_id, "text": text})
        return events

    def finish(self) -> list[dict]:
        self._waiting += self.endpointer.flush()
        self.st.finish()
        return self._ready(finishing=True)
