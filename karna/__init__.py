"""Karna: streaming-native Khmer and English speech recognition on ONNX Runtime (CTC, offline too).

    import karna
    asr = karna.load_model("karna-base-stream")     # downloaded on first use; or "karna-large", a Hugging Face id, a folder
    asr.transcribe(["a.wav", "b.flac"])             # whole files, full context

    live = asr.stream()                             # native streaming: feed 16 kHz chunks as they arrive
    events = live.feed(chunk)                       # partial text that only grows, a final per utterance

Package map:
    asr.py         Karna, load_model, transcribe: the high-level API
    streaming.py   live transcription for models without a streaming graph: endpointing, re-decoding
    native_streaming.py  live transcription with a chunk-trained model (inference/stream_engine.py)
    audio.py       files, bytes and arrays -> mono 16 kHz float32
    text.py        the Omnilingual character vocabulary and greedy CTC decoding
    models.py      the released models, their Hugging Face repos and pinned revisions
    inference/     ONNX Runtime: devices (session.py), model folders (hub.py), the recogniser
    cli.py         the ``karna`` command: transcribe, models, download, serve
    server/        optional (``[server]`` extra): FastAPI REST API + web app
"""

from importlib.metadata import PackageNotFoundError, version

from .asr import Karna, load_model, transcribe
from .models import available_models
from .streaming import StreamingTranscriber

try:
    __version__ = version("netra-karna")
except PackageNotFoundError:  # a source checkout that isn't installed
    __version__ = "0.0.0"

__all__ = ["Karna", "load_model", "transcribe", "available_models", "StreamingTranscriber", "__version__"]
