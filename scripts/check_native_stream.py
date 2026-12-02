"""Native ONNX streaming (karna.inference.stream_engine) against the PyTorch ChunkStreamer, on real speech.

    python scripts/check_native_stream.py --folder training/runs/onnx/karna-base-stream \\
        --ckpt training/runs/base_stream/karna-base-stream.pt --stream fleurs_km@clean --n 4
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT), str(ROOT / "scripts")]
import realworld_eval as rw  # noqa: E402
from karna.inference import Recognizer  # noqa: E402
from karna.inference.stream_engine import NativeStreamer  # noqa: E402
from karna_train.release import load_release  # noqa: E402
from karna_train.stream_engine import ChunkStreamer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--folder", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--stream", default="fleurs_km@clean"); ap.add_argument("--n", type=int, default=4)
ap.add_argument("--chunk", type=int, default=32); ap.add_argument("--tau", type=float, default=None)
a = ap.parse_args()
audio, refs, spans, lang = rw.make_stream(a.stream, a.n)
model, _ = load_release(a.ckpt)
rec = Recognizer(a.folder, device="cpu")
for tau in (None, 20.0) if a.tau is None else (a.tau,):
    ref = ChunkStreamer(model, a.chunk, 128, norm_tau_s=tau, bias=torch.zeros(len(rec.vocab)))
    nat = NativeStreamer(rec, a.chunk * 20, norm_tau_s=tau, language=None)
    t0 = time.perf_counter()
    for i in range(0, len(audio), 1600):
        ref.push(audio[i:i + 1600]); nat.push(audio[i:i + 1600])
    ref.finish(); nat.finish()
    same = sum(x == y for x, y in zip(ref.ids, nat.ids)); n = max(len(ref.ids), len(nat.ids))
    print(f"tau {tau}: {len(audio)/16000:.0f} s, {n} frames, identical ids {same}/{n}, "
          f"len equal {len(ref.ids)==len(nat.ids)}; text equal {ref.m is not None and rec.vocab.greedy(ref.ids)==nat.text}")
    print(" ", nat.text[:90])
