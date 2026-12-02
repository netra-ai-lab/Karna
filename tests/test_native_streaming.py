"""Native streaming (karna.inference.stream_engine, karna.native_streaming) on a tiny random chunk model:
the ONNX step graph must give the same ids as the PyTorch ChunkStreamer, in any block size, with a
bounded cache, and the transcriber and the WebSocket must work end to end."""

import json

import numpy as np
import pytest

pytest.importorskip("onnxscript")
pytest.importorskip("onnxruntime")

from karna.inference import Recognizer  # noqa: E402
from karna.inference.stream_engine import NativeStreamer  # noqa: E402


@pytest.fixture(scope="module")
def stream_bundle(tmp_path_factory, tiny_model, tiny_bundle):
    from karna_train.export_stream import export_stream
    from karna_train.export_utils import write_config
    import shutil

    model, _ = tiny_model
    root = tmp_path_factory.mktemp("stream-bundles")
    out = root / "karna-base"
    shutil.copytree(tiny_bundle, out)
    info = export_stream(model, out / "stream.onnx", left=6)
    info.update(graph="stream.onnx", chunk_frames=4)
    cfg = json.loads((out / "netra-model.json").read_text())
    cfg["streaming"] = info
    write_config(out, cfg)
    return out


def speech(seconds=6.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * 16000)) / 16000
    return (0.2 * np.sin(2 * np.pi * 180 * t) * (1 + np.sin(2 * np.pi * 3 * t)) + 0.02 * rng.standard_normal(len(t))).astype(np.float32)


@pytest.mark.parametrize("block", [1600, 777, 16000])
@pytest.mark.parametrize("tau", [None, 3.0])
def test_matches_pytorch_chunk_streamer(stream_bundle, tiny_model, block, tau):
    import torch
    from karna_train.stream_engine import ChunkStreamer

    model, vocab = tiny_model
    audio = speech()
    ref = ChunkStreamer(model, 4, 6, norm_tau_s=tau, bias=torch.zeros(len(vocab)))
    nat = NativeStreamer(Recognizer(stream_bundle, device="cpu"), chunk_ms=80, norm_tau_s=tau, language=None)
    for i in range(0, len(audio), block):
        ref.push(audio[i:i + block])
        nat.push(audio[i:i + block])
    ref.finish()
    nat.finish()
    assert len(ref.ids) == len(nat.ids) > 50
    assert ref.ids == nat.ids


def test_state_stays_bounded(stream_bundle):
    nat = NativeStreamer(Recognizer(stream_bundle, device="cpu"), chunk_ms=80)
    audio = speech(20.0, 1)
    sizes = []
    for i in range(0, len(audio), 1600):
        nat.push(audio[i:i + 1600])
        sizes.append(nat.kv["k_0"].shape[2] + len(nat.normed) + sum(len(r) for r in nat.raw))
    assert max(sizes[len(sizes) // 2:]) <= max(sizes[: len(sizes) // 2]) + 1600


def test_transcriber_events(stream_bundle):
    import karna

    live = karna.load_model(stream_bundle, device="cpu").stream(chunk_ms=80)
    audio = np.concatenate([np.zeros(8000, np.float32), speech(2.0), np.zeros(32000, np.float32), speech(2.0, 1),
                            np.zeros(16000, np.float32)])
    events = []
    for i in range(0, len(audio), 1600):
        events += live.feed(audio[i:i + 1600])
    events += live.finish()
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 2 and [f["segment"] for f in finals] == sorted(f["segment"] for f in finals)
    assert any(e["type"] == "partial" for e in events)
    assert live.text == " ".join(f["text"] for f in finals if f["text"])
    assert finals[0]["end"] <= finals[1]["start"]


def test_rescore_final_and_mode_checks(stream_bundle, tiny_bundle):
    import karna

    asr = karna.load_model(stream_bundle, device="cpu")
    assert asr.native_streaming
    live = asr.stream(chunk_ms=80, final="rescore")
    audio = np.concatenate([speech(2.0), np.zeros(20000, np.float32)])
    for i in range(0, len(audio), 1600):
        live.feed(audio[i:i + 1600])
    live.finish()
    assert len(live.finals) == 1
    assert karna.load_model(tiny_bundle, device="cpu").native_streaming is False
    with pytest.raises(ValueError):
        karna.load_model(tiny_bundle, device="cpu").stream(mode="native")
    assert not karna.load_model(tiny_bundle, device="cpu").stream().__class__.__name__.startswith("Native")


def test_websocket_native(stream_bundle, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from karna.server.app import create_app
    from karna.server.settings import Settings

    monkeypatch.setenv("KARNA_BUNDLES", str(stream_bundle.parent))
    audio = np.concatenate([speech(2.0), np.zeros(24000, np.float32)])
    pcm = (audio * 32767).astype("<i2").tobytes()
    with TestClient(create_app(Settings(data_dir=tmp_path, device="cpu"))) as c:
        with c.websocket_connect("/v1/stream") as ws:
            ws.send_json({"type": "start", "model": "karna-base"})
            messages = [ws.receive_json()]
            assert messages[0]["type"] == "ready"
            for i in range(0, len(pcm), 3200):
                ws.send_bytes(pcm[i:i + 3200])
            ws.send_json({"type": "stop"})
            while messages[-1]["type"] not in ("done", "error"):
                messages.append(ws.receive_json())
    assert messages[-1]["type"] == "done", messages[-1]
    assert any(m["type"] == "final" for m in messages)
