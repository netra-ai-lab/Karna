"""Streaming mode of the model (dynamic chunk training): what a chunk-by-chunk engine relies on."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from karna_train.model import (ArchConfig, PrunableCTC, chunk_attention_mask, normalize_audio_,
                               normalize_audio_chunked_)

# The real wav2vec2 conv stack (total stride 320 = 20 ms frames), tiny widths.
CONV = [(16, 10, 5)] + [(16, 3, 2)] * 4 + [(16, 2, 2)] * 2


def tiny(seed: int = 0) -> PrunableCTC:
    torch.manual_seed(seed)
    cfg = ArchConfig(conv_layers=CONV, num_heads=[2, 2, 2], ffn_dims=[32, 32, 32], model_dim=32, head_dim=16,
                     pos_conv_kernel=128, pos_conv_groups=16, vocab_size=12)
    return PrunableCTC(cfg).eval()


def run(model, audio, lens, chunk=None, left=None):
    a = audio.clone()
    if chunk is None:
        normalize_audio_(a, lens)
    else:
        normalize_audio_chunked_(a, lens, chunk * 320)
    with torch.no_grad():
        return model(a, lens, chunk=chunk, left=left)


@pytest.mark.parametrize("chunk,left", [(8, None), (16, 64), (32, None), (64, 128)])
def test_chunk_mode_ignores_later_audio(chunk, left):
    model = tiny()
    g = torch.Generator().manual_seed(1)
    audio = torch.randn(1, 16000 * 6, generator=g)
    lens = torch.tensor([audio.shape[1]])
    out = run(model, audio, lens, chunk, left)["logits"]
    for k in (1, 3):
        end = (k + 1) * chunk  # frames of chunks 0..k
        cut = end * 320 + 400  # + the last frame's conv window reaching into the next chunk
        if cut >= audio.shape[1]:
            continue
        changed = audio.clone()
        changed[:, cut:] = torch.randn(1, audio.shape[1] - cut, generator=g) * 5
        out2 = run(model, changed, lens, chunk, left)["logits"]
        torch.testing.assert_close(out2[:, :end], out[:, :end], rtol=1e-4, atol=1e-4)
        assert not torch.allclose(out2[:, end:], out[:, end:])  # and later frames do see it


def test_full_context_mode_is_unchanged():
    """chunk=None must stay the original model: the explicit conv path equals the module's."""
    model = tiny()
    conv = model.encoder_frontend.pos_conv
    x = torch.randn(2, 32, 50)
    ref = conv(x)
    alt = F.conv1d(x, conv.weight, conv.bias, padding=conv.padding, groups=conv.groups)
    torch.testing.assert_close(alt, ref)


def test_chunked_pos_conv_equals_per_chunk_recomputation():
    """Each chunk's output = the plain conv over (everything up to the chunk's end, then zeros)."""
    from karna_train.model import chunked_pos_conv

    conv = tiny().encoder_frontend.pos_conv
    x = torch.randn(2, 32, 150)
    for chunk in (8, 16, 64, 150, 1000):
        got = chunked_pos_conv(conv, x, chunk)
        for start in range(0, 150, chunk):
            end = min(start + chunk, 150)
            cut = x.clone()
            cut[..., end:] = 0
            ref = conv(cut)[..., :-1]
            torch.testing.assert_close(got[..., start:end], ref[..., start:end], rtol=1e-5, atol=1e-5)


def test_chunk_mode_with_padding_is_finite():
    model = tiny()
    audio = torch.randn(3, 16000 * 4)
    lens = torch.tensor([16000 * 4, 16000 * 2, 16000])
    for chunk, left in ((8, 16), (16, None)):
        out = run(model, audio, lens, chunk, left)
        assert torch.isfinite(out["logits"]).all()
        # a shorter row gives the same output as when it is alone in the batch
        solo = run(model, audio[1:2, : 16000 * 2], lens[1:2], chunk, left)
        n = int(out["frame_lens"][1])
        torch.testing.assert_close(out["logits"][1, :n], solo["logits"][0, :n], rtol=1e-4, atol=1e-4)


def test_mask_shape_and_rule():
    pad = torch.zeros(1, 10, dtype=torch.bool)
    m = chunk_attention_mask(10, 4, None, pad)[0, 0]
    assert m.shape == (10, 10)
    assert m[0, 3] and not m[0, 4] and m[5, 0] and m[5, 7] and not m[5, 8]
    m = chunk_attention_mask(10, 4, 4, pad)[0, 0]
    assert m[9, 4] and not m[9, 3]  # chunk 2 starts at 8: left 4 reaches back to frame 4


def test_chunked_normalisation():
    x = torch.randn(1, 48000) * 3 + 1
    lens = torch.tensor([48000])
    full = x.clone()
    normalize_audio_(full, lens)
    one = x.clone()
    normalize_audio_chunked_(one, lens, 10**9)  # one chunk = the whole clip
    torch.testing.assert_close(one, full, rtol=1e-5, atol=1e-5)
    c = x.clone()
    normalize_audio_chunked_(c, lens, 3200)
    y = x.clone()
    y[:, 20000:] *= 10
    normalize_audio_chunked_(y, lens, 3200)
    assert torch.equal(c[:, :19200], y[:, :19200])  # chunks ending at or before 19,200 samples


def test_augmenter_shapes():
    pytest.importorskip("scipy")
    from karna_train.augment import AugConfig, Augmenter

    try:
        aug = Augmenter(AugConfig())
    except FileNotFoundError:
        pytest.skip("noise pool not on this machine")
    rng = np.random.default_rng(0)
    x = np.random.default_rng(1).standard_normal(16000 * 3).astype(np.float32) * 0.1
    for _ in range(30):
        y, tag = aug(x, rng)
        assert y.dtype == np.float32 and np.isfinite(y).all()
        assert abs(len(y) - len(x)) <= 0.12 * len(x), tag


def test_noise_split_is_disjoint():
    from karna_train import noise_split

    for kind in ("noise", "rir"):
        tr, ev = noise_split.files(kind, "train"), noise_split.files(kind, "eval")
        if not tr:
            pytest.skip("noise pool not on this machine")
        assert not set(tr) & set(ev)
        assert not any(p.parent.name == "esc50" for p in tr)


@pytest.mark.parametrize("chunk,left", [(8, None), (16, 32), (32, 64), (64, None)])
def test_stream_engine_equals_chunk_mode(chunk, left):
    """The chunk-by-chunk engine (caches, one encode per chunk) reproduces streaming mode."""
    from karna_train.stream_engine import ChunkStreamer

    model = tiny(3)
    g = np.random.default_rng(chunk)
    n = 16000 * 5 + 1234
    audio = g.standard_normal(n).astype(np.float32) * 0.3
    ref = run(model, torch.from_numpy(audio)[None], torch.tensor([n]), chunk, left)["logits"][0]
    eng = ChunkStreamer(model, chunk, left, keep_logits=True)
    pos = 0
    while pos < n:  # uneven pushes, as from a microphone
        step = int(g.integers(100, 9000))
        eng.push(audio[pos:pos + step])
        pos += step
    eng.finish()
    got = torch.cat(eng.logits)
    assert got.shape == ref.shape
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)
    assert eng.frames_encoded == ref.shape[0]  # every frame encoded exactly once
