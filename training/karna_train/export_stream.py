"""Export the native streaming step of a chunk-trained Karna model as ONNX (``stream.onnx``).

    python -m karna_train.export_stream MODEL_FOLDER [--left 128]

One call encodes one chunk (the conv front end, positional conv and every attention layer, with the
caches carried between calls) and returns the chunk's CTC ids. The running input normalisation and the
sample buffering stay outside, in numpy (``karna/inference/stream_engine.py``), as in
``karna_train.stream_engine.ChunkStreamer``, whose output this graph equals (checked by ``--check``).

    inputs   wav [1, S] f32      normalised samples: n * 320 + 80 for a chunk of n frames
             pos_cache [1, D, 64] the positional conv's input over the last 64 frames
             k_<i>, v_<i> [1, H, L, hd]  keys / values of attention layer i (L = 0 at the start)
             token_bias [V]      added to the logits before the argmax (language control)
    outputs  ids [1, n] i64
             pos_cache_out, k_<i>_out, v_<i>_out   the caches after the chunk (at most ``left`` frames)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .export_onnx import _plain
from .model import PrunableCTC
from .release import load_release
from .export_utils import write_config


class StreamStep(nn.Module):
    def __init__(self, model: PrunableCTC, left: int) -> None:
        super().__init__()
        self.m = model
        self.left = left
        fr = model.encoder_frontend
        w = fr.pos_conv.weight.detach()
        self.half = w.shape[-1] // 2
        self.register_buffer("w_past", w[..., : self.half + 1].clone())
        self.register_buffer("w_fut", w[..., self.half + 1:].clone())
        self.pos_bias = fr.pos_conv.bias
        self.groups = fr.pos_conv.groups
        self.attn_layers = [i for i, l in enumerate(model.encoder.layers) if l.self_attn is not None]

    def forward(self, wav, pos_cache, token_bias, *kv):
        m = self.m
        fr = m.encoder_frontend
        x = fr.feature_extractor(wav)                       # (1, n, C)
        x = fr.model_dim_proj(fr.post_extract_layer_norm(x))
        xt = x.transpose(1, 2)
        past = F.conv1d(torch.cat([pos_cache, xt], -1), self.w_past, self.pos_bias, groups=self.groups)
        fut = F.conv1d(F.pad(xt, (0, self.w_fut.shape[-1]))[..., 1:], self.w_fut, None, groups=self.groups)
        x = x + F.gelu(past + fut).transpose(1, 2)
        new_pos = torch.cat([pos_cache, xt], -1)[..., -self.half:]
        new_kv = []
        for i, layer in enumerate(m.encoder.layers):
            att = layer.self_attn
            if att is not None:
                j = self.attn_layers.index(i)
                h = layer.self_attn_layer_norm(x)
                n, t, _ = h.shape
                shape = (n, t, att.num_heads, att.head_dim)
                q = att.q_proj(h).view(shape).transpose(1, 2)
                k = att.k_proj(h).view(shape).transpose(1, 2)
                v = att.v_proj(h).view(shape).transpose(1, 2)
                k = torch.cat([kv[2 * j], k], 2)
                v = torch.cat([kv[2 * j + 1], v], 2)
                k, v = k[:, :, -(self.left + t):], v[:, :, -(self.left + t):]
                out = F.scaled_dot_product_attention(q, k, v)
                x = x + att.output_proj(out.transpose(1, 2).reshape(n, t, -1))
                new_kv += [k[:, :, -self.left:], v[:, :, -self.left:]]
            elif layer.attn_bias is not None:
                x = x + layer.attn_bias.to(x.dtype)
            if layer.ffn is not None:
                x = x + layer.ffn(layer.ffn_layer_norm(x))
            elif layer.ffn_bias is not None:
                x = x + layer.ffn_bias.to(x.dtype)
        logits = m.final_proj(m.encoder.layer_norm(x))
        ids = (logits[0] + token_bias).argmax(-1)[None]
        return (ids, new_pos, *new_kv)


def io_names(model: PrunableCTC):
    layers = [i for i, l in enumerate(model.encoder.layers) if l.self_attn is not None]
    ins = ["wav", "pos_cache", "token_bias"] + [f"{kv}_{i}" for i in layers for kv in ("k", "v")]
    outs = ["ids", "pos_cache_out"] + [f"{kv}_{i}_out" for i in layers for kv in ("k", "v")]
    return layers, ins, outs


def export_stream(model: PrunableCTC, path: Path, left: int = 128, opset: int = 18) -> dict:
    model = _plain(model)
    step = StreamStep(model, left).eval()
    layers, ins, outs = io_names(model)
    n = 16
    wav = torch.randn(1, n * 320 + 80)
    d = model.cfg.model_dim
    pos = torch.randn(1, d, step.half)
    bias = torch.zeros(model.final_proj.weight.shape[0])
    kv = []
    for i in layers:
        att = model.encoder.layers[i].self_attn
        for _ in range(2):
            kv.append(torch.randn(1, att.num_heads, 20, att.head_dim))
    axes = {"wav": {1: "samples"}, "ids": {1: "frames"}}
    for name in ins[3:]:
        axes[name] = {2: "past"}
    for name in outs[2:]:
        axes[name] = {2: "kept"}
    with torch.no_grad():
        torch.onnx.export(step, (wav, pos, bias, *kv), str(path), dynamo=False, opset_version=opset,
                          input_names=ins, output_names=outs, dynamic_axes=axes)
    return {"left_frames": left, "pos_frames": step.half, "layers": layers,
            "heads": [model.encoder.layers[i].self_attn.num_heads for i in layers],
            "head_dim": [model.encoder.layers[i].self_attn.head_dim for i in layers],
            "model_dim": d}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="the exported model folder (model.onnx, netra-model.json)")
    ap.add_argument("--source", required=True, help="the PyTorch checkpoint or release it was exported from")
    ap.add_argument("--left", type=int, default=128, help="attention left context in 20 ms frames")
    ap.add_argument("--chunk", type=int, default=32, help="default chunk in frames (640 ms)")
    args = ap.parse_args(argv)
    model, _ = load_release(args.source)
    folder = args.folder.resolve()
    info = export_stream(model, folder / "stream.onnx", args.left)
    cfg = json.loads((folder / "netra-model.json").read_text())
    cfg["graphs"].pop("stream", None)
    info["graph"] = "stream.onnx"
    info["chunk_frames"] = args.chunk
    cfg["streaming"] = info
    write_config(folder, cfg)
    print(f"wrote {folder / 'stream.onnx'} ({(folder / 'stream.onnx').stat().st_size / 1e6:.0f} MB), left {args.left} frames")


if __name__ == "__main__":
    main()
