"""Chunk-by-chunk streaming inference for a ``PrunableCTC`` trained with dynamic chunks.

``ChunkStreamer`` encodes each chunk of ``chunk`` frames (20 ms each) once, when its audio has
arrived, and returns the new frames' CTC ids. Its output equals the model's streaming mode on the
whole utterance (``PrunableCTC.forward(chunk=..., left=...)`` after ``normalize_audio_chunked_``);
``test_streaming_train.py`` checks that. What it keeps between chunks:

- the running sums of the raw samples, and the samples normalised so far (each block of samples is
  normalised once, with the statistics up to its end, as ``normalize_audio_chunked_`` does);
- the conv front end's input: a frame reads 400 samples from 320 * t, so the next chunk's first
  frame needs the last 80 samples of the previous block;
- the positional conv's input over the last 64 frames (its past taps);
- for every attention layer, the keys and values of the last ``left`` frames (all of them when
  ``left`` is None).

Batch size 1, no padding. Pruning gates must be folded in (released checkpoints are).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .model import PrunableCTC

HOP, WIN = 320, 400  # conv front end: frame t reads samples [320 t, 320 t + 400)


class ChunkStreamer:
    def __init__(self, model: PrunableCTC, chunk: int, left: int | None = None,
                 device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32,
                 keep_logits: bool = False, bias: torch.Tensor | None = None,
                 norm_tau_s: float | None = None) -> None:
        """``bias``: added to the logits before the argmax (``karna.inference.bias.language_bias``).
        ``norm_tau_s``: None gives the statistics of every sample so far (what training used, on clips
        of at most 25 s, and what equals ``forward(chunk=...)``). A number gives an exponentially
        decaying window of that many seconds, for streams of any length and changing levels."""
        self.norm_tau = norm_tau_s
        self.keep_logits = keep_logits
        self.bias = None if bias is None else torch.as_tensor(bias, dtype=torch.float32, device=device)
        self.m, self.chunk, self.left = model, chunk, left
        self.device, self.dtype = torch.device(device), dtype
        fr = model.encoder_frontend
        w = fr.pos_conv.weight.detach()
        self.half = w.shape[-1] // 2
        self.w_past, self.w_fut = w[..., : self.half + 1], w[..., self.half + 1:]
        self.pos_bias = fr.pos_conv.bias.detach() if fr.pos_conv.bias is not None else None
        self.groups = fr.pos_conv.groups
        self.attn = [layer.self_attn for layer in model.encoder.layers]
        for a in self.attn:
            if a is not None and (a.hard_concrete_for_heads is not None or a.hard_concrete_for_layer is not None):
                raise ValueError("fold the pruning gates in first (prune())")
        self.reset()

    def reset(self) -> None:
        self.raw: list[np.ndarray] = []   # samples not normalised yet (from absolute index ``raw_base``)
        self.raw_base = 0
        self.n_raw = 0                    # samples received in all
        self.s1 = self.s2 = 0.0           # running sum and sum of squares (float64)
        self.cnt = 0.0                    # samples the sums stand for (decayed with ``norm_tau``)
        self.normed = np.zeros(0, np.float64)  # normalised samples still needed (from ``normed_base``)
        self.normed_base = 0              # absolute index of normed[0]; n normalised so far = base + len
        self.frames_done = 0
        self.pos_cache = torch.zeros(1, self.m.cfg.model_dim, self.half, device=self.device, dtype=self.dtype)
        self.kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.attn)
        self.ids: list[int] = []
        self.logits: list[torch.Tensor] = []
        self.frames_encoded = 0

    # ---- input

    def push(self, samples: np.ndarray) -> list[int]:
        """Add raw 16 kHz samples; encodes every chunk whose audio is complete. Returns new ids."""
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size:
            self.raw.append(samples)
            self.n_raw += samples.size
        out: list[int] = []
        c = self.chunk * HOP
        while True:
            k = self.frames_done // self.chunk
            need = (k + 1) * c + (WIN - HOP)  # samples up to the end of this chunk's last window
            if self.n_raw < need:
                break
            out += self._step(block_end=need, n_frames=self.chunk)
        return out

    def finish(self) -> list[int]:
        """End of the utterance: encode the last, shorter chunk (statistics over every sample)."""
        total = int(self.m.frame_lengths(torch.tensor([self.n_raw]))[0]) if self.n_raw >= WIN else 0
        out: list[int] = []
        while self.frames_done < total:
            out += self._step(block_end=self.n_raw, n_frames=min(self.chunk, total - self.frames_done))
        return out

    # ---- one chunk

    def _raw_upto(self, n: int) -> np.ndarray:
        """Received samples from ``raw_base`` up to absolute index ``n``."""
        if len(self.raw) > 1:
            self.raw = [np.concatenate(self.raw)]
        return self.raw[0][: n - self.raw_base] if self.raw else np.zeros(0, np.float32)

    def _normalise_to(self, end: int) -> None:
        start = self.normed_base + len(self.normed)
        if end <= start:
            return
        x = self._raw_upto(end).astype(np.float64)
        new = x[start - self.raw_base: end - self.raw_base]
        if self.norm_tau:
            d = float(np.exp(-len(new) / (self.norm_tau * 16000)))
            self.s1, self.s2, self.cnt = self.s1 * d, self.s2 * d, self.cnt * d
        self.s1 += float(new.sum())
        self.s2 += float((new * new).sum())
        self.cnt += len(new)
        mean = self.s1 / self.cnt
        var = max(self.s2 / self.cnt - mean * mean, 0.0)
        block = ((new - mean) / max(np.sqrt(var), 1e-7)).astype(np.float32).astype(np.float64)
        self.normed = np.concatenate([self.normed, block])

    @torch.no_grad()
    def _step(self, block_end: int, n_frames: int) -> list[int]:
        m, a = self.m, self.frames_done
        self._normalise_to(block_end)
        lo, hi = a * HOP, (a + n_frames - 1) * HOP + WIN
        wav = torch.as_tensor(self.normed[lo - self.normed_base: hi - self.normed_base],
                              dtype=self.dtype, device=self.device)[None]
        fr = m.encoder_frontend
        x = fr.feature_extractor(wav)[:, :n_frames]               # (1, L, C)
        x = fr.model_dim_proj(fr.post_extract_layer_norm(x))      # (1, L, D)
        xt = x.transpose(1, 2)
        past = F.conv1d(torch.cat([self.pos_cache, xt], -1), self.w_past, self.pos_bias, groups=self.groups)
        fut = F.conv1d(F.pad(xt, (0, self.w_fut.shape[-1]))[..., 1:], self.w_fut, None, groups=self.groups)
        x = x + F.gelu(past + fut).transpose(1, 2)
        self.pos_cache = torch.cat([self.pos_cache, xt], -1)[..., -self.half:]
        for i, layer in enumerate(m.encoder.layers):
            x = self._layer(i, layer, x)
        logits = m.final_proj(m.encoder.layer_norm(x))
        ids = (logits[0].float() + self.bias if self.bias is not None else logits[0]).argmax(-1).tolist()
        if self.keep_logits:
            self.logits.append(logits[0].float().cpu())
        self.frames_done += n_frames
        self.frames_encoded += n_frames
        self.ids += ids
        self._trim()
        return ids

    def _trim(self) -> None:
        """Drop the samples no later chunk reads, so a stream of any length holds a few seconds of audio:
        the next chunk's first frame starts at ``frames_done * HOP`` (normalised samples), and raw samples
        before the normalised point only fed the running sums."""
        keep = self.frames_done * HOP
        if keep > self.normed_base:
            self.normed = self.normed[keep - self.normed_base:]
            self.normed_base = keep
        done = self.normed_base + len(self.normed)
        if self.raw and done > self.raw_base:
            self.raw = [self.raw[0][done - self.raw_base:]]
            self.raw_base = done

    def _layer(self, i: int, layer, x: torch.Tensor) -> torch.Tensor:
        att = layer.self_attn
        if att is not None:
            h = layer.self_attn_layer_norm(x)
            n, t, _ = h.shape
            shape = (n, t, att.num_heads, att.head_dim)
            q = att.q_proj(h).view(shape).transpose(1, 2)
            k = att.k_proj(h).view(shape).transpose(1, 2)
            v = att.v_proj(h).view(shape).transpose(1, 2)
            if self.kv[i] is not None:
                k = torch.cat([self.kv[i][0], k], 2)
                v = torch.cat([self.kv[i][1], v], 2)
            # keys from (chunk start - left) on; this chunk's keys are all visible to it
            if self.left is not None:
                keep = self.left + t
                k, v = k[:, :, -keep:], v[:, :, -keep:]
            out = F.scaled_dot_product_attention(q, k, v)
            x = x + att.output_proj(out.transpose(1, 2).reshape(n, t, -1))
            self.kv[i] = (k if self.left is None else k[:, :, -self.left:],
                          v if self.left is None else v[:, :, -self.left:]) if (self.left is None or self.left > 0) else None
        elif layer.attn_bias is not None:
            x = x + layer.attn_bias.to(x.dtype)
        if layer.ffn is not None:
            x = x + layer.ffn(layer.ffn_layer_norm(x))
        elif layer.ffn_bias is not None:
            x = x + layer.ffn_bias.to(x.dtype)
        return x
