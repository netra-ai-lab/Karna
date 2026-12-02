"""The streaming benchmark of docs/research/karna-base-next.md: today's workaround (S0, S1) against
native chunk streaming (S2), on training checkpoints (``{"arch", "model"}``), from the training venv
(torch; onnxruntime is not needed: PyTorch and ONNX gave identical text on 40/40 clips).

``sets``: greedy CER / WER of dev or test manifests at full context and at each chunk size. Chunk
mode on the whole clip gives exactly what the streaming engine gives (tested), so this is the
streamed text.

    python scripts/eval_chunked.py sets --ckpt training/runs/base_stream/stream_a/best.pt \\
        --chunks 8,16,32,64

``live``: long sessions from ``realworld_eval.make_stream`` (40 utterances with 0.3-2 s gaps), the
same audio and the same ``Endpointer`` settings for every system:

- ``workaround`` (S0 with the 1.3.0 checkpoint, S1 with the new one): ``karna.streaming``'s own
  ``StreamingTranscriber``: a partial re-decodes the whole open utterance each time it has grown by
  0.8 s, the final decodes the closed segment, with 0.5 s padding and 1 s of the previous utterance
  as context.
- ``native`` (S2): ``karna_train.stream_engine.ChunkStreamer``, one per endpointed segment (no
  audio encoded twice), each chunk encoded once and its text appended.
- ``twopass`` (S3): S2's drafts, then one full-context decode of each closed segment for its final
  (padding and 1 s of context as the workaround's finals); the draft is rewritten once.

Every decode uses the ``auto`` language mask and ``clean_khmer``; finals are greedy, or with
``--decoder beam`` CTC beam search with karna-lm at karna-base's tuned settings (partials stay greedy).
A simulated clock: audio arrives in 100 ms pushes in real time; one worker runs the decodes one at a
time, each costing its measured compute time; a final goes first, and a partial runs only when the
worker is free (the server's "latest wins").

Metrics (``session_metrics``):
- cer / wer: the joined finals against the joined references (``realworld_eval.score``)
- erased_per_char: characters erased from the screen (a shown text replaced by one that keeps less
  of it) per character of final text; 0 for native streaming
- char_delay_s (median, p90): from a character's audio to the moment it is on screen for good. Its
  audio time is the end of its CTC frame in the system model's own full-context decode of the
  segment, matched to the final text character by character (difflib)
- first_char_s: from an utterance's start to its first settled character; done_s: from its end to
  its last one (negative when the text was complete before the utterance's trailing silence ended)
- frames_per_audio_s: encoder frames computed per second of audio; compute_per_audio_s: measured
  seconds of model time per second of audio; lag_s: how far the worker ends behind the audio

    python scripts/eval_chunked.py live --ckpt training/runs/base_stream/stream_a/best.pt \\
        --system native --chunks 16,32 --streams fleurs_km_dev@noise,libri_dev@clean

- partial_cer: each shown text before its final against the reference prefix it matches best
  (``prefix_cer``; the reference stretch of a segment comes from aligning the joined finals to the
  joined references), averaged over the time it was on screen

Results: training/runs/eval/chunked/<tag>.json.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT), str(ROOT / "scripts")]

from karna.inference.bias import language_bias  # noqa: E402
from karna.text import SPECIAL, CharVocab, clean_khmer, normalize_text  # noqa: E402
from karna_train.model import ArchConfig, PrunableCTC  # noqa: E402
from karna_train.stream_engine import ChunkStreamer  # noqa: E402

RATE, HOP, WIN = 16000, 320, 400
OUT = ROOT / "training" / "runs" / "eval" / "chunked"


def load_model(path: str, device: str) -> PrunableCTC:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = PrunableCTC(ArchConfig.from_dict(ck["arch"]))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


# ---------------------------------------------------------------- sets

def run_sets(args) -> dict:
    import yaml

    from karna_train import PROJECT_ROOT
    from karna_train.data import ASR_ROOT, load_eval_set
    from karna_train.evaluate import evaluate
    from karna_train.train import CACHE_DIR

    cfg = yaml.safe_load(open(args.config))
    sets_cfg = cfg["eval"]["sets"]
    if args.sets:
        sets_cfg = {k: v for k, v in sets_cfg.items() if k in args.sets.split(",")}
    vocab = CharVocab.default()
    sets = {n: load_eval_set(PROJECT_ROOT / s["manifest"], vocab, Path(os.path.expandvars(s.get("root") or ASR_ROOT)),
                             limit=s.get("limit"), cache_dir=CACHE_DIR) for n, s in sets_cfg.items()}
    model = load_model(args.ckpt, args.device)
    dev = torch.device(args.device)
    strip = lambda res: {n: {k: v for k, v in r.items() if k != "examples"} for n, r in res.items()}  # noqa: E731
    out = {"full": strip(evaluate(model, sets, vocab, device=dev, max_batch_seconds=args.batch_s))}
    print("full", {n: round(r.get("wer", r["cer"]), 4) for n, r in out["full"].items()}, flush=True)
    for c in args.chunks:
        res = strip(evaluate(model, sets, vocab, device=dev, max_batch_seconds=args.batch_s, chunk=c, left=args.left))
        out[f"{c * 20}ms"] = res
        print(f"{c * 20}ms", {n: round(r.get("wer", r["cer"]), 4) for n, r in res.items()}, flush=True)
    return out


# ---------------------------------------------------------------- decoding

class Decoder:
    """Full-context greedy decodes with the ``auto`` mask, timed (the workaround's decode)."""

    def __init__(self, model: PrunableCTC, vocab: CharVocab, device: str, beam: "Beam | None" = None) -> None:
        self.m, self.vocab, self.device, self.beam = model, vocab, torch.device(device), beam
        self.bias = torch.as_tensor(language_bias(vocab.pieces, "auto"), device=self.device)
        self.calls: list[tuple[float, int]] = []  # (seconds, frames)

    @torch.no_grad()
    def _run(self, wav: np.ndarray, skip: int = 0, beam: bool = False) -> str:
        from karna_train.model import normalize_audio_

        x = torch.as_tensor(np.asarray(wav, np.float32), device=self.device)[None].clone()
        lens = torch.tensor([x.shape[1]], device=self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        normalize_audio_(x, lens)
        logits = self.m(x, lens)["logits"][0]
        first = int(self.m.frame_lengths(torch.tensor([skip]))[0]) if skip > 0 else 0
        if beam:
            text = self.beam(logits[first:])
        else:
            text = self.vocab.greedy((logits.float() + self.bias).argmax(-1).tolist()[first:])
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.calls.append((time.perf_counter() - t0, logits.shape[0]))
        return clean_khmer(text)

    @torch.no_grad()
    def ids(self, wav: np.ndarray) -> list[int]:
        from karna_train.model import normalize_audio_

        x = torch.as_tensor(np.asarray(wav, np.float32), device=self.device)[None].clone()
        lens = torch.tensor([x.shape[1]], device=self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        normalize_audio_(x, lens)
        logits = self.m(x, lens)["logits"][0]
        ids = (logits.float() + self.bias).argmax(-1).tolist()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.calls.append((time.perf_counter() - t0, len(ids)))
        return ids

    def text(self, wav: np.ndarray) -> str:
        return self._run(wav)

    def tail(self, wav: np.ndarray, skip: int) -> str:
        return self._run(wav, skip)

    def text_beam(self, wav: np.ndarray) -> str:
        return self._run(wav, beam=True)

    def tail_beam(self, wav: np.ndarray, skip: int) -> str:
        return self._run(wav, skip, beam=True)


class Beam:
    """CTC prefix beam search with the published karna-lm and karna-base's tuned settings, over the
    blank + ``auto`` columns, as ``karna.inference.recognizer`` does with the graph's ``sub_logp``."""

    def __init__(self, vocab: CharVocab, settings_for: str = "karna-base") -> None:
        from karna.inference.bias import lm_alphabet, lm_subset
        from karna.inference.lm import CharLM, symbol_map
        from karna.models import lm_settings

        found = lm_settings(settings_for)
        if found is None:
            raise RuntimeError("no language model (KARNA_LM=none, or karna-lm not cached)")
        path, opts = found
        self.vocab, self.lm = vocab, CharLM(path)
        self.alpha, self.cols = lm_alphabet(vocab.pieces), lm_subset(vocab.pieces)
        self.symbols = symbol_map(self.lm, vocab.pieces, self.alpha)
        khmer = np.array([False] + [("ក" <= vocab.pieces[i] <= "៿" or "᧠" <= vocab.pieces[i] <= "᧿")
                                    for i in self.alpha])
        opts = dict(opts)
        latin = opts.pop("insertion_bonus_latin", None)
        if latin is not None:
            opts["insertion_bonus"] = np.where(khmer, float(opts.get("insertion_bonus", 0.0)), latin)
        self.opts, self.path = opts, path

    def __call__(self, logits: torch.Tensor) -> str:
        from karna.inference.beam import beam_search

        lp = torch.log_softmax(logits.float()[:, self.cols], -1).cpu().numpy()
        return self.vocab.decode([self.alpha[c - 1] for c in beam_search(lp, self.lm, self.symbols, **self.opts)])


def char_times(ids: list[int], vocab: CharVocab) -> tuple[str, list[int]]:
    """Greedy text (no clean-up) and, per character, the frame it was emitted at."""
    text, frames, prev = [], [], None
    for f, i in enumerate(ids):
        if i != prev and i not in SPECIAL:
            piece = vocab.decode([i])
            text.append(piece)
            frames += [f] * len(piece)
        prev = i
    return "".join(text), frames


def align_times(final: str, ref_text: str, ref_frames: list[int]) -> list[float]:
    """A frame for every character of ``final``: matched characters take the reference character's
    frame; the others the nearest matched frame before them (or after, at the start)."""
    out: list[float | None] = [None] * len(final)
    sm = difflib.SequenceMatcher(None, final, ref_text, autojunk=False)
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            out[a + k] = ref_frames[b + k]
    last = next((x for x in out if x is not None), 0)
    for k in range(len(out)):
        if out[k] is None:
            out[k] = last
        last = out[k]
    return [float(x) for x in out]


def prefix_cer(p: str, r: str) -> float:
    """Edit distance of ``p`` to the reference prefix it matches best, over that prefix's length:
    how wrong a partial is about the part of the utterance it has reached."""
    if not p:
        return 0.0
    if not r:
        return 1.0
    prev = list(range(len(r) + 1))  # row i: distance of p[:i] to r[:j]
    for i, a in enumerate(p, 1):
        cur = [i] + [0] * len(r)
        for j, b in enumerate(r, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b))
        prev = cur
    j = min(range(len(prev)), key=lambda k: (prev[k] / max(k, 1), -k))
    return min(1.0, prev[j] / max(j, 1))


def segment_refs(segs: list[dict], ref: str) -> list[str]:
    """For each segment, the stretch of the (space-free) joined reference its final text covers,
    from an alignment of the joined finals to the joined reference."""
    finals = [s["final"].replace(" ", "") for s in segs]
    hyp = "".join(finals)
    r = ref.replace(" ", "")
    to_ref = [0] * (len(hyp) + 1)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, hyp, r, autojunk=False).get_opcodes():
        for k in range(i1, i2 + 1):
            to_ref[k] = j1 + (round((k - i1) * (j2 - j1) / (i2 - i1)) if i2 > i1 else 0)
    out, pos = [], 0
    for f in finals:
        a, b = to_ref[pos], to_ref[pos + len(f)]
        out.append(r[a:b])
        pos += len(f)
    return out


# ---------------------------------------------------------------- live sessions

def run_workaround(model, vocab, audio: np.ndarray, device: str, push: int,
                   beam: Beam | None = None) -> tuple[list[dict], Decoder, float]:
    from karna.streaming import StreamingTranscriber

    dec = Decoder(model, vocab, device, beam)
    finals = {"final_decode": dec.text_beam, "final_decode_context": dec.tail_beam} if beam else {}
    live = StreamingTranscriber(dec.text, decode_context=dec.tail, partial_interval_s=0.8, **finals)
    segs: dict[int, dict] = {}
    free = 0.0

    def run(job) -> tuple[str, float]:
        n0 = len(dec.calls)
        text = job()
        return text, sum(s for s, _ in dec.calls[n0:])

    def closed(seg, now: float) -> None:
        nonlocal free
        done = live.close(seg)
        rec = segs.setdefault(seg.id, {"shown": []})
        rec.update(start=int(round(seg.start_s * RATE)), audio=seg.audio)
        if done is not None:
            rec["final"] = ""
            rec["shown"].append((now, ""))
            return
        text, cost = run(live.job(seg.audio, final=True))
        free = max(now, free) + cost
        live.accept(seg, text)
        rec["final"] = text
        rec["shown"].append((free, text))

    for i in range(0, len(audio), push):
        end = min(i + push, len(audio))
        now = end / RATE
        for seg in live.push(audio[i:end]):
            closed(seg, now)
        if free <= now:
            due = live.due_partial()
            if due is not None:
                text, cost = run(live.job(due[1]))
                free = now + cost
                segs.setdefault(due[0], {"shown": []})["shown"].append((free, text))
    for seg in live.flush():
        closed(seg, len(audio) / RATE)
    out = [s for s in segs.values() if "final" in s]
    return out, dec, sum(s for s, _ in dec.calls)


class TimedStreamer(ChunkStreamer):
    def reset(self) -> None:
        super().reset()
        self.steps: list[dict] = []

    def _step(self, block_end: int, n_frames: int) -> list[int]:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        start = self.frames_done
        ids = super()._step(block_end, n_frames)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.steps.append({"first": start, "n": n_frames, "secs": time.perf_counter() - t0})
        return ids


def run_native(model, vocab, audio: np.ndarray, device: str, push: int, chunk: int,
               left: int | None, beam: Beam | None = None,
               two_pass: Decoder | None = None) -> tuple[list[dict], int, float]:
    """S2: drafts and finals from the chunk engine. With ``two_pass`` (S3), each closed segment is
    decoded once more at full context, as the workaround's finals are (0.5 s of zeros each side,
    the previous segment's last 1 s in front), and that text is the final."""
    from karna.streaming import Endpointer

    bias = language_bias(vocab.pieces, "auto")
    ep = Endpointer()  # the same defaults as the workaround's
    segs: list[dict] = []
    cur: dict | None = None
    free = 0.0
    fed = 0  # absolute sample up to which audio has gone into a streamer

    def feed(seg: dict, upto: int, now: float, final: bool = False) -> None:
        nonlocal free, fed
        eng = seg["eng"]
        lo = seg["start"] + eng.n_raw
        if upto > lo:
            eng.push(audio[lo:upto])
            fed = max(fed, upto)
        if final:
            eng.finish()
        for st in eng.steps[seg["done"]:]:
            free = max(now, free) + st["secs"]
            seg["shown"].append((free, clean_khmer(vocab.greedy(eng.ids[: st["first"] + st["n"]]))))
        seg["done"] = len(eng.steps)

    pad = np.zeros(RATE // 2, np.float32)

    def close(seg: dict, upto: int, now: float) -> None:
        nonlocal free
        feed(seg, upto, now, final=True)
        seg["final"] = clean_khmer(vocab.greedy(seg["eng"].ids))
        seg_audio = audio[seg["start"]:seg["start"] + seg["eng"].n_raw]
        if two_pass is not None:
            ctx = segs[-1]["audio"][-RATE:] if segs else np.zeros(0, np.float32)
            wav = np.concatenate([pad, ctx, seg_audio, pad])
            run = two_pass.tail_beam if beam is not None else two_pass.tail
            seg["final"] = run(wav, len(pad) + len(ctx))
            cost, n = two_pass.calls[-1]
            seg["beam_s"], seg["pass2_frames"] = cost, n
            free = max(now, free) + cost
            seg["shown"].append((free, seg["final"]))
        elif beam is not None and seg["eng"].logits:
            t0 = time.perf_counter()
            seg["final"] = clean_khmer(beam(torch.cat(seg["eng"].logits)))
            cost = time.perf_counter() - t0
            seg["beam_s"] = cost
            free = max(now, free) + cost
            seg["shown"].append((free, seg["final"]))
        seg["audio"] = seg_audio
        segs.append(seg)

    for i in range(0, len(audio), push):
        end = min(i + push, len(audio))
        now = end / RATE
        for s in ep.push(audio[i:end]):
            if cur is not None:
                seg_end = int(round(s.start_s * RATE)) + len(s.audio)
                close(cur, max(seg_end, cur["start"] + cur["eng"].n_raw), now)
                cur = None
        if ep.frames:
            if cur is None:
                cur = {"start": max(int(ep.seg_start), fed), "shown": [], "done": 0,
                       "eng": TimedStreamer(model, chunk, left, device=device, bias=bias,
                                            keep_logits=beam is not None and two_pass is None)}
            feed(cur, end, now)
    ep.flush()
    if cur is not None:
        close(cur, len(audio), len(audio) / RATE)
    frames = sum(s["eng"].frames_encoded + s.get("pass2_frames", 0) for s in segs)
    compute = sum(st["secs"] for s in segs for st in s["eng"].steps) + sum(s.get("beam_s", 0.0) for s in segs)
    return segs, frames, compute


def session_metrics(segs: list[dict], refs: list[str], spans, lang: str, dur: float, timing: Decoder,
                    vocab: CharVocab, frames: int, compute: float, lag_end: float) -> dict:
    import realworld_eval as rw

    hyp = " ".join(s["final"] for s in segs if s["final"])
    ref = " ".join(vocab.filter(normalize_text(r, lang)) for r in refs)
    res = rw.score([ref], [vocab.filter(hyp) if lang == "km" else hyp], [lang])
    erased = total = 0
    chars = []  # (audio time, settled time)
    p_err = p_time = 0.0
    for s, seg_ref in zip(segs, segment_refs(segs, ref)):
        # partial accuracy: every shown text before the final, weighted by how long it was shown
        for (t0, text), (t1, _) in zip(s["shown"], s["shown"][1:]):
            if text and t1 > t0:
                p_err += prefix_cer(text.replace(" ", ""), seg_ref) * (t1 - t0)
                p_time += t1 - t0
        shown, final = s["shown"], s["final"]
        total += len(final)
        for (_, a), (_, b) in zip(shown, shown[1:]):
            lcp = len(os.path.commonprefix([a, b]))
            erased += len(a) - lcp
        if not final:
            continue
        # when each prefix of the final text was last absent from the screen
        settle = [shown[-1][0]] * len(final)
        for k in range(len(final)):
            t = shown[-1][0]
            for when, text in reversed(shown):
                if text[: k + 1] == final[: k + 1]:
                    t = when
                else:
                    break
            settle[k] = t
        ids = timing.ids(s["audio"])
        timing.calls.pop()  # timing decodes are not part of the system's compute
        ref_text, ref_frames = char_times(ids, vocab)
        frame_of = align_times(final, ref_text, ref_frames)
        for k, ch in enumerate(final):
            if ch.strip():
                chars.append(((s["start"] + frame_of[k] * HOP + WIN) / RATE, settle[k]))
    first, done = [], []
    for a, b in spans:
        inside = [c for c in chars if a / RATE <= c[0] <= b / RATE + 0.3]
        if inside:
            first.append(min(c[1] for c in inside) - a / RATE)
            done.append(max(c[1] for c in inside) - b / RATE)
    delays = [b - a for a, b in chars]
    res.update({
        "audio_s": round(dur, 1), "segments": len(segs), "utterances": len(spans),
        "erased_per_char": round(erased / max(total, 1), 4),
        "partial_cer": round(p_err / p_time, 4) if p_time else None,
        "char_delay_s": round(float(np.median(delays)), 3) if delays else None,
        "char_delay_p90_s": round(float(np.percentile(delays, 90)), 3) if delays else None,
        "first_char_s": round(float(np.median(first)), 3) if first else None,
        "done_s": round(float(np.median(done)), 3) if done else None,
        "frames_per_audio_s": round(frames / dur, 2), "compute_per_audio_s": round(compute / dur, 4),
        "lag_s": round(max(0.0, lag_end - dur), 3),
    })
    return res


def run_live(model, name: str, vocab: CharVocab, system: str, chunk: int | None, left: int | None,
             device: str, push_s: float = 0.1, beam: Beam | None = None) -> dict:
    import realworld_eval as rw

    audio, refs, spans, lang = rw.make_stream(name)
    push = int(push_s * RATE)
    timing = Decoder(model, vocab, device)
    if system == "workaround":
        segs, dec, compute = run_workaround(model, vocab, audio, device, push, beam)
        frames = sum(f for _, f in dec.calls)
    else:
        second = Decoder(model, vocab, device, beam) if system == "twopass" else None
        segs, frames, compute = run_native(model, vocab, audio, device, push, chunk, left, beam, second)
    lag_end = max((t for s in segs for t, _ in s["shown"]), default=0.0)
    res = session_metrics(segs, refs, spans, lang, len(audio) / RATE, timing, vocab, frames, compute, lag_end)
    res["system"] = ("workaround" if system == "workaround" else f"native {chunk * 20} ms" + (
        f", left {left * 20} ms" if left else "") + (", full-context finals" if system == "twopass" else "")) + (
        ", beam + LM finals" if beam else "")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["sets", "live"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--system", choices=["workaround", "native", "twopass"], default="native",
                    help="live mode: workaround (S0/S1), native chunk streaming (S2), or native drafts with "
                         "one full-context final per segment (S3)")
    ap.add_argument("--chunks", default="8,16,32,64", help="chunk sizes in 20 ms frames")
    ap.add_argument("--left", type=int, default=None, help="left context in frames (default: all)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--config", default=str(ROOT / "training/configs/base_stream/stream_a.yaml"))
    ap.add_argument("--sets", default=None, help="sets mode: comma-separated subset of the config's eval sets")
    ap.add_argument("--batch-s", type=float, default=60.0)
    ap.add_argument("--streams", default="fleurs_km_dev@clean,fleurs_km_dev@noise,fleurs_km_dev@far,"
                                         "libri_dev@clean,libri_dev@noise")
    ap.add_argument("--decoder", choices=["greedy", "beam"], default="greedy",
                    help="finals: greedy, or beam search with karna-lm (karna-base's settings); partials stay greedy")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    args.chunks = [int(c) for c in args.chunks.split(",")]
    torch.set_num_threads(args.threads)
    tag = args.tag or f"{Path(args.ckpt).parent.name}-{Path(args.ckpt).stem}-{args.mode}" + (
        f"-{args.system}" if args.mode == "live" else "") + ("-beam" if args.decoder == "beam" else "")
    if args.mode == "sets":
        out = run_sets(args)
    else:
        vocab = CharVocab.default()
        model = load_model(args.ckpt, args.device)
        beam = Beam(vocab) if args.decoder == "beam" else None
        out = {}
        for name in args.streams.split(","):
            for c in (args.chunks if args.system != "workaround" else [None]):
                r = run_live(model, name, vocab, args.system, c, args.left, args.device, beam=beam)
                out[f"{name}/{r['system']}"] = r
                print(name, json.dumps(r), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps({"ckpt": args.ckpt, "args": vars(args), "results": out}, indent=2) + "\n")
    print("->", OUT / f"{tag}.json")


if __name__ == "__main__":
    main()
