"""Draw the streaming figures (Netra chart style): how Karna is taught to stream and how it runs.

    python assets/make_streaming_figures.py

Writes assets/streaming_attention.png, assets/streaming_training.png and assets/streaming_runtime.png.
The attention masks are computed with the training code's own rule (training/karna_train/model.py::chunk_attention_mask).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "brand"))
from brand_colors import CHART, COLOR, OURS, apply  # noqa: E402

INK, MUTED, BG = COLOR["foreground"], COLOR["muted"], CHART["figureBackground"]
MAROON, YELLOW = COLOR["accent-maroon"], COLOR["accent-yellow"]
T_OR, T_MA, T_YE, CARD = COLOR["tint-orange"], COLOR["tint-maroon"], COLOR["tint-yellow"], COLOR["card"]


def mask(t: int, chunk: int, left: int | None) -> np.ndarray:
    idx = np.arange(t)
    c = idx // chunk
    allowed = c[None, :] <= c[:, None]
    if left is not None:
        allowed &= idx[None, :] >= (c[:, None] * chunk - left)
    return allowed


def box(ax, x, y, w, h, text, fc, ec=INK, ls="-", fs=10, bold=False, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=1.0, ls=ls, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", zorder=3, linespacing=1.35)


def arrow(ax, p, q, color=INK, ls="-", rad=0.0, lw=1.2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))


def canvas(w, h, xl, yl):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xl)
    ax.set_ylim(0, yl)
    ax.axis("off")
    return fig, ax


def attention() -> None:
    t, ch = 48, 8                       # 48 frames = 0.96 s drawn, a chunk of 8 frames = 160 ms
    panels = [("Full context (offline)", None, "every frame sees the whole utterance"),
              ("Chunked, no past", 0, "a chunk sees only itself"),
              ("Chunked with left context (streaming)", 16, "a chunk sees itself and the frames before it")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9))
    for ax, (title, left, note) in zip(axes, panels):
        m = np.ones((t, t), bool) if left is None else mask(t, ch, left)
        img = np.where(m, 1.0, 0.0)
        rgb = np.ones((t, t, 3))
        on = np.array([int(OURS[i:i + 2], 16) for i in (1, 3, 5)]) / 255
        off = np.array([int(CARD[i:i + 2], 16) for i in (1, 3, 5)]) / 255
        rgb[m] = on
        rgb[~m] = off
        ax.imshow(rgb, interpolation="nearest")
        for b in range(0, t + 1, ch):
            ax.axhline(b - 0.5, color=BG, lw=0.6)
            ax.axvline(b - 0.5, color=BG, lw=0.6)
        ax.set_title(title, fontsize=11.5, color=INK, pad=8)
        ax.set_xlabel("frame attended to (key)\n" + note, fontsize=9.5, color=MUTED)
        ax.set_ylabel("frame being computed (query)" if left is None else "", fontsize=9.5, color=MUTED)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(HERE / "streaming_attention.png", bbox_inches="tight")
    plt.close(fig)


def training() -> None:
    fig, ax = canvas(13, 6.6, 13, 6.6)
    box(ax, 0.2, 2.75, 1.9, 1.1, "Training clip\n(Khmer + English,\naugmented)", CARD, fs=10)
    box(ax, 2.7, 2.75, 1.9, 1.1, "Each batch\nflips a coin", T_YE, fs=10.5, bold=True)
    arrow(ax, (2.1, 3.3), (2.7, 3.3))
    # two paths
    box(ax, 5.3, 4.55, 3.2, 1.45, "Full-context batch (50%)\nwhole-clip statistics, full attention,\ncentred positional conv", T_MA, fs=9.5)
    box(ax, 5.3, 0.65, 3.2, 2.9, "", T_OR)
    ax.text(6.9, 3.25, "Chunked batch (50%)", ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK, zorder=3)
    ax.text(6.9, 2.7, "chunk 160 ms to 1.28 s, drawn per batch\nleft context: none, 1.28, 2.56 or 5.12 s", ha="center", va="center", fontsize=8, color=INK, zorder=3, linespacing=1.4)
    box(ax, 5.5, 1.82, 1.18, 0.55, "running\nnormalisation", BG, fs=8, ec=OURS)
    box(ax, 6.78, 1.82, 1.5, 0.55, "zero-future\npositional conv", BG, fs=8, ec=OURS)
    box(ax, 5.5, 0.82, 2.78, 0.75, "chunk attention mask\n(last panel of the attention figure)", BG, fs=8.5, ec=OURS)
    arrow(ax, (4.6, 3.55), (5.3, 5.1), rad=-0.1)
    arrow(ax, (4.6, 3.05), (5.3, 2.3), rad=0.1)
    # shared model
    box(ax, 9.2, 2.45, 1.9, 1.7, "The same\nweights\n\nkarna-base\n71M", T_OR, ec=OURS, fs=10, bold=True)
    arrow(ax, (8.5, 5.2), (9.5, 4.15), rad=-0.15)
    arrow(ax, (8.5, 2.2), (9.5, 2.45), rad=0.15)
    # losses
    box(ax, 11.5, 3.75, 1.35, 0.9, "CTC loss\n(every batch)", CARD, fs=9.5)
    box(ax, 11.5, 1.95, 1.35, 1.2, "KL to the\nfrozen anchor\n(clean full-\ncontext clips)", T_YE, fs=8.5)
    arrow(ax, (11.1, 3.5), (11.5, 4.1))
    arrow(ax, (11.1, 3.1), (11.5, 2.7))
    box(ax, 9.2, 0.65, 1.9, 0.85, "Frozen earlier\nmodel (anchor)", BG, ls="--", fs=9, ec=MUTED, color=MUTED)
    arrow(ax, (11.1, 1.05), (11.9, 1.95), color=MUTED, ls="--", rad=0.2)
    ax.text(6.5, 6.35, "One model learns both ways of listening; the coin flip is what makes it work for files and for live audio",
            ha="center", fontsize=10.5, color=MUTED)
    fig.savefig(HERE / "streaming_training.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def runtime() -> None:
    fig, ax = canvas(13, 6.2, 13, 6.2)
    # audio stream
    ax.text(0.15, 5.75, "Microphone, 16 kHz", fontsize=10.5, color=INK, fontweight="bold")
    n = 6
    for i in range(n):
        ax.add_patch(Rectangle((0.15 + i * 1.5, 5.0), 1.42, 0.55, fc=T_OR if i < 4 else CARD, ec=INK if i < 4 else MUTED, lw=1,
                               ls="-" if i < 4 else "--", zorder=2))
        ax.text(0.15 + i * 1.5 + 0.71, 5.275, f"chunk {i + 1}\n640 ms" if i < 5 else "…", ha="center", va="center", fontsize=8, color=INK if i < 4 else MUTED, zorder=3)
    ax.text(9.35, 5.275, "audio not yet spoken", fontsize=8.5, color=MUTED, va="center")
    arrow(ax, (5.65, 5.0), (5.65, 4.45))
    # the step
    box(ax, 0.15, 1.55, 8.0, 2.85, "", BG, ec=OURS)
    ax.text(0.35, 4.12, "One step: chunk 4 only, encoded once", fontsize=10.5, fontweight="bold", color=INK, va="center")
    box(ax, 0.4, 2.2, 1.9, 1.3, "Running\nnormalisation\n(numpy, a few sums)", CARD, fs=8.5)
    box(ax, 2.55, 2.2, 1.9, 1.3, "CNN +\npositional conv\n(cache: last 1.28 s\nof frames)", T_OR, fs=8.5, ec=OURS)
    box(ax, 4.7, 2.2, 2.2, 1.3, "Transformer layers\nattend to the chunk\n+ cached keys/values\nof the last 2.56 s", T_OR, fs=8.5, ec=OURS)
    box(ax, 7.1, 2.2, 0.9, 1.3, "CTC\nargmax", T_OR, fs=8.5, ec=OURS)
    for a, b in [(2.3, 2.55), (4.45, 4.7), (6.9, 7.1)]:
        arrow(ax, (a, 2.85), (b, 2.85))
    # caches
    box(ax, 0.4, 1.68, 7.6, 0.38, "caches in  →  caches out (older frames dropped, at most 2.56 s kept)", T_YE, fs=8.5, ec=MUTED)
    # outputs
    arrow(ax, (8.15, 2.9), (8.9, 1.5), rad=0.1)
    box(ax, 8.9, 0.3, 3.95, 1.55, "", CARD)
    ax.text(10.87, 1.55, "Text", fontsize=10.5, fontweight="bold", ha="center", color=INK)
    ax.text(10.87, 0.95, "new characters are appended\nnever rewritten: settles in ~0.5 s", fontsize=9, ha="center", va="center", color=INK, linespacing=1.4)
    # facts
    box(ax, 8.9, 2.5, 3.95, 2.45, "", T_MA)
    ax.text(10.87, 4.6, "Cost per chunk is constant", fontsize=10.5, fontweight="bold", ha="center", color=INK)
    ax.text(10.87, 3.6, "6.2 ms on GPU, 31 ms on CPU\nper 640 ms chunk\n\nmemory flat over a 52.6 min stream", fontsize=9.5, ha="center", va="center", color=INK, linespacing=1.4)
    # optional rescoring
    box(ax, 0.15, 0.3, 8.0, 0.95, "At the end of a sentence, optionally: re-decode that sentence once with full context (final=\"rescore\"),\nwith beam search and the language model for the most accurate text", T_YE, fs=8.8, ec=MUTED)
    fig.savefig(HERE / "streaming_runtime.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    apply()
    plt.rcParams["font.sans-serif"] = ["Kantumruy Pro", "DejaVu Sans"]
    attention()
    training()
    runtime()
    print("wrote streaming_attention.png, streaming_training.png, streaming_runtime.png in", HERE)
