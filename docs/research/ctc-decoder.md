# A transformer decoder next to CTC, or speculative decoding: what Karna could gain

2026-11-29. Research only. Nothing here is trained or shipped.

## Short answer

1. **Measured on our own models: the beam is not where Karna's errors are.**
   - On the conditions that hurt most in real use (noise, far-field, spontaneous Khmer), the correct transcript is in the 16-best list for only 1–14 % of utterances.
   - Even a perfect re-ranker of that list would remove at most 1–8 % of the errors.
   - Those errors are acoustic, so they have to be fixed in the encoder: more and noisier training data, augmentation, a bigger encoder.
2. **Where a decoder can help** is clean read Khmer (up to 19 % of errors on slr42) and English (17–29 %).
3. **Speculative decoding is a speed technique for an autoregressive decoder.** It does not improve accuracy by itself. We have no autoregressive decoder, so it has nothing to speed up yet.
4. **Recommended plan (2026-11-29, agreed with the user): one joint training run per model.**
   - Continue training karna-base and karna-large on the new corpora with noise, reverberation and far-field augmentation, **with a small attention decoder trained jointly from the start** (loss 0.7 CTC + 0.3 attention). The encoder pass over ~1,500 h is the expensive part, so this costs one run instead of two.
   - CTC stays the product (live, CPU, greedy drafts) and is what the release is judged on. The decoder rescores the beam on finals (WeNet U2/U2++ style) and ships only if no dev set gets worse.
   - **Last, an autoregressive or speculative path,** only if the decoder, run autoregressively, clearly beats rescoring on our dev sets.

## 1. The ceiling, measured on Karna (`scripts/nbest_oracle.py`)

Method:
- Each model runs its released beam search, with karna-lm and its tuned settings, on the `realworld_eval` dev sets (cached log-probabilities).
- The **oracle** picks, per utterance, the hypothesis in the final beam closest to the reference. It is the floor that any second pass re-ranking that beam (an attention decoder, a bigger LM) can reach.
- **In beam** is the share of utterances whose reference is in the beam exactly.
- Metric: CER % for Khmer, WER % for English; beam of 16.

| Set | karna-large greedy | beam + LM | oracle@16 | ceiling (rel.) | in beam | karna-base beam + LM | oracle@16 | ceiling | in beam |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| slr42_dev (read, clean) | 8.90 | 7.59 | 6.14 | 19 % | 49 % | 8.56 | 6.93 | 19 % | 45 % |
| kmcorpus_dev (spontaneous) | 35.25 | 34.57 | 31.82 | 8 % | 14 % | 37.29 | 34.31 | 8 % | 12 % |
| FLEURS-km dev, clean | 9.63 | 8.37 | 7.68 | 8 % | 21 % | 12.21 | 11.45 | 6 % | 13 % |
| FLEURS-km dev, noise | 17.88 | 15.80 | 15.00 | 5 % | 8 % | 26.62 | 25.60 | 4 % | 2 % |
| FLEURS-km dev, far | 54.17 | 52.66 | 51.97 | 1.3 % | 1.3 % | 62.09 | 61.46 | 1.0 % | 0.7 % |
| LibriSpeech dev-clean | 4.85 | 4.04 | 2.85 | 29 % | 67 % | 6.89 | 5.08 | 26 % | 54 % |
| LibriSpeech dev, noise | 10.51 | 8.34 | 6.89 | 17 % | 47 % | 15.14 | 13.29 | 12 % | 27 % |
| LibriSpeech dev, far | 33.31 | 29.01 | 27.07 | 7 % | 16 % | 43.69 | 41.69 | 5 % | 5 % |

Larger beams barely move the ceiling. For karna-large at beam 32: far 51.6, noise 14.6, kmcorpus 30.8. The n-best of character CTC differs in a few characters, and on hard audio none of those variants is right.

The **encoder** is what moves these numbers. Going from karna-base to karna-large (71M → 217M):
- removes 15 % of far-field errors (62.1 → 52.7) and 41 % of noise errors (26.6 → 15.8)
- that is far more than any rescorer could, on the table above

The 1B teacher was better again (FLEURS-km 7.77 vs 10.20, RESULTS.md). The training recipe today has no noise or reverberation augmentation at all.

Realistic rescorers get some fraction of the oracle gap, not all of it. The one study that measured this on CTC n-best (2606.23306, 22M Zipformer CR-CTC, LibriSpeech) found:
- 11 CTC-internal scorers gave no significant gain at 16-best
- only an external masked LM helped: 9 % relative over 128-best, where the 16-best oracle alone sat 26 % below greedy

## 2. What the literature says

| Approach | Evidence (numbers from the papers' tables) | What it would mean for Karna |
| --- | --- | --- |
| **Attention rescoring** (U2 / U2++: CTC prefix beam → n-best → L2R and R2L decoders score each hypothesis in one teacher-forced pass) | AISHELL-1 U2++ Conformer: CTC prefix beam 5.19 → rescoring 4.63 CER (−11 %). AISHELL-2: 6.70 → 5.39 (−20 %) (U2++ Tables 1, 3). Decoders: 3 + 3 layers, d 256, FFN 2048, 10-best, CTC weight 0.5 at decoding, 0.3 in training. The R2L decoder adds about 3 % (4.78 → 4.63, Table 4). No RTF reported. The CTC baselines there have no external LM, while ours already has karna-lm. | The best fit. It is non-autoregressive at inference (one batched pass per final), exports to ONNX as a second graph, and can be trained with the encoder frozen. Expected gain: a fraction of the ceilings above, so English and clean Khmer, not far-field. Partials stay greedy. |
| **Joint CTC + attention training** on a pretrained SSL encoder | Zhao et al., IS 2022: a fine-tuned XLSR-53 CTC model as a frozen front end, plus a 12-layer Conformer and a 6-layer decoder. On 15 low-resource languages, 50.7 → 47.2 WER without an LM (−6.9 %, Table 4). The plain CTC model with a 4-gram LM was 45.5, better than the hybrid without an LM. Preformer (2112.07254): AISHELL-1 test 6.3 → 4.6 against its own transformer baseline; no CTC-only row. | The gain over CTC is about the size of what our LM already gives. Training the decoder jointly, with the encoder unfrozen, may also help the encoder, but that changes the CTC output and needs the full before/after evaluation. Worth trying only after rescoring with a frozen encoder shows a gain. |
| **Autoregressive LLM-style decoder** (Omnilingual LLM-ASR: the same wav2vec2 encoders plus a 12-layer, 4096-d, 1.2B decoder) | Test CER, CTC vs LLM-ASR (Table 5): FLEURS-81 at 1B 8.6 → 6.6, at 300M 11.8 → 7.8; CV22-76 at 1B 14.8 → 6.5. Low-resource bucket (<10 h): 7B 18.6 → 18.0 (Table 8). There are no per-language Khmer numbers and no RTF. | The largest proven gain, but the decoder alone is 5–17× our models, autoregressive over hundreds of Khmer characters per utterance, with beam 5. That doesn't fit CPU or live use. As a separate GPU "accurate" mode for files it is a product decision, not a decoder add-on. |
| **Speculative decoding with CTC drafts** (2603.11243, IBM) | The greedy CTC output is the draft. If every frame's entropy is below τ, it is accepted with no decoder pass; otherwise one decoder pass verifies it, and if that fails, decoding continues autoregressively from the verified prefix. Granite-speech 1B (Table 1, Open ASR average): AR 5.75 WER, RTFx 564. "High accuracy" mode 5.58 at 548 (no faster). "High RTFx" mode 6.56 at 2491 (4.4× faster, but +14 % WER, nearly all CTC). | This is how to make an autoregressive decoder affordable: confident utterances skip it. It presupposes a decoder that beats CTC + LM, which we don't have. The CTC entropy gate is useful on its own, as a confidence signal deciding when to run any second pass. |
| **Other speculative methods** (SpecASR 2507.18181, token-map drafting 2507.21522, alignment drift 2608.12703, acoustic progress 2609.33245, CTC drafter for LLMs 2412.00061) | All measure speedups of an autoregressive target, from 1.1× to 3.8×, "lossless", with no accuracy gain over the target. None compares with a CTC-only system. | Not applicable until an autoregressive decoder exists. |
| **Mask-CTC** (masks low-confidence CTC tokens, fills them in parallel) | WSJ (BPE): CTC 17.9 → 12.1 WER at CPU RTF 0.07 (Table 1). CSJ **character-level**: CTC 6.51 / 4.71 / 5.49 vs Mask-CTC 6.56 / 4.57 / 4.96 (Table 3), so little gain. The output length is fixed by CTC, which can't fix insertions or deletions. | Character-level Khmer is the case where it gained least. Skip. |
| **Paraformer / Paraformer-v2** (non-autoregressive decoder fed CTC-compressed embeddings) | AISHELL-1: CTC 5.7 / 6.2 → Paraformer-v2 4.5 / 4.9 CER. RTF 0.010 on a V100 against 0.254 for an AED with beam (Tables 2, 5). | A different model, trained from scratch as a whole. Out of scope for continuing from our checkpoints. |

## 3. Recommendation

**One continued-training run per model: encoder + CTC + attention decoder, trained jointly.**
- Data: DDD + FLEURS + the six new corpora (prepared and checked in `training/data/extra/`, after review).
- Augmentation: noise, reverberation and far-field. This is the only lever with evidence on the conditions where Karna is weak.

Why joint rather than a frozen encoder afterwards:
- The encoder pass is the expensive part on one 12 GB RTX 3060. A decoder head adds little to it, while a second run would repeat it.
- The decoder learns on the encoder that ships.
- The attention loss may also help the CTC branch. That has not been shown for a pretrained, pruned CTC encoder like ours, so the run below measures it rather than assumes it.

**Model.** A small left-to-right transformer decoder (`karna_train/decoder.py`):
- karna-large: 4 layers, d 512, 8 heads, FFN 2048, about 25M parameters with the 9,812-entry embedding (+100 MB fp32). karna-base: 4 layers, d 384.
- It cross-attends over a projection of the final encoder states. It outputs over the same 9,812-character vocabulary plus `<sos/eos>`, with label smoothing 0.1.
- An R2L twin is optional, for the last about 3 %.

**Training safeguards.**
- **The CTC weight is high: 0.7 CTC + 0.3 attention.** The usual hybrid recipe (U2++, ESPnet) is 0.3 CTC, which lets the decoder dominate. For Karna, CTC is what runs live and on CPU.
- **Decoder warm-up.** The encoder is frozen for the first few thousand steps, so a randomly initialised decoder doesn't send noisy gradients into a trained encoder. Then everything trains, with a higher learning rate for the decoder than for the encoder (separate parameter groups).
- **Attribution.** karna-base (71M, cheap) also gets a CTC-only run with the same data, augmentation and steps. It shows whether the attention loss helps or hurts CTC. karna-large trains jointly only.
- **Memory.** Decoder logits are [batch, up to a few hundred Khmer characters, 9,813]. They cut the batch size on 12 GB, which gradient accumulation makes up.

**Release gates.**
- **CTC alone** (greedy and beam + LM) must be no worse than the 1.3.0 release on every dev set. It is reported on the existing sets and the new per-corpus test sets. This holds whether or not the decoder ships.
- **Decoder, finals only.**
  1. `beam_search_nbest` (added in this round, `karna/inference/beam.py`) gives the 16-best with its CTC and LM scores.
  2. `decoder.onnx` scores all 16 in one batched pass.
  3. The final score is `λ·ctc + (1−λ)·att + w·lm`, tuned on dev like `tune_lm.py`.
- **Gate the second pass on confidence** (CTC frame entropy, 2603.11243): confident finals keep the beam's answer, which bounds the added cost.
- **Measure against beam + LM:** dev CER/WER per set, CPU ms per final, live final latency.
- **Ship rule:** no dev set worse. Otherwise the decoder is dropped and the CTC model is released alone.
- **Go/no-go for an autoregressive or speculative path.** Decode the dev sets with the decoder autoregressively, offline. Speculative decoding is worth building only if that clearly beats rescoring (it can leave the beam; rescoring can't). It would use CTC drafts, entropy gating, and autoregressive fallback from the verified prefix.

**Expected gain.** The oracle above still bounds what the decoder can add: up to 19 % of errors on clean read Khmer and 17–29 % on English, but only 1–8 % on noise, far-field and spontaneous Khmer. Training jointly doesn't change that bound. On the weak conditions, the gain has to come from the data and augmentation reaching the encoder.

## Reproduce

```
venvs/karna-gpu/bin/python scripts/nbest_oracle.py --model karna-large --beams 8 16 32
venvs/karna-gpu/bin/python scripts/nbest_oracle.py --model karna-large --no-lm --beams 16
venvs/karna-gpu/bin/python scripts/nbest_oracle.py --model karna-base  --beams 8 16 32
venvs/karna-gpu/bin/python scripts/nbest_oracle.py --model karna-base  --no-lm --beams 16
```

These need the cached log-probabilities of `scripts/tune_lm.py` (`KARNA_EVAL_CACHE/logp/`). Results are in `training/runs/eval/realworld/oracle-*.json`.

Without the LM, the beam alone gives almost nothing over greedy (karna-large FLEURS-km clean 9.63 → 9.69, slr42 8.90 → 8.95). Today's beam gains all come from karna-lm, which is the same kind of gain a decoder would add.

## Sources

- U2++: https://arxiv.org/abs/2106.05642 · WeNet 2.0: https://arxiv.org/abs/2203.15455
- Zhao et al., IS 2022: https://www.isca-archive.org/interspeech_2022/zhao22c_interspeech.pdf · Preformer: https://arxiv.org/abs/2112.07254
- Omnilingual ASR: https://arxiv.org/abs/2511.09690
- Self-speculative decoding with CTC drafts: https://arxiv.org/abs/2603.11243 · SpecASR: https://arxiv.org/abs/2507.18181 · token-map drafting: https://arxiv.org/abs/2507.21522 · alignment drift: https://arxiv.org/abs/2608.12703 · acoustic progress propagation: https://arxiv.org/abs/2609.33245 · CTC drafter: https://arxiv.org/abs/2412.00061
- Mask-CTC: https://arxiv.org/abs/2005.08700 · Paraformer: https://arxiv.org/abs/2206.08317 · Paraformer-v2: https://arxiv.org/abs/2409.17746
- The CTC oracle gap: https://arxiv.org/abs/2606.23306
