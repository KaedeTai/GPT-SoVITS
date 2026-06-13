# Building a Taiwanese Hokkien voice clone: six months of GPT-SoVITS, tone sandhi, and discovering S1 was the bottleneck

> A long postmortem on training TTS for a low-resource tonal language. Failures, dead ends, MPS bugs, and one architectural insight that retroactively explained four months of wasted S2 retrains. Written for two readers: TW / low-resource NLP researchers, and GPT-SoVITS practitioners curious about non-Mandarin Chinese languages.

- Repo: <https://github.com/KaedeTai/GPT-SoVITS>
- Weights + demos: <https://huggingface.co/KaedeTai/gpt-sovits-tw>
- Full docs: [`TAIWANESE.md`](https://github.com/KaedeTai/GPT-SoVITS/blob/main/TAIWANESE.md)

> **Companion architecture guide.** This post is the lived-experience narrative.
> For the first-principles architectural deep-dive — how S1, S2, the RVQ codebook,
> and the TW vocab extension actually work, with `path:line` citations into the
> code — see [`docs/architecture/index.html`](../docs/architecture/index.html)
> ([中文版](../docs/architecture/index.zh-tw.html)).

---

## Why I did this

I am Taiwanese. I grew up around Hokkien (台語, *Tâi-gí*) — it was the language my grandmother spoke, the language my parents code-switched into when they wanted to keep something from us as kids. I never became fluent in it. I do not have a voice in my native language; my fluency lives in Mandarin and English.

The plan was simple: clone my voice in Taiwanese, so that I could synthesize speech in *Tâi-gí* using whatever Pe̍h-ōe-jī (POJ) text I type. Cultural preservation, family connection, a way to leave a recording in a language I never properly learned. Six months later, what I actually have is a model that ships *Tâi-gí* and Mandarin in one checkpoint, plus a research log of every blind alley along the way.

This post is the research log.

The short version: **after months of fine-tuning the S2 vocoder, the real bottleneck turned out to be the S1 GPT model — and the symptom that revealed it was wrong tones, not wrong audio quality.** Everything in this writeup is downstream of that one insight.

---

## What was shipped

A two-stage neural TTS that takes POJ-with-diacritics in and emits 32 kHz Taiwanese speech in one voice (mine). Mandarin works through an embedding transplant; English is weak — I'm honest about that.

| Language | Fluency | Pronunciation | Notes |
|---|---|---|---|
| Taiwanese (POJ) | ~80/100 | ~75/100 | Single trained speaker; long sentences (>60 syllables) occasionally drift. |
| Mandarin (中文) | usable | usable | Preserved via embedding transplant from the `s1v3` base. |
| English | weak | weak | Base never had real English. Don't ship this for English. |

Demos: see `tw_samples/demo_*.mp3` in the repo, or the HuggingFace card.

---

## The architecture in one paragraph

GPT-SoVITS is a two-stage TTS. **S1** is a small GPT that maps phoneme tokens → audio "semantic codes" (RVQ codebook indices). **S2** is a SoVITS v2Pro vocoder that converts those semantic codes plus a speaker embedding into a 32 kHz waveform. For Taiwanese, I expanded the S1 vocabulary from 732 to 1033 tokens — each Taiwanese syllable becomes one atomic `tw_<initial>_<nucleus>_<coda>_<tone>` token (301 entries total). At inference, a sandhi preprocessor walks the input POJ and rewrites non-final syllable tones to match what speakers actually produce. That's it. The rest of this post is why every piece of that paragraph took months to land on.

```
       ┌────────────────┐    ┌────────────────────┐    ┌─────────────┐
POJ ──▶│ Sandhi v1      │──▶ │ TW tokenizer       │──▶ │ S1 (GPT)    │
text   │ preprocessor   │    │ (732 + 301 tw_*)   │    │ trilingual  │
       └────────────────┘    └────────────────────┘    └──────┬──────┘
                                                              │
                          ┌──── reference wav (3-10 s) ───────┤
                          ▼                                   ▼
                  ┌─────────────────┐               ┌──────────────────┐
                  │ speaker emb     │──────────────▶│ S2 (SoVITS v2Pro)│
                  │ (cnhubert + sv) │               │ vocoder          │
                  └─────────────────┘               └────────┬─────────┘
                                                             ▼
                                                       32 kHz wav
```

---

## The journey, chronologically

### Phase 1: GPT-SoVITS r1 → r4 (the S2-focused era)

The starting point: take `s2Gv2Pro.pth` and `s1v3.ckpt` from upstream GPT-SoVITS and fine-tune both on Taiwanese data. The data:

- **300 user wavs** — me reading sheet rows of POJ, ~25 minutes total. Normalized to −23 LUFS.
- **15,704 MoE example sentences** from the Taiwan Ministry of Education's *Tâi-uân-gí* dictionary — multi-speaker, but cleanly transcribed.

Vocabulary: I separated TW into a sibling file `text/symbols2_tw.py` (1033 tokens — strict prefix-extension of the 732 Mandarin symbols). Routing through `version="v2ProTw"`. The first 732 rows are *byte-identical* to the Mandarin vocab; the 301 new rows are TW-specific. This decision matters later — keep that prefix-extension fact in mind.

Through r1 → r4, I burned a lot of cycles on:

- MPS compatibility patches — `.view()` → `.reshape()` across `module/{attentions,commons,models,modules,core_vq}.py`, `.contiguous().float()` in `module/losses.py` to fix the KL backward.
- Resume detection that accepts both `s2_G_*.pth` and `s2_full_*.pth`.
- DataLoader `num_workers=0` because anything else hung on macOS.

By r4 epoch 15 with the v1 sandhi preprocessor active at inference, Breeze-ASR-26 reported **4.44% CER** on a canonical 5-sentence eval. That felt like a ceiling. It was — but not for the reason I assumed.

### Phase 2: the F5-TTS detour (which failed)

About two months in, I started suspecting GPT-SoVITS' architecture was the limiter and tried porting the work to F5-TTS instead. F5 is a flow-matching, single-stage, character-level DiT model. Newer, cleaner, faster inference. If I could get TW working there, all of GPT-SoVITS' two-stage complexity would go away.

I made five attempts (v3 through v7). All failed. The audit lives in `~/tts/_f5_tts_tw_analysis/ROOT_CAUSE.md`. The condensed version:

**v3 — atomic syllable tokens, DiT unfrozen.** Added 2,578 `tw:<syllable>` tokens (vocab 2,546 → 5,124), unfroze DiT, let it learn. Result: catastrophic forgetting. TW CER 767%, ZH 859%, EN 1061% (the >100% numbers are deletion + insertion artifacts — the model emits garbage).

**v4 — same vocab, DiT frozen, only new rows trainable, LR=2e-6.** Zero embedding movement. Output bit-identical to baseline. The frozen DiT can't learn to consume new directions.

**v5 — LR sweep on v4.** Best 76.36% CER. Largely a Mandarin-ASR-measurement artifact on Hokkien output.

**v6 — LoRA r=8 on `to_q`/`to_k`/`to_v`.** Couldn't selectively help TW without leaking into ZH/EN routing.

**v7 — per-letter Private-Use-Area codepoints + warm-start embeddings + mixed 60/20/20 TW/ZH/EN batches.** The most careful attempt. Still didn't beat r4 e15 + sandhi v1.

**Why it failed, in one sentence:** new vocab rows are random-Gaussian at initialization, **nearly orthogonal** (cosine similarity ≈ 0.044) **to the trained DiT input manifold**. Freezing DiT means it projects orthogonal inputs to ~zero. Unfreezing means it pulls attention/FFN weights toward TW-only routing and forgets everything else. There is no in-between for character-level single-stage models, at least with the corpus sizes I had.

GPT-SoVITS sidesteps this by being two-stage: S1 is small, easily fine-tuned, and its output is discrete tokens that S2 already knows how to consume. The new TW token IDs feed into the *same* S2 codebook space the model already understands.

*Update 2026-05-28*: I came back to F5-TTS-TW for v8 through v12-scratch over the following weeks — per-syllable PUA, density matching, Phase-A-freeze-then-unfreeze, low-LR fine-tune resumes from the user-preferred ckpt, aggressive overfit, and finally a from-scratch random-init run. Every attempt shifted *which* failure mode I hit (forgetting vs no-learning vs NaN), not whether I hit one. The architecture-data mismatch is the controlling variable: F5-TTS expects ~100k+ hours of pretraining and I have ~16h. Twelve versions, all failed. F5-TTS-TW is now permanently retired — full post-mortem in [`_f5_tts_tw_POSTMORTEM.md`](https://github.com/KaedeTai/GPT-SoVITS/blob/main/_f5_tts_tw_POSTMORTEM.md) (in the parent `tts/` repo).

### Phase 3: the MLX inference port (which succeeded)

While the model training work was grinding, I needed faster inference for evaluation loops. The S2 decoder is the heaviest part at synthesis time. I ported it to MLX (Apple's array framework) for Apple Silicon: **3.1× faster decode**, ASR-verified output equivalence with the PyTorch path.

Repo: <https://github.com/KaedeTai/sovits-mlx>. `main` is the inference port; `training-port` is a Phase-1+2 prototype I later closed. (Profiling showed >60% of step time was in dataloader and net_g forward, not the parts MLX would speed up — not worth the build effort.)

This wasn't load-bearing for the main result but it materially shortened every eval cycle for the next four months.

### Phase 4: the label/audio mismatch discovery

Half-way through the S2 fine-tunes, something kept bothering me about the user-recording corpus. The text labels were *citation-tone* POJ (the form you read on the page), but the audio had natural sandhi (the form you actually pronounce mid-phrase). For example:

- Text label: `tńg-khì` (citation T2 + T3)
- What I actually said when recording: `tng3-khì` (sandhi'd T2 → T3 → T2-derived form)

The model trained on this was learning an **ambiguous mapping**: from a citation-tone token sequence to an audio realization that didn't match the tones in the label.

The fix: a sandhi preprocessor at inference. The Taiwanese tone-sandhi cycle is well-described:

```
T1 → T7        (high level → mid level)
T2 → T3        (high falling → low falling)
T3 → T2        (low falling → high falling)
T4 (-h) → T2   (drop -h, add acute)
T4 (-p/-t/-k) → T8
T5 → T7        (rising → mid level, northern convention)
T7 → T3        (mid level → low falling)
T8 (-h) → T3
T8 (-p/-t/-k) → T4
```

Apply this to non-final syllables in each phrase, send the rewritten POJ to the model, and the input tones now match what the model heard in training. Breeze-ASR-26 CER dropped from **8.89% → 4.44%** on the canonical 5-sentence test.

The preprocessor lives at `~/tts/GPT-SoVITS/sandhi_preprocessor.py` (refactored to 13 togglable flags in commit `ce197de`). Two history notes worth flagging:

- **`t7_to_t3` defaults to `False`** (commit `022b744`). Applying T7→T3 on non-final T7 syllables actively hurts r4 e15 on long content (POJ-CER 19.48% → 15.43%). The 5-sentence test is byte-identical either way because it has no non-final T7. This is the kind of regression that hides in narrow eval sets.
- **`citation_t3_remap` defaults to `False`** (same commit). The earlier `True` default was a "v2" calibration that turned out to regress at r4 e17. Every caller not explicitly passing `False` was running the regression. That was a silent bug for weeks.

### Phase 5: the r5 / r6 / r8 saga (S2 retrains that didn't help)

After the sandhi preprocessor moved the needle, I thought: what if I bake the sandhi into the *training labels* themselves, so I don't need preprocessing at inference?

**r5** retrained S2 on sandhi-applied corpus. Result at e16 + sandhi v1 = **4.44% CER**. Exact tie with r4. The "skip sandhi at inference" goal failed too: the g2p tokenizer produces different tokens for citation vs sandhi POJ regardless, so you still need the preprocessor.

**r5 e17** without sandhi at inference collapsed to 20.23%. e17 *with* sandhi was 12.76%. Cause: the `c_kl=0` workaround for the MPS KL backward bug caused word-level drift — turning off the KL regularizer entirely doesn't degrade gradually, it produces selective failures on individual words.

**r5 e18+** got corrupted by an I/O failure during ckpt save under memory pressure (a profile task was running batch-size 64 elsewhere on the machine). Training stopped.

**r6** was a full retrain on MLX with KL restored. Hypothesis: switching framework dodges the MPS bug. Full trajectory landed in the 14–49% CER band. e21 best at 13.97% — **>3× worse than r4 e15's 4.44%**. e19 spiked to 48.77% (run instability). Same per-sentence failure modes as r5.

A debugging silver lining: while investigating r6, I found `convert_full.py` was dropping the RVQ codebook EMA buffers (`inited`, `cluster_size`, `embed_avg`) on PT→MLX→PT round-trip. The first forward triggered a destructive k-means reinit. Fix shipped as commit `6671e48` on the `sovits-mlx` `training-port` branch.

**r8** in PyTorch (after fixing the EMA bug) tied r4. By this point I had run four full S2 retrains and not moved the headline number.

I started suspecting S2 wasn't the bottleneck.

### Phase 6: the aha moment

The thing that finally cracked it was *listening*, not measuring. I noticed the model said `tng5` where it should have said `tng2` for the syllable `tńg` (T2, "to return"). Wrong tone, audibly. And then this chain of reasoning, in real time:

1. I'd just trained r8 e1–e4 from r4 e15 weights. The S2 weights moved 0.2%.
2. The audio is still saying `tng5` instead of `tng2`.
3. The S2 vocoder is faithfully rendering whatever S1 hands it.
4. **The tones come from S1, not S2.**
5. All my S2 retrains since r4 have been chasing the wrong variable.

Once you've internalized two-stage TTS this is obvious in retrospect. The vocoder doesn't know what tone you wanted; it knows what semantic code the AR model picked. If the AR model picks the wrong code, the vocoder produces the wrong sound, faithfully.

I'd been training S2 for four months. I should have been training S1.

### Phase 7: the S1 fix

The S1 (GPT) had been trained on **citation POJ labels** for the entire project. Inference had been feeding it **sandhi-preprocessed POJ** for two months. Distribution mismatch. S1 was producing wrong tone tokens because at training time it had never seen the sandhi'd inputs that inference fed it.

Fix: retrain S1 from upstream `s1v3` base on **sandhi-aligned POJ labels**. Reuse the existing `tw_finetune_synthetic/6-name2semantic.tsv` (audio hasn't changed → semantic tokens haven't either) — only swap the text labels. 10 epochs.

Mid-training discovery: `~/tts/GPT-SoVITS/GPT_SoVITS/AR/modules/lr_schedulers.py` had a hardcoded line:

```python
self.lr = lr = self.end_lr = 0.002
```

…that overrode every yaml-specified LR. Every S1 run I'd done previously was effectively training at LR=0.002 regardless of what the config said. Patched it (`d9ae371`), added a `WarmupConstThenLinearLRSchedule`, kept backups as `*.bak.before-sched-fix`.

I ran a two-arm experiment with the now-actually-functional scheduler:

- **Arm A**: peak 0.001 (half) + cosine decay to 0.0002, 15 epochs
- **Arm B**: peak 0.002 (same as the old hardcode) + linear decay to 0.0005 starting epoch 5, 15 epochs

Arm A's embedding drift was much smaller (4.45 vs 7.83) — the model stayed closer to the base voice. Listened to both. Arm A e15 was the winner by ear.

But I also listened to e2 through e10 of the original (pre-LR-fix) training run on a 5-sentence eval. **e6 sounded best**; e10 had a `Lí`→`Lín` regression on sentence 01 (singular "you" became plural "you") — likely late-epoch overfit. Training loss/accuracy improved monotonically through e10, but the loss curve doesn't capture single-syllable lexical regressions. Ear-test trumps loss curves at the top of the quality curve.

This is the first lever, in months, that audibly moved the needle.

### Phase 8: the embedding transplant

There was one problem. Arm A e15 had degraded Mandarin — the TW-only training had pulled the 732 Mandarin embedding rows away from where the base model had them. The Mandarin output sounded like "Mandarin spoken with a Taiwanese accent". Listenable but not what I wanted.

Here's the trick that made the trilingual model work: **`symbols2_tw.py` is a strict prefix-extension of `symbols2.py`**. The first 732 rows are byte-identical to the upstream Mandarin vocab; the 301 new TW rows are appended at indices 732..1032. So the embedding table layout in the TW S1 is *exactly* the Mandarin layout in rows 0..731, plus new rows at the end.

Which means transplant is a clean two-table merge:

```python
# Pseudocode from ~/tts/_s1_trilingual/transplant.py
base_s1 = load('s1v3.ckpt')              # 732-vocab, pristine Mandarin
tw_s1   = load('arm_A_e15.ckpt')         # 1033-vocab, TW-trained, ZH degraded

# Copy rows 0..731 from base over the degraded rows in the TW ckpt
for tensor_name in EMBEDDING_TENSORS:    # text_embedding, output projection, etc.
    tw_s1.state[tensor_name][:732] = base_s1.state[tensor_name][:732]

save(tw_s1, 'arm_A_e15_trilingual.ckpt')
```

I listened to the result on the canonical 5-sentence TW eval. **Four out of five samples were byte-identical** to the un-transplanted arm_A e15 — TW rows untouched, so TW output unchanged. Mandarin recovered significantly. English still uses TW-flavored pronunciation because the base never had strong English. Net: production-ready **TW + ZH** in one checkpoint.

This is the ship. Production stack:

```
sandhi v1 preprocessor (TW only)
       │
       ▼
trilingual S1 (arm_A e15 + base rows 0..731 transplanted)
       │
       ▼
r4 e15 S2 (SoVITS v2ProTw)
       │
       ▼
32 kHz waveform
```

---

## Lessons learned

In rough order of importance:

**1. S1 ≠ S2 in importance.** For any tone, pronunciation, or word-choice issue, suspect S1 first. The AR model is the one picking *which* code to emit; the vocoder just renders. Months of S2 retrains taught me this the slow way. If you read nothing else in this post, read this.

**2. Label/audio mismatch is the silent killer.** Humans naturally sandhi when speaking. Citation-tone text labels paired with sandhi'd audio produce an ambiguous training distribution. Either preprocess your labels to match the audio (what I did) or preprocess your inference inputs to match the labels (also what I did, redundantly, until the S1 retrain). Doing neither produces models that work surprisingly well — and then fail in narrow, hard-to-debug ways.

**3. Two-stage with discrete tokens beats single-stage character-level for low-resource cross-lingual extension.** The F5-TTS-TW attempts (v3–v7) all hit the same wall: new vocab rows are orthogonal to the pretrained DiT's input manifold. Freeze DiT → orthogonal inputs project to zero. Unfreeze DiT → catastrophic forgetting on the original languages. GPT-SoVITS sidesteps this because S1 is small and quickly retrainable, and S2 consumes a token space S1 can extend without renormalizing the whole model.

**4. Upstream code may be broken.** Two examples from this project: (a) the LR scheduler hardcoded to 0.002, silently overriding every config; (b) the MPS `loss_kl.backward()` view-stride bug. Both took weeks to discover. Don't trust that an upstream training script works "the way the README says" without instrumenting it.

**5. ASR-based CER is misleading at the top of the quality curve.** Breeze-ASR-26 gave noisy CER deltas of 1–2 percentage points where humans couldn't reliably tell the audio apart. Worse, Breeze's training data is Taigi-aware (the headline 4.44% number is partly Mandarin translation-choice noise — 沒 vs 嗎, 去 vs 家 — not phonetic mishearing). Use ASR for *identifying garbage*. Use your ears for *separating good from great*.

**6. Embedding transplant is underused.** For cross-lingual restoration of a degraded base, weight surgery often beats retraining. The transplant only worked here because of the prefix-extension vocab design — a decision made for a different reason months earlier, which turned out to be the single most valuable architectural choice in the project.

**7. Listen to the model.** I almost shipped e10 instead of e6 of the new S1 because training loss kept improving. The ear caught a singular-to-plural regression on a single syllable that loss curves cannot see.

---

## A note on the architecture: why GPT-SoVITS won and F5-TTS lost (for me)

This deserves a section because it is the load-bearing architectural insight from the project.

**F5-TTS** is character-level, single-stage, flow-matching. The text encoder is a small ConvNeXt; the body is a DiT. Audio is denoised in one continuous flow conditioned on text embeddings. Beautiful design. The vocab is a flat list of characters (Han + ASCII + some specials).

**GPT-SoVITS** is two-stage. S1 is a tiny GPT that emits discrete tokens (RVQ codebook indices). S2 is a non-autoregressive vocoder that consumes tokens + speaker embedding. The text vocab is phoneme-level: each syllable is one atomic token.

For adding a new language with a small corpus, the GPT-SoVITS factorization is dramatically more forgiving:

- **Small S1, large S2.** S1 fine-tunes fast and is the only place new vocab rows have to "land". The big vocoder S2 stays frozen-ish during S1 retrains.
- **Discrete intermediate representation.** S1 emits codebook indices. S2 already speaks codebook-index. Adding new phoneme inputs to S1 doesn't require S2 to learn any new continuous directions.
- **Per-syllable atomic tokens.** One TW syllable is one row. No "decompose into letters and let the model figure out the phonology" — the phonology is baked into the tokenization.

F5-TTS, by contrast, fuses everything into one DiT that has to handle text encoding, phonology, prosody, and acoustics in one pass. New vocab rows must integrate cleanly into a continuous embedding space the DiT already routes specific directions for. Without that integration — and without massive retraining data to drive it — the new rows are *noise* to the rest of the network.

If your goal is low-resource cross-lingual extension, prefer the two-stage discrete-token architecture. If your goal is highest-quality monolingual single-language synthesis, F5-TTS is probably better. Different tools, different jobs.

---

## Sandhi: the linguistics that mattered

Brief context for non-TW readers: Taiwanese Hokkien is tonal. Each syllable has a citation tone (T1–T8, with T4 split by stop-coda). When syllables combine into phrases, non-final syllables undergo *tone sandhi* — their surface tone is determined by position, not by the citation tone the writing system records.

```
                     [phrase]
                   ┌─────────────┐
   Lí   tsia̍h-pá--bē?
   T2   T8h  T2 T7        ← citation tones (as written)
   T1   T3   T2 T7        ← surface tones (as spoken)
        ↑   ↑
        non-final → sandhi applies
```

Standard Taiwanese sandhi cycle (the one shipped in `sandhi_preprocessor.py` v1):

```
T1 → T7        (high level → mid level)
T2 → T3        (high falling → low falling)
T3 → T2        (low falling → high falling)
T4h → T2       (drop -h, add acute)
T4ptk → T8
T5 → T7        (rising → mid level, northern)
T7 → T3        (off by default; see below)
T8h → T3
T8ptk → T4
```

The preprocessor walks the input, identifies word and phrase boundaries (whitespace, `--` enclitic, punctuation), and rewrites each non-final syllable's tone. The final syllable in each phrase keeps its citation tone.

**Which rules were load-bearing.** I ablated all 13 flags on the canonical 5-sentence eval (results in `~/tts/_eval_methodology/`). The most important findings:

- **`phrase_boundary`** is load-bearing. Off → catastrophic 18.41% CER. The model has no way to recover phrase structure if you sandhi across phrase boundaries.
- **`citation_t3_remap=True`** was a long-running regression (+4.44pp CER vs the canonical baseline). Now defaults to `False`.
- **`t7_to_t3=True`** hurts long-content quality (POJ-CER 19.48% → 15.43% when turned off on the 13-sentence test). Now defaults to `False`. The 5-sentence test is byte-identical either way — narrow eval sets miss real regressions.
- **No combination of flags beats the v1 baseline** on the canonical eval. v1 is at a local optimum.

The full enabled defaults (which reproduce 4.44% CER byte-exactly):

```python
apply_sandhi(poj,
             t2_target=3, t5_target=7,
             citation_t3_remap=False,
             t7_to_t3=False)
```

---

## Current state and honest limitations

What works:

- TW (POJ) synthesis on short-to-medium content — single voice, my voice. Subjectively ~80/100 fluency, ~75/100 pronunciation. Sample quality: see `tw_samples/demo_01_li_tsiah_pa_be.mp3` through `demo_05_toh_sia_li.mp3`.
- Mandarin synthesis after the embedding transplant. Quality drop vs. a dedicated Mandarin model, but usable.

What doesn't:

- **Long sentences (>60 syllables)** drift. S1 occasionally collapses to silence or repeats. The inference pipeline splits at punctuation (`tts_long.py`) which mitigates but doesn't eliminate. Real long-content POJ-CER is **19.5%**, not the 4.44% headline.
- **English** is weak. The base `s1v3` never had real English. The trilingual S1 keeps the token slots out of completeness, not capability.
- **Code-switching** within one utterance is not supported. Use `{tw:...}` / `{zh:...}` markup to switch language per segment.
- **Single training speaker** at inference time. The TW corpus is multi-speaker; the reference voice cloning is single-ref-per-call.

Why I think the ceiling is structural for now:

The 25-minute user corpus + 15.7k multi-speaker MoE corpus is the data limit. Adding more of my own voice would probably push fluency/pronunciation toward 88/85. Below ~15 hours of single-speaker data, the model has to rely on the multi-speaker base for prosody, and the prosody never quite lands.

---

## What's next

In rough priority order:

1. **More user recordings.** Push toward 50–60 minutes of my own voice. Target 88/85.
2. **EN via language router.** Pipeline-split: route ZH-script segments to a real Mandarin model, EN-Latin segments to a real English model, POJ to this model. Don't try to make one model do all three.
3. **MLX S1 port** for faster inference. S2 is already 3.1× faster; S1 is now the slow path.
4. **Han-character input** alongside POJ. External Han-to-POJ converter (MoE dict is one option).
5. **Better long-content stability.** The S1 collapse-on-long-sequences failure mode is the main quality cliff.

I'd happily take community help on any of these. The repo is open.

---

## Resources

- GitHub: <https://github.com/KaedeTai/GPT-SoVITS>
- HuggingFace weights + demos: <https://huggingface.co/KaedeTai/gpt-sovits-tw>
- Full docs: [`TAIWANESE.md`](https://github.com/KaedeTai/GPT-SoVITS/blob/main/TAIWANESE.md) (English) / [`TAIWANESE.zh-tw.md`](https://github.com/KaedeTai/GPT-SoVITS/blob/main/TAIWANESE.zh-tw.md) (Traditional Chinese)
- Audio demos:
  - `tw_samples/demo_01_li_tsiah_pa_be.mp3` — *Lí tsia̍h-pá--bē?* (你吃飽了沒)
  - `tw_samples/demo_02_kin_a_jit_thinn_khi.mp3` — *Kin-á-ji̍t thinn-khì tsiok hó.* (今天天氣很好)
  - `tw_samples/demo_03_gua_beh_tng_khi_ah.mp3` — *Guá beh tńg-khì--ah.* (我要回家了)
  - `tw_samples/demo_04_li_khi_to_ui.mp3` — *Lí khì tó-uī?* (你去哪裡)
  - `tw_samples/demo_05_toh_sia_li.mp3` — *To̍h-siā lí.* (謝謝你)
- Related: [`KaedeTai/sovits-mlx`](https://github.com/KaedeTai/sovits-mlx) — MLX inference port (3.1× faster decode on Apple Silicon).

---

## Credits

- **Upstream**: [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) by RVC-Boss and contributors. License: MIT.
- **MoE Tâi-uân-gí 教育部臺灣閩南語常用詞辭典** — most of the TW training audio.
- **Common Voice `nan-tw`** (Mozilla, contributors).
- **BreezeASR-26** (MediaTek) and **linshoufan/whisper-small-nan-tw-pinyin** — TW ASR for ablation evaluation.
- The Taiwanese voice-cloning community for prior experiments and encouragement.

If you're building TTS for a low-resource tonal language and any of this saved you a month of dead-ends, that's the whole point of writing it down. Issues and questions: GitHub.
