# -*- coding: utf-8 -*-
"""
POJ (Pe̍h-ōe-jī) tone-sandhi preprocessor for Taiwanese — flag-driven.

Top-level entry:

    apply_sandhi(poj_text, *,
                 # tone targets — standard TW connected-speech sandhi
                 t2_target: int = 1,
                 t5_target: int = 7,
                 # per-rule toggles (default = "v1" 4.44% config: every
                 # linguistic rule ON, calibration remap OFF)
                 t1_to_t7: bool = True,
                 t2_to_target: bool = True,
                 t3_to_t2: bool = True,
                 t4h_to_t2: bool = True,
                 t4ptk_to_t8: bool = True,
                 t5_to_target: bool = True,
                 t7_to_t3: bool = True,  # see HISTORY NOTE 2 below
                 t8h_to_t3: bool = True,
                 t8ptk_to_t4: bool = True,
                 chit_lexical_t3: bool = True,
                 phrase_boundary: bool = True,
                 enclitic_handling: bool = True,
                 # model-calibration / unsafe options
                 citation_t3_remap: bool = False,
                 citation_t3_to: int = 5,
                 sandhi_after_double_dash: bool = False,
                 ) -> str

The default flag set is standard Taiwanese connected-speech sandhi:

    apply_sandhi(poj, t2_target=1, t5_target=7,
                 citation_t3_remap=False, sandhi_after_double_dash=False)

HISTORY NOTE: the r4 model has been retired.  Earlier configs used
t2_target=3 (an r4-model quirk where T2->T3 trained better than the
standard T2->T1) — that variant is gone.  T2->T1 is the canonical
TW sandhi rule and is now the only supported default.

HISTORY NOTE: Until 2026-05-22, citation_t3_remap defaulted to True in
this file, which is the "v2" calibration that regressed at r4 e17.  Any
caller of `apply_sandhi(poj)` (no explicit kwargs) was therefore silently
running v2-regression mode.  This default has been corrected to False;
callers that explicitly want the calibration remap must pass
`citation_t3_remap=True`.

HISTORY NOTE 6 (2026-12-18): **v12** — semantic grouping fixes from the
v11 audio audit.  Lean-forward words join the next word (著愛, 若, 哪,
先, 家己, 遮爾/遐爾, 毋但, 所以, 親像, 顛倒, 專門, 見若, 這號/彼號, 查某,
幾若, 一千 …); numerals pull a following `ê` 个; RIGHT_ANCHORS close the
group (了, 話, 遐, 遮).  Versus v11: 1,163 syllables change and the audio
prefers v12 in 76% of the comparable ones (classifier trained on v11
labels, so this is conservative).  Label audit: under-sandhi 25% -> 22%,
over-sandhi 10.6% -> 10.2%.  Canonical 5 output is byte-identical.

HISTORY NOTE 5 (2026-12-18): **v11** — verbs (719 words in
sandhi_verbs_v11.tsv) join the next word, including a following BREAK
particle (khǹg tī → khńg-tì, kiânn kàu → kiānn-káu).  POS from Qwen4 in
context, each word kept only where the recordings sandhi it.  Versus v10:
1,695 syllables change, 87.3% match the audio (in-sample: the list was
selected with the same audio, so this is an upper bound).  Canonical 5
output is byte-identical.

HISTORY NOTE 4 (2026-12-18): **v10**, audio-verified against the 15,849
MoE example-sentence recordings (~/tts/qwen3tts_tw/break_rule_audit.py,
sandhi_version_eval.py) and confirmed by ear.  40% of v9's word-final
"no sandhi here" decisions were sandhi'd in the recordings.  v10 adds
FORWARD_JOIN_COMPOUNDS (function compounds such as m̄-thang, ē-sái,
í-king, ū-kàu that now join the next word despite their hyphen),
ADVERB_HEADS (jú, kín, iáu, kiàn) and `lâng` 人 as pronoun-like.
2,623 syllables of the corpus change; the audio prefers the v10 tone in
82.5% of them.  Canonical 5 output is byte-identical.

HISTORY NOTE 3 (2026-06-14): the production stack now ships on **sandhi
v9** (this file).  v9 is a structural upgrade over v8.9 — instead of the
previous "add another token to the set" iterations, v9 adds a *rule* to
the break-decision logic:

  v9 mutual-BB chain-through (2026-06-14): when the current chain tail
  segment is itself in BREAK_BEFORE_UNLESS_PRONOUN and the next token's
  first segment is also in that set, the two BB tokens form a tight
  verb-verb / modal-verb prosodic unit and the chain does NOT break.
  Single-step (mirrors NEGATION_HEADS): as soon as the chain has a
  hyphen, the exception stops firing.
    Canonical motivating case: `Thiaⁿ kóng chin-cheng-chhái.` 聽說真精彩
    -> `Thiānn-kong-tsīn-tsīng-tshái.` (full 5-syllable chain).
    Also `A-má ē khì.` -> `Ā-má è-khì.` (modal-verb chain after content NP
    finally matches its long-standing docstring spec); `Sin-bûn teh pò.`
    -> `Sīn-bûn té-pò.` (replaces the v8.4 deliberate 3-group split).
  v9 also adds `thiaⁿ / thiann` (sensory verb 聽) to
  BREAK_BEFORE_UNLESS_PRONOUN so the mutual-BB rule fires for it.

Carried forward from v8.x and still in effect: BREAK_BEFORE_UNLESS_PRONOUN
base set (`khoàⁿ / khuànn / lâi / kiám / koh / teh / leh / tī / ùi /
tsiânn / kóng / kòe / siūⁿ / siūnn / oāⁿ / uānn / thiaⁿ / thiann …`);
v8.10 `kám` in PRONOUNS (question particle forward-chain); v8.8
pronoun-tail propagation; v8.4 hyphen-no-forward-chain; v8.3
NEGATION_HEADS single-step; v8 manual `|` hard break.

Production S1 is `_s1_r19/logs/ckpt_half/s1_r19_e1_e5-e5.ckpt`.
Production S2 is `_s2_v8_9_dereverb_ft_v3/logs/s2_G_8.pth` (was earlier
`_s2_v8_9/logs/s2_full_5.pth`, switched 2026-06-14).
Vocab is 1034 with `--` enclitic at idx 1033.  All TW ASR (eval / watcher /
record verify) is MediaTek-Research/Breeze-ASR-26; whisper-zh has been
retired from the TW pipeline (it hallucinated Mandarin against TW audio
and was misclassifying good takes as collapsed).

HISTORY NOTE 2: 2026-05-23, t7_to_t3 default flipped from True to False.
The long-sentence ablation in ~/tts/_long_sandhi_ablation/REPORT.md showed
that T7->T3 sandhi on non-final T7 syllables hurt r4 e15 quality on long
content (POJ-CER 19.48% -> 15.43% on the 13-sentence audio-pass overlap;
two previously collapsed sentences become real speech).  The canonical
5-sentence test set is byte-identical before/after the flip because no
non-final T7 appears.  Callers wanting the (worse) old behavior must pass
`t7_to_t3=True` explicitly.

Tone cycle (Taiwanese standard, with model-aware overrides):
    T1 -> T7
    T2 -> t2_target  (standard TW T2->T1; default 1)
    T3 -> T2
    T4 (-h ending)   -> T2 (drop h, add acute on vowel)
    T4 (-p/-t/-k)    -> T8 (add vertical-line diacritic)
    T5 -> t5_target  (northern Taiwan = 7, southern = 3; default 7)
    T7 -> T3
    T8 (-h ending)   -> T3 (drop h, add grave on vowel)
    T8 (-p/-t/-k)    -> T4 (remove vertical line)
    T9 -> unchanged

Each per-rule flag, when False, skips the listed transformation for
that input tone (the syllable is left at its citation tone).  Flags can
be combined freely; ablation is the point.

phrase_boundary=True (default): the LAST syllable of every
whitespace-delimited word is kept at citation tone; only non-last
syllables sandhi.  False: every syllable sandhis, including the
right-most one in each word.

enclitic_handling=True (default): "--" splits a word into head + tails;
the syllable right before "--" keeps citation tone (via the
phrase-boundary rule on the head segment) and the tails are left at
citation tone (i.e. neutral-tone enclitic).  False: "--" is treated as
an ordinary "-" and the whole word is processed as one segment.

citation_t3_remap=False (default): no calibration remap.  True: at the
citation (last) position, a T3 syllable is rewritten with mark
`citation_t3_to` (default 5, circumflex) to coax the audio model into
producing a low-dipping tone rather than the high-falling tone it emits
for a raw T3 input.

sandhi_after_double_dash=False (default): tails are left at citation.
True: sandhi runs after each "--" too (some conventions).
"""

import re
import unicodedata
from dataclasses import dataclass

# POJ→Tâi-lô orthography normalizer.  Inserted at the public entry point
# (apply_sandhi) so every caller — inference drivers, training-prep g2p,
# the sandhi UI — accepts BOTH POJ and Tâi-lô input transparently and
# always operates on Tâi-lô internally.  The normalizer is idempotent
# (Tâi-lô input passes through byte-for-byte unchanged).  See
# /Users/kaede/tts/GPT-SoVITS/poj_to_tailo.py for the mapping table.
from poj_to_tailo import normalize as _poj_to_tailo

# Combining marks
T_ACUTE = '́'           # T2 (high falling, in standard descriptions)
T_GRAVE = '̀'           # T3 (low falling)
T_CIRCUM = '̂'          # T5 (rising)
T_MACRON = '̄'          # T7 (mid level)
T_VLINE = '̍'           # T8 (entering, high)
T_DBL_ACUTE = '̋'       # T9 (rare)

TONE_MARK = {1: '', 2: T_ACUTE, 3: T_GRAVE, 5: T_CIRCUM,
             7: T_MACRON, 8: T_VLINE, 9: T_DBL_ACUTE}
MARK_TONE = {m: t for t, m in TONE_MARK.items() if m}

STOP_CODAS = ('p', 't', 'k', 'h')
VOWELS = set('aeiou')

# Lexical exception set for T8 syllables whose orthographic -p/-t/-k coda
# is colloquially realized as a glottal stop, so they sandhi like T8h -> T3
# (rather than T8ptk -> T4).  Keys are the toneless lowercase base form.
# Examples:
#   chi̍t (一)  base='chit'  -> sandhi target T3, output `chìt` (not bare `chit`,
#                              which collides with T1 `chit` 「這」).
# Add more entries here as edge cases surface.
T8_LEXICAL_T3 = {'chit', 'tsit', 'chiok', 'tsiok'}  # POJ chit/chiok + Tâi-lô tsit/tsiok (extended 2026-06-01 for r5)


# Lexical set: compound verbs (verb + directional complement) whose
# FIRST syllable preserves citation tone when followed by an enclitic
# `--`-tail.  Without this, the regular sandhi rule would lower the
# verb's first syllable (e.g. tńg T2 -> T1, the default), but
# native speakers treat these as fixed units where the verb stem keeps
# its citation tone before a -- enclitic.
#
# When apply_sandhi sees a word `<head>--<tail...>` whose `head` part
# (the literal hyphen-joined string) is in this set, the entire head
# is returned unchanged (no internal sandhi).  Other --bearing words
# fall back to the regular "head-last-syl-keeps-citation" rule.
#
# POJ entries first; Tâi-lô entries appended.  Remove unused ones
# after empirical review.
LEXICAL_NO_INTERNAL_SANDHI = {
    # POJ
    'tńg-khì', 'tńg-lâi',
    'lâi-khì', 'lâi-lâi',
    'chhut-lâi', 'chhut-khì',
    'ji̍p-lâi', 'ji̍p-khì',
    'chiūⁿ-lâi', 'chiūⁿ-khì',
    'lo̍h-lâi', 'lo̍h-khì',
    # Tâi-lô (ts- for ch-, -nn for -ⁿ)
    'tńg-khì', 'tńg-lâi',           # same as POJ (no ch- in stems)
    'tshut-lâi', 'tshut-khì',
    'ji̍p-lâi', 'ji̍p-khì',
    'tsiūnn-lâi', 'tsiūnn-khì',
    'lo̍h-lâi', 'lo̍h-khì',
}


def _has_han_char(token: str) -> bool:
    """True if `token` contains any character in the CJK Unified Ideographs
    blocks (BMP + Ext A + Ext B + Ext C).  Used to skip sandhi on tokens
    that mix POJ Latin with Han characters — without this guard, the
    tone-mark placement logic falls through to index 0 on Han syllables
    and produces corrupt output like `設` -> `設̄`."""
    for c in token:
        cp = ord(c)
        if 0x4E00 <= cp <= 0x9FFF:
            return True
        if 0x3400 <= cp <= 0x4DBF:
            return True
        if 0x20000 <= cp <= 0x2A6DF:
            return True
        if 0x2A700 <= cp <= 0x2B73F:
            return True
    return False

# Splits text into phrases at these punctuation marks. Each phrase is
# processed independently (last syllable of a phrase keeps citation).
PHRASE_PUNCT = '.,?!;:。，？！；：'
PHRASE_SPLIT_RE = re.compile(f'([{re.escape(PHRASE_PUNCT)}]+)')


# Auto-join — fuse adjacent tokens that should be read as one prosodic
# unit in spoken Taiwanese.
#
# Linguistic motivation: in Taiwanese, short content tokens inside a
# phrase are produced as one prosodic group, not as standalone
# citation-tone syllables.  `Lí hó.` → `Lí-hó.` (Li-hó); `Lí khì
# tó-uī?` → `Lí-khì-tó-uī?` (Li-khí-to-uī); pronouns even chain
# through objects: `Goá ài lí ê ma-ma.` → `Goá-ài-lí-ê-ma-ma.`.
# Without the join the sandhi engine would treat each space-separated
# token as its own phrase and leave them at citation tone, producing
# a robotic syllabic reading.
#
# Rule (v4, 2026-06-06):
#   * Within a phrase (split on punctuation), a token is a join head if
#     its last hyphen-segment is a single POJ/Tâi-lô syllable (i.e. it
#     contains no `-`) AND that syllable is not in
#     PROCLITIC_STAYS_ALONE (the preposition exception set).
#   * A head joins to the next non-punctuation token by replacing the
#     whitespace between them with `-`.
#   * Iterate to fixed point so chains fire: `Lí khì tó-uī?` →
#     `Lí-khì tó-uī?` (Lí joins khì) → `Lí-khì-tó-uī?` (Lí-khì's tail
#     khì is still a single syllable, joins tó-uī).
#
# **No exceptions** — empty in v5.  Earlier versions reserved a set
# of monosyllabic prepositions (Kā, Hō͘, Tuì, Kah, Kap) that we
# thought stayed at citation tone before their object.  Per-prep
# review with the user (2026-06-06) confirmed that they DO sandhi
# when something follows them in the same phrase (Kā→Kà, Hō͘→Hòo,
# Tuì→Tuí, kah→ká, kap→ka̍p).  The set is kept as a hook for any
# future genuine exception but is empty by default.
PROCLITIC_STAYS_ALONE = frozenset()


# Particles that start a new prosodic group, breaking forward-join from
# the preceding token, UNLESS the preceding token's tail is a pronoun.
# Linguistic basis (user observation 2026-06-09):
#   - 「現代的車站都很大」 → 現代 / 的車站 / 都很大  (common noun + ê breaks)
#   - 「台中到桃園差不多」  → 台中 / 到桃園        (already handled by proper-noun guard)
#   - 「差不多到三點鐘」    → 差不多 / 到三點鐘     (common phrase + kàu breaks)
#   - 「我的車很好」        → 我的車 / 很好         (pronoun + ê chains through)
#   - 「你好」             → Li-hó                 (pronoun chains)
BREAK_BEFORE_UNLESS_PRONOUN = frozenset({
    'ê',                # 的 — possessive / relativiser
    'kàu',              # 到 — to/until
    'tuì', 'tùi',       # 對 / 從 — towards / from
    'sī', 'sì',         # 是 — is/am/are
    # v7.1 (2026-06-09): expanded after user listed 去/都/也/就/或/和.
    'khì',              # 去 — go
    'lóng', 'to',       # 都 — all/even
    'liān',             # 連 — even (連…都… construction); v8.4 add
                        # — semantic class matches lóng/to: "even X"
                        # introduces an emphatic-VP that follows an
                        # NP, so an NP subject before liān is a
                        # prosodic boundary.  POJ/Tâi-lô coincide.
                        # Example: `Lāu-pē liān thâu-khak to bô gia̍h.`
                        # → `Lāu-pē / liān-thâu-khak / to-bô-gia̍h`.
    'mā',               # 也 — also
    'tō', 'chiū',       # 就 — then/just
    'a̍h', 'iah',        # 或 / 或是 — or
    'kah', 'kap',       # 和 / 佮 — and/with (still chains through pronouns;
                        #    common-noun + 和 now breaks, e.g. 台中和台北)
    # v7.2 (2026-06-09): degree adverbs.  These start the predicate VP,
    # so an NP-tail before them is a prosodic boundary
    # (`Goá ê chhia chin hó` → `Goá-ê-chhia chin-hó` = 我的車 / 很好).
    'chin', 'tsin',     # 真 / 很
    'chiok', 'tsiok',   # 足 — TW intensifier
    'kài',              # 極 — extremely
    'siōng',            # 尚/上 — most (TW superlative). v9.2 (2026-06-20):
                        # user-reported `goá siōng ài` should chain
                        # `gua-siong-ài` (pronoun chains through degree
                        # adverb to verb), not break before ài.
    # v7.3 (2026-06-09): modal / auxiliary / negation.  Like degree
    # adverbs, these start the predicate VP, so a content-NP before
    # them is a prosodic boundary; but a pronoun-only subject chains
    # through (via _all_segs_are_pronouns_or_particles).
    #   `Goá ē khì` → `Goá-ē-khì`  (pronoun chains through)
    #   `A-má ē khì` → `A-má ē-khì` (content NP breaks before ē)
    #   `Goá m̄ káⁿ kóng` → `Goá-m̄-kánn-kóng`
    #   `A-pa m̄ káⁿ kóng` → `A-pa m̄-kánn-kóng`
    'ē',                # 會 — will / can
    'bē',               # 袂 — will not / cannot
    'beh',              # 欲 — want / about-to
    'ài',               # 愛 — must / love
    'tio̍h',             # 著 — should / get
    'thang',            # 通 — may / can
    'kánn', 'káⁿ',      # 敢 — dare
    'm̄',                # 毋 — not
    'mài',              # 莫 — don't
    'bô',               # 無 — no / not (existential)
    # v7.4 (2026-06-10): locative prepositions.  Same syntactic class
    # as `tuì`/`kàu` (already in set): they introduce a PP that
    # follows the subject NP, so a content-noun subject before them
    # is a prosodic boundary; a pronoun-only subject still chains.
    #   `Goá tī Tâi-pak`         → `Goá-tī-Tâi-pak`     (pronoun chains)
    #   `Pîng-iú tī Tâi-pak`     → `Pîng-iú tī-Tâi-pak` (NP breaks)
    #   `Goá tsi̍t-ê pîng-iú tī …` → `… pîng-iú tī-…`    (user's bug)
    # `ùi` is the starting-point locative ("from"), same class as
    # `tuì` 從; included for parallelism.
    'tī', 'tì',         # 在 — locative "at/in"
    'ùi', 'uì',         # 對/從 — locative "from" (variant of tuì)
    # v7.4 (2026-06-10, addendum): degree adverb `tsiânn` 誠 (= 很).
    # Syntactically identical to chin/tsiok/kài above (v7.2): starts
    # the predicate VP, so a content-NP subject before it breaks.
    #   `I tsiânn hó`            → `I-tsiânn-hó`         (pronoun chains)
    #   `Sann tsiânn kuì`        → `Sann tsiânn-kuì`     (NP breaks)
    #   `Tsi̍t-niá sann tsiânn kuì` → `Tsit-niá sann tsiânn-kuì`
    'tsiânn', 'chiâⁿ',  # 誠 — very (TW degree adverb)
    # v8.1 (2026-06-10): `lâi` 來 — directional verb with special
    # prosody.  After a content NP it starts a new prosodic group
    # (`Pîng-iú lâi` 朋友來 → break before lâi); after a pronoun
    # chain it still chains through (`Goá lâi` → Gua-lâi).  POJ and
    # Tâi-lô spellings coincide.
    'lâi',
    # v8.2 (2026-06-10): three more pre-VP particles, same prosody
    # as `lâi` above — break after a content NP, chain after a
    # pronoun.
    #   `kiám` 減 — adverb "less / diminish" (POJ/Tâi-lô coincide).
    #     `I kiám.` → `Ī-kiám.` (pronoun chains);
    #     `Tāng kiám khinn.` → `Tāng kiám-khinn.` (NP breaks).
    #   `koh` 閣/再 — "again / further" (POJ/Tâi-lô coincide).
    #     `Goá koh kóng.` → `Gua-koh-kóng.` (pronoun chains);
    #     `Mài koh kóng.` → `Mài koh-kóng.` (non-pronoun mài breaks).
    #   `teh` / `leh` 在 — progressive aspect marker; `leh` is the
    #     common spoken variant of `teh`.
    #     `Lí teh chhòng siáⁿ!` → `Li-té-tshóng-siánn!` (pronoun;
    #       full chain.  Output is Tâi-lô — POJ `chh` → `tsh`,
    #       POJ `ⁿ` → `nn`.  teh is T4-h → drops h and goes to T2
    #       acute → `té`.  siánn final, keeps citation T2.)
    #     `Sin-bûn teh pò.` → `Sīn-bûn teh pò.` (3 groups under
    #       v8.4: both `teh` and `pò` are standalone BREAK
    #       monosyllables, neither chains.  Earlier v8.2 claimed
    #       `Sin-bûn teh-pò.` (teh joins pò) but that prediction was
    #       never actually emitted by the code; the v8.4 single-pass
    #       implementation makes the observed behavior canonical.)
    'kiám',
    'koh',
    'teh', 'leh',
    # v8.3 (2026-06-10): `kóng` 講 — verb "say/speak".  After a content
    # NP it starts a new prosodic group (`Sin-bûn kóng …` 新聞講 → break
    # before kóng); after a pronoun chain it still chains (`Lí kóng siáⁿ`
    # → Lí-kóng-siáⁿ).  After a *direct* negation (Mài kóng, M̄ kóng)
    # it also chains, via the NEGATION_HEADS exception below (Mài kóng
    # che → Mài-kóng-che; but Mài-koh kóng → Mài-koh / kóng — the
    # negation-root exception only fires for the first particle after
    # the negation, not transitively).
    'kóng',
    # v9 (2026-06-14): `thiaⁿ` 聽 — sensory/cognitive verb that opens a
    # complement clause (`Thiaⁿ kóng …` evidential 聽說).  After a content NP
    # it starts a new prosodic group; chains forward only via the mutual-BB
    # rule (introduced together below) when the preceding chain tail is
    # itself in this set.
    'thiaⁿ', 'thiann',
    # v8.3 (2026-06-10): `khui` 開 — verb "open".  Same VP-head prosody
    # as `kóng`: content NP + khui breaks (`Sin-bûn khui kong-si` →
    # `Sin-bûn khui-kong-si`); pronoun chain continues (`Lí khui mn̂g` →
    # `Lí-khui-mn̂g`); direct negation chains (`Mài khui mn̂g` →
    # `Mài-khui-mn̂g`); chained negation breaks (`Mài koh khui mn̂g` →
    # `Mài-koh / khui-mn̂g`).  POJ/Tâi-lô spellings coincide.
    'khui',
    # v8.3 (2026-06-10): `pò` 報 — verb "report / announce".  Same
    # VP-head prosody as `kóng` / `khui`: content NP + pò breaks
    # (`Sin-bûn pò …` 新聞報 → `Sin-bûn pò-…`); pronoun chain continues
    # (`Lí pò goá` → `Lí-pò-goá`); direct negation chains
    # (`Mài pò i` → `Mài-pò-i`).  POJ/Tâi-lô spellings coincide.
    'pò',
    # v8.4 (2026-06-10): `hioh` 歇 — verb "rest / stay (overnight)".
    # Same VP-head prosody as `kóng` / `khui` / `pò`: content NP + hioh
    # breaks (`Goán tī hia pài-gō͘ hioh chi̍t-ji̍t` → `… pài-gō͘ / hioh
    # chi̍t-ji̍t`); pronoun chain still chains through; direct negation
    # chains (`Bô hioh.` → `Bô-hioh.`).  POJ/Tâi-lô spellings coincide.
    'hioh',
    # v8.5 (2026-06-10): `kòe` 過 — verb "pass / cross / spend (time)".
    # Same VP-head prosody as `kóng` / `khui` / `pò` / `hioh`: content
    # NP + kòe breaks (`Chiaⁿ-goe̍h chhoe-it kòe sin-nî.` → break before
    # kòe); pronoun chain continues (`Lí kòe lâi.` → pronoun chains);
    # direct negation chains.  POJ/Tâi-lô spellings coincide.
    'kòe',
    # v8.6 (2026-06-10): `siūⁿ` 想 — verb "think / want".  Same VP-head
    # prosody as `kóng` / `khui` / `pò` / `hioh` / `kòe`: content NP +
    # siūⁿ breaks (`Tâi-gí siūⁿ-hoat hó.` → siūⁿ-hoat is a compound
    # noun, NP break stays where it was); pronoun chain continues
    # (`Goá siūⁿ beh khì.` → pronoun chains; `I siūⁿ chia̍h pn̄g.` →
    # pronoun chains); direct negation chains.  POJ `siūⁿ` and Tâi-lô
    # `siūnn` differ (ⁿ → nn), so both forms are listed (set is not
    # normalized at construction; sibling 'chin'/'tsin' follow the
    # same dual-form pattern).
    'siūⁿ', 'siūnn',
    # v8.7 (2026-06-10): `oāⁿ` 換 — verb "change / exchange / swap".
    # Same VP-head prosody as `kóng` / `khui` / `pò` / `hioh` / `kòe` /
    # `siūⁿ`: content NP + oāⁿ breaks; pronoun chain continues
    # (`Lí oāⁿ saⁿ.` → pronoun chains; `Goá seng oāⁿ saⁿ.` → pronoun
    # chains through seng).  Direct negation chains.  POJ `oāⁿ` and
    # Tâi-lô `uānn` differ (initial o/u + ⁿ → nn), so both forms are
    # listed (sibling 'siūⁿ'/'siūnn' follow the same dual-form pattern).
    'oāⁿ', 'uānn',
    # v8.9 (2026-06-11): `khoàⁿ` 看 — verb "see / watch / look".
    # Same VP-head prosody as `kóng` / `khui` / `pò` / `hioh` / `kòe` /
    # `siūⁿ` / `oāⁿ`: content NP + khoàⁿ breaks; pronoun chain continues
    # (`Lí khoàⁿ siáⁿ.` → pronoun chains).  Direct negation chains.
    # POJ `khoàⁿ` and Tâi-lô `khuànn` differ (oa → ua, ⁿ → nn), so both
    # forms are listed (sibling 'siūⁿ'/'siūnn' and 'oāⁿ'/'uānn' follow
    # the same dual-form pattern).
    'khoàⁿ', 'khuànn',
})

# History:
#   2026-06-06 v1: only sentence-initial subject pronouns joined.
#   2026-06-06 v2 (REVERTED): extended to prepositions + iterated.
#                  Wrong — at the time we thought Kā/Hō͘ stayed at
#                  citation in spoken TW, but that turned out to be
#                  a false generalisation from sentence-final position.
#   2026-06-06 v3: all pronouns (subj OR obj) join next bare content
#                  token; preps stay alone.  Iteration kept.
#   2026-06-06 v4: generalised — any tail single-syllable token
#                  (other than PROCLITIC_STAYS_ALONE) acts as a join
#                  head.  Catches monosyllabic V/aux/particles (khì,
#                  beh, ài, kám, mā, ē, …) that previously broke
#                  chains.  Detected user bug: `Lí khì tó-uī?` should
#                  be `Lí-khì-tó-uī?`, was emitted as `Lí-khì tó-uī?`
#                  under v3.
#   2026-06-06 v5: PROCLITIC_STAYS_ALONE emptied — preps also
#                  chain.  Result: within a phrase, ANY bare single-
#                  syllable token joins forward.  Final formulation:
#                  "one prosodic unit per clause".
#                  Examples: `Kā goá kóng.` → `Kà-gua-kóng.`,
#                  `Hō͘ lí khoàⁿ.` → `Hòo-li-khuànn.`,
#                  `Goá kā lí kóng.` → `Gua-kà-li-kóng.`.
#   2026-06-09 v6/v7: proper-noun guard, BREAK_BEFORE_UNLESS_PRONOUN
#                  particle set (ê/kàu/tuì/sī/khì/lóng/tō/…),
#                  pronoun-rooted all-light chain-through, content-
#                  NP-before-particle break, BREAK_AFTER_ENCLITIC
#                  (`--` marks end-of-prosodic-unit).
#   2026-06-10 v8 / v8.1 / v8.2 / v8.3: manual-break marker `|`,
#                  more pre-VP particles (lâi / kiám / koh / teh /
#                  leh), VP-head verbs (kóng / khui / pò) added to
#                  BREAK; NEGATION_HEADS (mài / m̄ / bô / bē / bōe)
#                  introduced as a 1-step chain-through exception
#                  parallel to the pronoun-rooted exception.
#   2026-06-10 v8.4 (CURRENT): single LEFT-TO-RIGHT pass with chain-
#                  state accumulation (replaces iterate-to-fixed-
#                  point).  BREAK_BEFORE_UNLESS_PRONOUN fires only
#                  when the next token is a STANDALONE monosyllable
#                  — compounds whose first morpheme happens to spell
#                  a BREAK particle (`khì-hun` 氣氛, `pò-kò` 報告,
#                  `kóng-pò` 廣播, `lâi-goân` 來源, `bô-tāi` 無代,
#                  `khui-mn̂g` 開門 …) NO LONGER trip a false break.
#                  Also added `ê` to NEGATION_HEADS so a bare
#                  standalone `ê` (after a content-NP break) can
#                  pull one following standalone BREAK particle
#                  into its prosodic group.  Canonical v8.4 cases:
#                    `Kì-chiá-hōe ê khì-hun chin bái.` →
#                      `Kì-tsiá-hūe / ê-khì-hun / tsin-bái`
#                    `Sin-bûn ê khì kóng.` →
#                      `Sin-bûn / ê-khì / kóng`
#                    `Lí teh chhòng siáⁿ!` →
#                      `Lí-teh-tshòng-siánn!` (4-tok pronoun chain)
#                    `Goá bô-tāi.` →
#                      `Guá-bô-tāi` (compound bô-tāi joins pronoun)

# Legacy aliases — older tests / docs may still import these names.
# Despite the historical name, PRONOUNS is the "always forward-chain head"
# set: tokens that never terminate a sandhi chain and let the next token
# (even a BREAK_BEFORE_UNLESS_PRONOUN particle) chain forward. v8.10
# (2026-06-14) adds 'kám' — strictly a question particle, not a pronoun,
# but prosodically behaves the same: 'kám ē tòng' should chain forward as
# kam-ē-tòng (受得了嗎) rather than break at 'kám'.
PRONOUNS = frozenset({
    'lí', 'goá', 'guá', 'i',
    'lín', 'goán', 'guán', 'lán', 'in',
    'kám',  # v8.10 — question particle, forward-chain like pronouns
    # v10 (2026-12-18): generic 人 'people / others' behaves like a pronoun
    # prosodically (`Lâng kóng …` 人講 → Lāng-kóng…), confirmed by ear.
    # (v12 tried limiting it to group-initial lâng; the audio preferred
    # the v10 behaviour in 69% of the changed cases, so it was reverted.)
    'lâng',
})
GENERIC_PERSON = None
SUBJECT_PRONOUNS = PRONOUNS
PREPOSITIONS = PROCLITIC_STAYS_ALONE  # back-compat alias

# v8.3 (2026-06-10): negation words that act as a chain-through root
# for ONE following BREAK_BEFORE_UNLESS_PRONOUN particle, similar to
# (but stricter than) the pronoun chain-through rule.  Spoken TW
# treats `negation + immediately-following particle` as a tight
# prosodic unit (Mài + koh → Mài-koh; Mài + kóng → Mài-kóng); but
# unlike pronoun chains, the exception does NOT propagate through:
# `Mài-koh + kóng` → break (Mài-koh / kóng), because the chain is
# no longer "directly anchored" on the negation.  Implementation:
# the negation exception fires only when the previous token is the
# bare single-syllable negation (no hyphen yet).
NEGATION_HEADS = frozenset({
    'mài',              # 莫 — don't
    'm̄',                # 毋 — not
    'bô',               # 無 — not have / no
    'bē',               # 袂 — cannot
    'bōe',              # 袂 (POJ variant) — won't
    # v8.4 (2026-06-10): possessive / nominaliser particle 的 — when it
    # appears as a BARE standalone token at the head of a chain (i.e.
    # the chain is exactly `ê` with no '-'), let it chain through ONE
    # following standalone BREAK particle, the same one-step exception
    # used by negation roots.  Use case:
    #   `Hia ê khì-hun` — Hia is content NP → break before ê
    #     (chain becomes just `ê`).  Without this addition, the next
    #     standalone BREAK particle (e.g. `khì` / `kóng` / `lóng` …)
    #     would re-break the chain, leaving `ê` orphan.  With this
    #     addition, ê pulls one BREAK particle into its prosodic
    #     group: `ê-khì-hun`-style.
    # The `-ê` (hyphen suffix, e.g. `Goá-ê`) and `--ê` (enclitic, e.g.
    # `I-kóng--ê`) variants are AUTOMATICALLY EXCLUDED by the
    # `'-' not in chain.rstrip(PUNCT)` gate already present in the
    # negation_root check — only a chain that IS literally a bare
    # single `ê` qualifies.
    'ê',
    # v8.4 (2026-06-10): `to` 都 — "even / also" adverb.  Same pattern
    # as `ê`: when `to` is a bare standalone chain head (e.g. after a
    # content NP breaks before it), let `to` pull ONE following
    # standalone BREAK particle into its prosodic group.  Use case:
    #   `Lāu-pē to khì.` (老爸都去) — Lāu-pē content NP breaks → chain
    #     becomes just `to`.  Without this addition, the next standalone
    #     BREAK particle (`khì`) would re-break, orphaning `to`.  With
    #     this addition, `to-khì` forms one prosodic group.
    # Same hyphen/enclitic exclusion logic via the `'-' not in chain`
    # gate — only a chain that IS literally bare `to` qualifies.
    'to',
})


# v10 (2026-12-18): audio-verified forward-join compounds.
# Before v10 a token that already contains a hyphen never joins forward
# (v8.4 hyphen-no-forward-chain), so a dictionary compound like m̄-thang
# kept its last syllable at citation tone before the verb it modifies.
# Checked against the 15,849 MoE example-sentence recordings (out-of-fold
# tone classifier, ~/tts/qwen3tts_tw/break_rule_audit.py) and by ear by the
# user: these function compounds (modal / adverb / aspect / directional /
# quantifier / pronoun-like) are read sandhi'd into the following word in
# >=70% of cases (most 85-100%).  They now join forward like a bare
# single-syllable token, and also chain through ONE following standalone
# BREAK particle (like NEGATION_HEADS), e.g. `M̄-thang kóng` -> one group.
FORWARD_JOIN_COMPOUNDS = frozenset(unicodedata.normalize('NFC', w) for w in {
    # modal / ability / permission
    'ē-sái', 'bē-sái', 'ē-tàng', 'bē-tàng', 'ē-hiáu', 'bē-hiáu',
    'm̄-bián', 'm̄-thang', 'khó-lîng', 'ing-kai', 'su-iàu',
    # adverbs
    'í-king', 'iáu-buē', 'tsin-tsiànn', 'it-tīng', 'tiānn-tiānn', 'kan-na',
    'liâm-mi', 'kuánn-kín', 'tshìn-tshái', 'ke-kiám', 'bo̍k-kuài', 'kánn-ná',
    'ū-kàu', 'nā-sī', 'in-uī', 'án-tsuánn', 'guā-tsē', 'bē-su', 'sì-kè',
    'tsò-hué', 'put-sî', 'tsiām-sî', 'sui-jiân',
    # verbs that take a complement directly
    'tsai-iánn', 'senn-tsò', 'thiann-kóng', 'kau-tài', 'tòng-tsò', 'mâ-huân',
    'hi-bāng', 'huat-sing',
    # directional verb compounds
    'khí-lâi', 'lâi-khì', 'tsáu-khì', 'tńg-khì', 'tńg-lâi', 'ji̍p-khì', 'tshut-khì',
    # quantifiers / demonstratives / pronoun-like
    'tsi̍t-kuá', 'tsia-ê', 'hia-ê', 'kui-ê', 'ta̍k-ke',
    # v12 (2026-12-18): words that semantically lean on the next word
    # (adverbs / conjunctions / degree / reflexive / attributive / numerals)
    'tio̍h-ài', 'tsiah-nī', 'hiah-nī', 'm̄-nā', 'sóo-í', 'ka-kī',
    'kuí-nā', 'tsi̍t-tshing', 'tsa-bóo', 'ta-poo',
    'tian-tò', 'tshin-tshiūnn', 'tsuan-bûn', 'kiàn-nā', 'hiah-nī-á', 'tsiah-nī-á',
    'tsit-lō', 'hit-lō', 'ná-tshiūnn', 'kám-sī', 'ia̍h-sī',
})

# v10: single-syllable adverbs that act like NEGATION_HEADS (chain through
# one following standalone BREAK particle), audio-verified the same way.
ADVERB_HEADS = frozenset(unicodedata.normalize('NFC', w) for w in {
    'jú',    # 愈 — the more ... (jú kóng: 100% sandhi'd)
    'kín',   # 緊 — quickly (kín khì: 92%)
    'iáu',   # 猶 — still (86%)
    'kiàn',  # 見 — every time (kiàn kóng: 100%)
    # v12: semantic lean-forward heads
    'nā', 'ná',   # 若 if / 哪 how
    'sing',       # 先 first (sing kiám-liōng: 95%)
    'tsai',       # 知 know (tsai tio̍h kám-un: 90%)
})

# v12: numerals group with a following `ê` 个 (classifier, spelt like the
# BREAK particle 的).  Only `ê` is pulled in: `sann` is also 衫 'clothes',
# and `sann ē …` 衫會… must not chain.
NUMERAL_HEADS = frozenset(unicodedata.normalize('NFC', w) for w in {
    'tsi̍t', 'nn̄g', 'sann', 'sì', 'gōo', 'la̍k', 'tshit', 'peh', 'káu', 'tsa̍p',
    'jī', 'pah', 'tshing', 'bān', 'kuí', 'puànn',
})

# v12: words after which the meaning closes, so the next word starts a new
# group (the word keeps citation tone).  Audio: liáu 86%, uē 80%,
# hia / tsia 65% sound citation where v11 sandhi'd them.
RIGHT_ANCHORS = frozenset(unicodedata.normalize('NFC', w) for w in {
    'liáu',   # 了 completive (辦了 / 煮了)
    'uē',     # 話 noun closing an NP (講的話 / 這句話)
    'hia',    # 遐 there (佇遐)
    'tsia',   # 遮 here (佇遮)
})


# v11 (2026-12-18): verbs join the next word, including a following BREAK
# particle (V + tī / kàu / bē / kóng ...).  The user confirmed by ear that a
# verb there is almost always sandhi'd.  The list (sandhi_verbs_v11.tsv) is
# every word that ended a v10 break in the MoE sentences, was tagged a verb
# in context by Qwen4, and that the recordings actually sandhi.
def _load_verb_forward():
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sandhi_verbs_v11.tsv')
    out = set()
    try:
        with open(path, encoding='utf-8') as fh:
            for line in fh:
                if line.startswith('#') or not line.strip():
                    continue
                out.add(unicodedata.normalize('NFC', line.split('\t', 1)[0].strip().lower()))
    except FileNotFoundError:
        pass
    return frozenset(out)


VERB_FORWARD = _load_verb_forward()


def _is_forward_join_compound(token: str) -> bool:
    if _V123_LEX and unicodedata.normalize('NFC', token.rstrip('.,?!;:。，？！；：)}]"\'').lower()) in V123_FORWARD_JOIN:
        return True
    t = unicodedata.normalize('NFC', token.rstrip('.,?!;:。，？！；：)}]"\'').lower())
    return t in FORWARD_JOIN_COMPOUNDS or t in VERB_FORWARD


def _tail_segment_lower(token: str) -> str:
    """Lower-cased final hyphen-segment of `token`, with trailing
    non-letter junk stripped.  Used to decide whether a (possibly
    already hyphenated) token still ends in a pronoun or preposition
    so the next forward-join pass can fuse the following word too."""
    if not token:
        return ''
    tail = token.rsplit('-', 1)[-1]
    # Strip trailing punctuation/brackets so `i.` and `i` compare equal.
    tail = tail.rstrip('.,?!;:。，？！；：)}]"\'')
    return tail.lower()


def _auto_join_subject_pronouns(text: str) -> str:
    """Forward-join short prosodic tokens within a phrase (v4).

    Heuristic (idempotent, iterated to fixed point):

    * Split `text` on phrase punctuation (the same set used by sandhi)
      so a join never crosses a clause boundary.
    * Within each phrase, scan whitespace-delimited tokens left to
      right.  The current token is a *join head* when its last
      hyphen-segment, lower-cased and stripped of trailing punctuation,
      is a single POJ/Tâi-lô syllable (i.e. contains no further `-`) AND
      that syllable is NOT in PROCLITIC_STAYS_ALONE (the prep
      exception set).  Heads forward-join to the next non-punctuation
      token by replacing the whitespace between them with `-`.
    * Repeat the pass until the phrase is stable.  Chains fire:
      `Lí khì tó-uī?` → `Lí-khì tó-uī?` → `Lí-khì-tó-uī?` (because
      Lí-khì's tail `khì` is still a single syllable).

    **PROCLITIC_STAYS_ALONE** contains the prepositions Kā / Hō͘ /
    Tuì / Kah / Kap.  Spoken TW keeps these at citation tone before
    their object pronoun — they don't proclise onto whatever follows.

    Consequences (verified by self-test cases below):
    * `Lí hó.`                → `Lí-hó.`              (subj + adj)
    * `Lí khì tó-uī?`         → `Lí-khì-tó-uī?`       (full chain — the case that drove v4)
    * `Lán lâi-khì khoàⁿ tiān-iáⁿ.` → `Lán-lâi-khì-khoàⁿ-tiān-iáⁿ.` (full chain)
    * `Goá ài lí.`            → `Goá-ài-lí.`          (full chain, sentence-final lí keeps citation in sandhi)
    * `Goá ài lí ê ma-ma.`    → `Goá-ài-lí-ê-ma-ma.`  (full chain through possessive)
    * `Kā goá kóng.`          → `Kā goá-kóng.`        (Kā stays alone; goá joins kóng)
    * `Hō͘ lí khoàⁿ.`         → `Hō͘ lí-khoàⁿ.`
    * `Lín hó, lán lâi sńg-pò.` → `Lín-hó, lán-lâi-sńg-pò.` (per phrase)
    * `I-ê pêng-iú thiàⁿ goá ê chi-mōe.` → `I-ê pêng-iú thiàⁿ goá-ê chi-mōe.` (only `goá` chain forward; pêng-iú / chi-mōe are multi-syllable, not heads)
    * `Lí-hó.`                → `Lí-hó.`              (idempotent — already joined, no further token)

    The rule must run BEFORE sandhi so the joined compound goes
    through the same T1→T7 / T2→T1 / etc. transformations as any
    other hyphenated word.
    """
    parts = PHRASE_SPLIT_RE.split(text)
    out = []
    for chunk in parts:
        if not chunk:
            continue
        if chunk[0] in PHRASE_PUNCT:
            out.append(chunk)
            continue
        out.append(_join_phrase_iter(chunk))
    return ''.join(out)


def _join_phrase_iter(phrase: str) -> str:
    """Forward-join short prosodic tokens within a phrase.

    v8.4 (2026-06-10): single LEFT-TO-RIGHT pass with chain-state
    accumulation, replacing the previous iterate-_join_phrase_pass-
    to-fixed-point approach.

    Rationale.  The earlier multi-pass design re-tokenised after each
    pass, so a BREAK_BEFORE_UNLESS_PRONOUN check at pass N+1 saw the
    joined compound from pass N (e.g. `kóng-tāng`, `chin-hó`) and
    could not tell it apart from a real input compound (`khì-hun`,
    `pò-kò`).  That ambiguity blocked the v8.4 fix for the
    `khì-hun` 氣氛 / `pò-kò` 報告 false-positive class.

    Single-pass tracks the chain as a string and consults ONLY the
    ORIGINAL next-token for break decisions.  This lets the
    standalone-monosyllable check (`'-' not in next_stripped`)
    correctly identify input compounds (which never fire BREAK) vs
    standalone particles (which do, modulo the pronoun-rooted /
    negation-root exceptions).

    Decision per next-token `p`:
      * If `chain` is None, seed: chain = p.
      * Else compute:
          - cannot_join_next: p starts with bracket/punct/`|`
          - chain not a join head (`_is_join_head(chain) == False`)
          - break_before_particle (v8.3 + v8.4):
              next_is_standalone_particle: p (sans trailing punct)
                  has no `-` AND its first seg is in
                  BREAK_BEFORE_UNLESS_PRONOUN
              pronoun_rooted: chain root in PRONOUNS AND every chain
                  seg in PRONOUNS ∪ BREAK_BEFORE_UNLESS_PRONOUN
              negation_root: chain has no `-` AND chain tail in
                  NEGATION_HEADS
              → break iff next_is_standalone_particle AND NOT
                pronoun_rooted AND NOT negation_root
        Any of the three break conditions ⇒ close the chain (flush
        with pending whitespace) and seed a new chain with p.
        Otherwise ⇒ join: chain = chain + '-' + p.
    """
    parts = re.split(r'(\s+)', phrase)
    out_chunks = []
    chain = None
    pending_ws = None
    # v8.4 (2026-06-10): track whether the most recently added input
    # token to the current chain was a multi-syllable hyphenated word
    # (contains '-' but not '--').  Such a token is a right-edge prosodic
    # anchor — its tail syllable must keep its citation tone, so the chain
    # MUST NOT forward-extend past it.  Canonical case driving this rule:
    #     `Ji̍t-pún-uē guá ...` — without this rule the chain would extend
    #     to `Ji̍t-pún-uē-guá ...` and sandhi `uē` → `uè`, which is wrong.
    # Distinct from `_is_join_head`'s string-based check because mid-chain
    # state like `Lí-kóng` (built from two single-syllable inputs) also
    # contains '-' but MUST be allowed to keep extending under the
    # pronoun-rooted exception — we can only tell the two apart by
    # tracking what was actually added.
    chain_last_p_had_hyphen = False
    # v9.3 (2026-06-20): track whether the CHAIN contains any ORIGINAL
    # (input-side) non-enclitic hyphens. Sandhi-built chain joins use '-'
    # too but those should not block the `mutual_bb_chain` multi-step
    # extension — only lexical compound hyphens should.
    # User observation: a chain built from `siōng ài khì chia̍h` (all
    # space-separated particles) should keep chaining `siōng-ài-khì-...`
    # because there are no original hyphens. Previously the check
    # `'-' not in chain` rejected any hyphen including sandhi-built ones.
    chain_has_orig_hyphen = False
    # v10: the input token most recently added to the chain.
    chain_last_p = None

    def _has_nonenclitic_hyphen(tok):
        s = tok.rstrip('.,?!;:。，？！；：)}]"\'')
        return ('-' in s) and ('--' not in s)

    for p in parts:
        if not p:
            continue
        if p.isspace():
            if chain is None:
                out_chunks.append(p)
            else:
                pending_ws = p
            continue
        # p is a non-whitespace chunk (word or punctuation cluster).
        if chain is None:
            chain = p
            pending_ws = None
            chain_last_p_had_hyphen = _has_nonenclitic_hyphen(p)
            chain_has_orig_hyphen = _has_nonenclitic_hyphen(p) and not _is_forward_join_compound(p)  # v10: FJ compound hyphen is transparent
            chain_last_p = p
            continue

        first_char = p[:1]
        cannot_join_next = first_char in '-(){}[]"\'|' + PHRASE_PUNCT
        head_ok = _is_join_head(chain)
        # v8.4: if the last input token added to the chain was a
        # multi-syllable hyphenated word, force a break — the chain
        # cannot forward-extend past such a right-edge anchor.
        # v10: an audio-verified function compound may still join forward.
        last_is_fj = chain_last_p is not None and _is_forward_join_compound(chain_last_p)
        if chain_last_p_had_hyphen and not last_is_fj and not _HYPHEN_WORDS_JOIN:
            head_ok = False
        # v12.3: a pronoun after a multi-syllable word starts a new clause/subject
        # (Ji̍t-pún-uē | guá bē-hiáu kóng).
        if (_HYPHEN_WORDS_JOIN and _BREAK_BEFORE_PRONOUN_AFTER_WORD and chain_last_p_had_hyphen
                and not last_is_fj and _next_first_seg_lower(p) in (PRONOUNS | V123_PRONOUNS) - {'lâng'}):
            head_ok = False
        # v12: a right-anchor word closes the group.
        if chain_last_p is not None and unicodedata.normalize(
                'NFC', chain_last_p.rstrip('.,?!;:。，？！；：)}]"\'').lower()) in RIGHT_ANCHORS:
            head_ok = False
        if _DEFAULT_BREAKS and chain_last_p is not None and unicodedata.normalize(
                'NFC', chain_last_p.rstrip('.,?!;:。，？！；：)}]"\'').lower()) in V13_BREAK_WORDS:
            head_ok = False

        if not cannot_join_next and head_ok:
            next_stripped = p.rstrip('.,?!;:。，？！；：)}]"\'')
            next_is_standalone_particle = (
                bool(next_stripped)
                and '-' not in next_stripped
                and _next_first_seg_lower(p) in BREAK_BEFORE_UNLESS_PRONOUN
            )
            chain_first = _next_first_seg_lower(chain)
            chain_tail_seg = _tail_segment_lower(chain)
            # v8.8 (2026-06-10): pronoun is back-transparent — a chain
            # whose LAST seg is a pronoun also lets the next BREAK
            # particle through, parallel to the head-pronoun rule.
            # Case: `Kā goá kóng.` → chain=`Kā-goá` (tail=goá pronoun)
            # → chain through kóng → `Kà-gua-kóng.`
            _PR = PRONOUNS | V123_PRONOUNS if _V123_LEX else PRONOUNS
            pronoun_rooted = (
                (chain_first in _PR
                 and _all_segs_are_pronouns_or_particles(chain))
                or chain_tail_seg in _PR
                # v12: bare generic 人 as the group seed
                or unicodedata.normalize('NFC', chain.rstrip('.,?!;:。，？！；：)}]"\'').lower()) == GENERIC_PERSON
            )
            negation_root = (
                _tail_segment_lower(chain) in NEGATION_HEADS
                and '-' not in chain.rstrip('.,?!;:。，？！；：)}]"\'')
            )
            # v9 (2026-06-14): mutual BB chain-through.  If the chain tail seg
            # is itself a BREAK_BEFORE_UNLESS_PRONOUN particle and the next
            # token's first seg is also in BB, the two BB tokens form a tight
            # verb-verb / modal-verb prosodic unit and should NOT break.
            # Single-step: as soon as the chain has a hyphen, this exception
            # no longer fires (mirrors the negation_root single-step pattern).
            mutual_bb_chain = (
                chain_tail_seg in BREAK_BEFORE_UNLESS_PRONOUN
                and _next_first_seg_lower(p) in BREAK_BEFORE_UNLESS_PRONOUN
                # v9.3: only ORIGINAL (input) hyphens block multi-step
                # extension. Sandhi-built joins are transparent.
                and not chain_has_orig_hyphen
            )
            # v10: a forward-join compound or adverb head pulls ONE BREAK
            # particle into its group (single step, like negation_root).
            _lp = (unicodedata.normalize('NFC', _tail_segment_lower(chain_last_p))
                   if chain_last_p is not None and '-' not in chain_last_p.rstrip('.,?!;:。，？！；：)}]"\'') else '')
            fj_root = last_is_fj or _lp in ADVERB_HEADS or (_V123_LEX and _lp in V123_ADVERB_HEADS) or (
                _lp in NUMERAL_HEADS and _next_first_seg_lower(p) == 'ê')
            break_before_particle = (
                next_is_standalone_particle
                and not pronoun_rooted
                and not negation_root
                and not mutual_bb_chain
                and not fj_root
            )
        else:
            break_before_particle = True  # forced via the cannot_join_next / head_ok gates

        if break_before_particle or cannot_join_next or not head_ok:
            out_chunks.append(chain)
            if pending_ws is not None:
                out_chunks.append(pending_ws)
            chain = p
            pending_ws = None
            # v8.4: new chain seed — reset flag based on this token.
            chain_last_p_had_hyphen = _has_nonenclitic_hyphen(p)
            # v9.3: reset cumulative original-hyphen tracker for new chain.
            chain_has_orig_hyphen = _has_nonenclitic_hyphen(p) and not _is_forward_join_compound(p)  # v10: FJ compound hyphen is transparent
            chain_last_p = p
        else:
            chain = chain + '-' + p
            pending_ws = None
            # v8.4: chain extended — update flag based on the extension
            # token (only the most recent matters for forward-chain).
            chain_last_p_had_hyphen = _has_nonenclitic_hyphen(p)
            # v9.3: extend cumulative original-hyphen tracker.
            chain_has_orig_hyphen = chain_has_orig_hyphen or (_has_nonenclitic_hyphen(p) and not _is_forward_join_compound(p))  # v10
            chain_last_p = p

    if chain is not None:
        out_chunks.append(chain)

    return ''.join(out_chunks)


# Proper nouns (placenames + countries + commonly-encountered ones)
# whose appearance at any position breaks the forward-join chain.
# Spoken TW treats a proper noun as a right-boundary anchor — the next
# word starts a new prosodic group regardless of the surrounding short
# tokens.  Per user observation 2026-06-09 (`Tâi-tiong` / `Thô-hn̂g`).
PROPER_NOUNS = frozenset({
    # TW places
    'tâi-pak', 'tâi-tiong', 'tâi-lâm', 'tâi-tang', 'tâi-oân',
    'thô-hn̂g', 'sin-tek', 'ko-hiông', 'tek-lâm', 'i-lân',
    'lâm-thâu', 'tâi-chiu', 'hua-liân', 'tâi-tang',
    # Countries / regions
    'ji̍t-pún', 'bí-kok', 'hân-kok', 'tiong-kok',
    'eng-kok', 'hoat-kok', 'tek-kok',
})


def _is_join_head(token: str) -> bool:
    """True if `token` should forward-join under v7.3: its last
    hyphen-segment is a single POJ/Tâi-lô syllable that is not in the
    PROCLITIC_STAYS_ALONE preposition exception set, AND the token does
    not contain a proper noun (placename / country), AND the token does
    not contain a `--`-marked enclitic.

    Proper-noun detection (v6, 2026-06-09):
    * Any non-leading hyphen-segment starting with a capital letter
      signals an embedded proper noun (`tùi-Tâi-tiong`, `kàu-Thô-hn̂g`,
      `Bo̍k-chêng-tùi-Tâi-tiong` after a previous join).  The token is
      treated as a right-boundary anchor — no forward join.
    * The token itself, lower-cased, is in PROPER_NOUNS (covers the
      sentence-initial standalone case where capitalisation is
      ambiguous with sentence-start convention).

    BREAK_AFTER_ENCLITIC (v7.3, 2026-06-09):
    * Any token containing `--` (an enclitic boundary) is treated as a
      right-edge anchor — the enclitic marks the end of a prosodic
      unit, so the following token starts a fresh group.  Example:
      `Goá tán--leh seng-oāⁿ-saⁿ` → `Goá-tán--leh seng-oāⁿ-saⁿ`
      (the `--leh` blocks forward-join to the next word even though
      the tail segment `leh` is a single syllable).
    """
    # v7.3 BREAK_AFTER_ENCLITIC — `--` marks end of prosodic unit.
    if '--' in token:
        return False
    # v8 manual-break marker `|` is its own non-joining token.
    if token == '|':
        return False
    tail = _tail_segment_lower(token)
    if not tail:
        return False
    if tail in PROCLITIC_STAYS_ALONE:
        return False
    # Proper-noun guard: any non-first hyphen-segment that begins with a
    # capital letter signals the token contains a proper noun.
    if _HYPHEN_WORDS_JOIN:
        return True
    segments = token.split('-')
    for seg in segments[1:]:
        stripped = seg.rstrip('.,?!;:。，？！；：)}]"\'')
        if stripped and stripped[0].isupper():
            return False
    # Standalone proper-noun dictionary check (handles sentence-initial
    # ambiguity between Title-Case-because-of-proper-noun and
    # Title-Case-because-of-sentence-start).
    if token.lower().rstrip('.,?!;:。，？！；：)}]"\'') in PROPER_NOUNS:
        return False
    return True


def _next_first_seg_lower(token: str) -> str:
    """Lower-cased first hyphen-segment of `token`, used to test against
    BREAK_BEFORE_UNLESS_PRONOUN (e.g. `ê chhia` → first seg = `ê`)."""
    if not token:
        return ''
    first = token.split('-', 1)[0]
    first = first.rstrip('.,?!;:。，？！；：)}]"\'')
    return first.lower()


def _token_has_pronoun(token: str) -> bool:
    """True if ANY hyphen-segment of `token` (lower-cased, stripped of
    trailing punctuation) is in PRONOUNS."""
    if not token:
        return False
    for seg in token.split('-'):
        stripped = seg.rstrip('.,?!;:。，？！；：)}]"\'').lower()
        if stripped in PRONOUNS:
            return True
    return False


def _all_segs_are_pronouns_or_particles(token: str) -> bool:
    """True iff every hyphen-segment of `token` is either a pronoun
    (PRONOUNS) or a break-particle (BREAK_BEFORE_UNLESS_PRONOUN).

    Used by v7.2 to decide whether to suppress the break-before-particle
    guard.  Intuition: the chained left-token is "light" (just pronouns
    and grammatical particles) → next particle continues the prosodic
    group.  As soon as a content word (noun / V / adj) lands in the
    chain → "heavy" → the next particle starts a new prosodic group.

    Test cases:
      `Goá-tō`            → True  (pronoun + particle) → suppress break, chain through khì
      `Goá-ê-chhia`       → False (chhia is content)   → break before chin
      `Goá-kap-lí`        → True  (pronoun + particle + pronoun) → suppress break before khì
      `Bo̍k-chêng`         → False (no pronoun, no particle) → break before tùi
    """
    if not token:
        return False
    for seg in token.split('-'):
        s = seg.rstrip('.,?!;:。，？！；：)}]"\'').lower()
        if not s:
            continue
        if s not in PRONOUNS and s not in BREAK_BEFORE_UNLESS_PRONOUN:
            return False
    return True


def _join_phrase_pass(phrase: str) -> str:
    """One left-to-right pass: join any token whose tail segment is a
    single-syllable non-exception token to the next bare content
    token via `-`.  v7 also blocks joining when the next token begins
    with a break-before particle (ê/kàu/tuì/sī) unless the current
    token's tail is a pronoun (so `Lí ê chhia` joins through but
    `Hiān-tāi ê chhia-thâu` breaks before `ê`)."""
    parts = re.split(r'(\s+)', phrase)  # alternating word / whitespace
    out = []
    i = 0
    n = len(parts)
    while i < n:
        tok = parts[i]
        next_tok = parts[i + 2] if i + 2 < n else ''
        # v7.2 break-before-particle guard.  The break is suppressed
        # only while the chained left-token is "light" — every segment
        # is either a pronoun or a break-particle (auxiliary / preposition
        # / 的-class).  Once a content word lands in the chain (a noun,
        # verb, or adjective), the chain is "heavy" and the next break-set
        # particle starts a fresh prosodic group.  This correctly splits
        # `Goá ê chhia chin hó` → `Goá-ê-chhia chin-hó` (我的車 / 很好)
        # without breaking `Goá tō khì` (我就去 — still one unit).
        # v8.3 (2026-06-10): the v7.2 all-light chain-through exception
        # is tightened to require a PRONOUN root (first segment in
        # PRONOUNS) — without this, a token like `Mài-koh` (all light
        # but no pronoun) would chain through any following BREAK
        # particle, contradicting the user-attested prosody
        # `Mài koh kóng che` → `Mài-koh / kóng-che`.
        # A NEGATION_HEADS exception is added in parallel: a bare
        # single-syllable negation (no '-' yet) also suppresses the
        # break for exactly one step, so `Mài kóng che` → fully
        # chained but `Mài-koh kóng che` breaks before kóng.
        _tok_first = _next_first_seg_lower(tok)
        _tok_tail = _tail_segment_lower(tok)
        # v8.8 (2026-06-10): pronoun back-transparency — see
        # accumulator pass.  Tail-pronoun also anchors chain-through.
        _pronoun_rooted_chain = (
            (_tok_first in PRONOUNS
             and _all_segs_are_pronouns_or_particles(tok))
            or _tok_tail in PRONOUNS
        )
        _negation_root_step = (
            _tail_segment_lower(tok) in NEGATION_HEADS
            and '-' not in tok.rstrip('.,?!;:。，？！；：)}]"\'')
        )
        break_before_particle = (
            _next_first_seg_lower(next_tok) in BREAK_BEFORE_UNLESS_PRONOUN
            and not _pronoun_rooted_chain
            and not _negation_root_step
        )
        # Need: bare non-empty tok, followed by ws, followed by another
        # bare non-empty content token; head check; particle guard.
        if (
            tok
            and not tok.isspace()
            and i + 2 < n
            and parts[i + 1].isspace()
            and parts[i + 2]
            and not parts[i + 2].isspace()
            and parts[i + 2][:1] not in '-(){}[]"\'|' + PHRASE_PUNCT
            and _is_join_head(tok)
            and not break_before_particle
        ):
            out.append(tok + '-' + parts[i + 2])
            i += 3
            continue
        out.append(tok)
        i += 1
    return ''.join(out)


# ---------------------------------------------------------------------------
# Flag bundle
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SandhiFlags:
    """Bundle of per-rule toggles.  Defaults are the standard TW
    connected-speech sandhi (T2->T1, T5->T7, T7 keeps, no calibration
    remap)."""
    # Per-rule transformations (linguistic sandhi)
    t1_to_t7: bool = True
    t2_to_target: bool = True
    t3_to_t2: bool = True
    t4h_to_t2: bool = True
    t4ptk_to_t8: bool = True
    t5_to_target: bool = True
    # t7_to_t3 default False — empirically degrades long-sentence quality
    # per ~/tts/_long_sandhi_ablation/REPORT.md (POJ-CER 19.48% -> 15.43%
    # on 15 long TW sentences with no regression on canonical 5).
    t7_to_t3: bool = True
    t8h_to_t3: bool = True
    t8ptk_to_t4: bool = True
    # Lexical exception: T8 syllables in T8_LEXICAL_T3 sandhi as T8h->T3
    # (rather than T8ptk->T4) even though they have an orthographic -p/-t/-k
    # coda.  Defaults to True; set False to recover legacy v1 behavior.
    chit_lexical_t3: bool = True
    # Phrase / boundary handling
    phrase_boundary: bool = True
    enclitic_handling: bool = True
    # When True (default), the entire head segment before `--` is kept at
    # citation tone (no sandhi applied to any syllable in the head), not
    # just the syllable immediately before `--`.  False = old r4-r6 behavior
    # where only the last syllable of the head was protected.
    enclitic_protects_whole_head: bool = False
    sandhi_after_double_dash: bool = False
    # Calibration
    citation_t3_remap: bool = False
    citation_t3_to: int = 5
    # Tone targets — standard TW connected-speech sandhi (T2->T1, T5->T7).
    t2_target: int = 1
    t5_target: int = 7
    # Subject-pronoun auto-join (default ON as of 2026-06-06).  Joins a
    # sentence/clause-initial subject pronoun (lí, goá/guá, i, lín,
    # goán/guán, lán, in) to the following word with a hyphen so the
    # pronoun's tone sandhis with its predicate instead of standing
    # alone at citation tone.  Object-position pronouns are unaffected.
    # See _auto_join_subject_pronouns().
    auto_join_subject_pronouns: bool = True


# ---------------------------------------------------------------------------
# Low-level helpers (unchanged from previous version)
# ---------------------------------------------------------------------------
def _strip_tone(syl: str):
    """Decompose, remove any tone diacritic, return (clean_nfd, tone_int).

    Tone detection rules:
      - If a stop coda (-p/-t/-k/-h) is present:
            no mark  -> T4
            vline    -> T8
            else uses normal mark (rare but possible)
      - Otherwise:
            no mark  -> T1
            mark     -> per TONE_MARK
    """
    nfd = unicodedata.normalize('NFD', syl)
    mark_tone = None
    stripped = []
    for ch in nfd:
        if ch in MARK_TONE:
            mark_tone = MARK_TONE[ch]
            continue
        stripped.append(ch)
    clean_nfd = ''.join(stripped)
    base = ''.join(c for c in clean_nfd if not unicodedata.combining(c)).lower()
    base = base.replace('ⁿ', 'nn')  # superscript n
    is_stop = bool(base) and base[-1] in STOP_CODAS
    if is_stop and mark_tone is None:
        tone = 4
    elif is_stop and mark_tone == 8:
        tone = 8
    elif mark_tone is None:
        tone = 1
    else:
        tone = mark_tone
    return clean_nfd, tone


def _vowel_index_in_nfd(clean_nfd: str):
    """Pick the index in clean_nfd at which to insert a tone diacritic.

    POJ tone-mark placement rules (simplified):
      - If 'a' present -> on 'a'
      - elif 'o' present -> on 'o' (covers oa, oe, oo, etc.)
      - elif 'e' present -> on 'e'
      - elif last vowel among i/u -> on that vowel (POJ: u in iu, i in ui)
      - elif syllabic m / ng / n -> on the (last) syllabic nasal
    """
    lower = clean_nfd.lower()
    for v in ('a', 'o', 'e'):
        idx = lower.find(v)
        if idx >= 0:
            return idx
    if 'iu' in lower:
        return lower.find('iu') + 1  # u
    if 'ui' in lower:
        return lower.find('ui') + 1  # i
    for i, ch in enumerate(lower):
        if ch in 'iu':
            return i
    for i in range(len(lower) - 1, -1, -1):
        if lower[i] in 'mn':
            return i
    return 0


def _apply_mark(clean_nfd: str, tone: int) -> str:
    """Insert the tone diacritic into clean_nfd at the proper vowel."""
    mark = TONE_MARK.get(tone, '')
    if not mark or tone == 1 or tone == 4:
        return unicodedata.normalize('NFC', clean_nfd)
    idx = _vowel_index_in_nfd(clean_nfd)
    new_nfd = clean_nfd[:idx + 1] + mark + clean_nfd[idx + 1:]
    return unicodedata.normalize('NFC', new_nfd)


def _drop_trailing_letter(clean_nfd: str, letter: str) -> str:
    """Remove the final occurrence of `letter` (case-insensitive) from clean_nfd."""
    s = clean_nfd
    for i in range(len(s) - 1, -1, -1):
        if s[i].lower() == letter:
            return s[:i] + s[i + 1:]
    return s


def _retone(syl: str, new_tone: int) -> str:
    """Rewrite the syllable to have new_tone, handling T4/T8 stop-coda
    transformations (e.g., T4(-h) -> T2 means drop the -h)."""
    clean_nfd, old_tone = _strip_tone(syl)
    base = ''.join(c for c in clean_nfd if not unicodedata.combining(c)).lower()
    coda_stop = base[-1] if base and base[-1] in STOP_CODAS else None

    if old_tone == 4:
        if new_tone == 2:
            if coda_stop == 'h':
                clean_nfd = _drop_trailing_letter(clean_nfd, 'h')
                return _apply_mark(clean_nfd, 2)
            else:
                return _apply_mark(clean_nfd, 8)
        if new_tone == 8:
            return _apply_mark(clean_nfd, 8)
        return _apply_mark(clean_nfd, new_tone)

    if old_tone == 8:
        if new_tone == 3:
            if coda_stop == 'h':
                clean_nfd = _drop_trailing_letter(clean_nfd, 'h')
                return _apply_mark(clean_nfd, 3)
            else:
                # Lexical T8 -> T3 (no h-coda): keep the orthographic coda,
                # apply grave-accent T3 mark on the vowel.  Reached only when
                # caller routed an orthographic -p/-t/-k T8 through the
                # T8_LEXICAL_T3 lexical exception (e.g. chi̍t -> chìt).
                return _apply_mark(clean_nfd, 3)
        if new_tone == 4:
            return _apply_mark(clean_nfd, 4)
        return _apply_mark(clean_nfd, new_tone)

    # Open or sonorant-coda syllables: simple mark swap.
    return _apply_mark(clean_nfd, new_tone)


# ---------------------------------------------------------------------------
# Per-rule target selection
# ---------------------------------------------------------------------------
def _sandhi_target(tone: int, coda_stop: str, flags: SandhiFlags, base: str = '') -> int:
    """Return the target tone for a non-final-position syllable.

    Returns the *input* tone if the relevant rule is disabled (i.e. no
    transformation).  T9 / unknown is always passed through unchanged.
    """
    if tone == 1:
        return 7 if flags.t1_to_t7 else 1
    if tone == 2:
        return flags.t2_target if flags.t2_to_target else 2
    if tone == 3:
        return 2 if flags.t3_to_t2 else 3
    if tone == 4:
        if coda_stop == 'h':
            return 2 if flags.t4h_to_t2 else 4
        # -p/-t/-k
        return 8 if flags.t4ptk_to_t8 else 4
    if tone == 5:
        return flags.t5_target if flags.t5_to_target else 5
    if tone == 7:
        return 3 if flags.t7_to_t3 else 7
    if tone == 8:
        # Lexical exception: chi̍t and friends are glottal-stop syllables
        # despite their orthographic -t coda, so they sandhi as T8h->T3.
        if coda_stop == 'h' or (flags.chit_lexical_t3 and base in T8_LEXICAL_T3):
            return 3 if flags.t8h_to_t3 else 8
        return 4 if flags.t8ptk_to_t4 else 8
    return tone  # T9 / unknown


# ---------------------------------------------------------------------------
# Segment / word / phrase processing
# ---------------------------------------------------------------------------
_DOUBLE_DASH = '--'

# v12.3 (2026-12-19): set per call by apply_sandhi(...).
_HYPHEN_WORDS_JOIN = False
_BREAK_BEFORE_PRONOUN_AFTER_WORD = False
_V123_LEX = False
_DEFAULT_BREAKS = False

# v13: words after which speakers in the 18k recordings break (keep the word's last
# syllable at citation) >= 80% of the time, on both halves of the data (耳仔 v2;
# the user confirmed 耳仔 on 64 of 67 listening cases).  With
# default_break_words=True they close the group unless the user writes them
# hyphenated into a compound (Tâi-pak-tshia-tsām).
V13_BREAK_WORDS = frozenset(unicodedata.normalize('NFC', w) for w in {
    'siánn-mih',
    'án-ne',
    'tāi-tsì',
    'mi̍h-kiānn',
    'gín-á',
    'siūnn-beh',
    'tsit-má',
    'kin-á-ji̍t',
    'tsò-lâng',
    'm̄-koh',
    'ba̍k-tsiu',
    'guā-kháu',
    'sing-lí',
    'si̍t-tsāi',
    'kóng-uē',
    'khang-khuè',
    'bīn',
    'tshiú',
    'thâu-ke',
    'tsing-lî',
    'a-kong',
    'hó-hó-á',
    'tsuè-kīn',
    'sin-thé',
    'kong-si',
    'kíng-tshat',
    'pn̄g',
    'liáu-āu',
    'pak-tóo',
    'sóo-tsāi',
    'lōo',
    'tsit-tsūn',
    'pîng-iú',
    'piánn',
    'io̍h-á',
    'huè',
    'tī-leh',
    'tâi-pak',
    'ka-tī',
    'jîn-sing',
    'ha̍k-hāu',
    'thôo-kha',
    'thinn-khì',
    'lāu-su',
    'tshian-bān',
    'thinn',
    'kui-sin-khu',
    'lāi-té',
    'tsò-sing-lí',
    'a-má',
    'tsa-hng',
    'sî-tsūn',
    'pē-bú',
    'tsa-bóo-kiánn',
    'tsa-bóo-lâng',
    'hî-á',
    'thâu-khak',
    'a-bú',
    'lâng-kheh',
    'tó-uī',
    'bóo',
    'sim-kuann',
    'tú-tsiah',
    'sim',
    'teh-beh',
    'm̄-tsiah',
    'siàu-liân-lâng',
    'kiat-kó',
    'lāu-pē',
    'bîn-á-tsài',
    'bí-kok',
    'pâng-king',
    'lāi-bīn',
    'pháinn-lâng',
    'soh-á',
    'khah-tsá',
    'lāu-bú',
    'kìng-jiân',
    'kué-tsí',
    'kám-mōo',
    'kha-tshiú',
    'a-pah',
    'kam-á',
    'lán-lâng',
    'tsiáu-á',
    'tiū-á',
    'pue-á',
})

# v12.3 lexicon: every word the user confirmed by ear (SuiSiann 耳仔 audit,
# "rules kept citation, audio sandhi'd") leans on the next word.
V123_ADVERB_HEADS = frozenset(unicodedata.normalize('NFC', w) for w in {
    'lú',    # 愈 (SuiSiann spelling of jú): 18/18 sandhi'd
    'iā',    # 也: 13/16
})
V123_FORWARD_JOIN = frozenset(unicodedata.normalize('NFC', w) for w in {
    'ū-iánn',      # 有影 15/15
    'kan-tann',    # 干焦 13/14
    'tsí-sī',      # 只是 10/11
    'sīm-tsì',     # 甚至 9/9
    'tsha-put-to', # 差不多 8/8
    'a̍h-sī',       # 抑是 19/26
    'kok-uī',      # 各位 11/11
    # án-ne 按呢 left out: over all 18k recordings it joins only 31 of 172 times.
    # Words whose joining 耳仔 v2 confirmed on both halves of the 18k recordings
    # (>= 55% on each half, >= 65% overall, >= 8 cases):
    'uī-tio̍h', 'tú-tio̍h', 'thiann-tio̍h', 'ti̍t-ti̍t', 'hōo-siong', 'gí-giân',
    'nn̄g-pah', 'bô-lūn', 'sió-khuá', 'huann-hí', 'kāng-khuán',
})
V123_PRONOUNS = frozenset({'gún'})   # 阮 (SuiSiann spelling of guán): 10/11


def _sandhi_segment(segment: str, flags: SandhiFlags,
                    last_keeps_citation: bool,
                    is_enclitic_head: bool = False) -> str:
    """Apply sandhi to a hyphen-separated segment of syllables."""
    if not segment:
        return segment
    # Enclitic head protection: when this segment is the head before `--`
    # and the flag is set, return it fully unchanged (every syllable stays
    # at citation tone, not just the last one).
    if is_enclitic_head and flags.enclitic_protects_whole_head:
        return segment
    syls = segment.split('-')
    n = len(syls)
    out = []
    effective_last_keeps_citation = last_keeps_citation and flags.phrase_boundary
    for i, syl in enumerate(syls):
        is_last = (i == n - 1)
        if not syl:
            out.append(syl)
            continue
        if is_last and effective_last_keeps_citation:
            if flags.citation_t3_remap:
                _, tone = _strip_tone(syl)
                if tone == 3:
                    out.append(_retone(syl, flags.citation_t3_to))
                    continue
            out.append(syl)
            continue
        clean_nfd, tone = _strip_tone(syl)
        base = ''.join(c for c in clean_nfd if not unicodedata.combining(c)).lower()
        coda_stop = base[-1] if base and base[-1] in STOP_CODAS else ''
        target = _sandhi_target(tone, coda_stop, flags, base=base)
        if target == tone:
            out.append(syl)
        else:
            out.append(_retone(syl, target))
    return '-'.join(out)


def _process_word(word: str, flags: SandhiFlags) -> str:
    """Sandhi one whitespace-delimited token (possibly containing -- and -)."""
    # Han-char guard: if a token contains any CJK Unified Ideograph, skip
    # sandhi entirely and pass the token through unchanged.  Without this,
    # tone-mark placement on Han characters (e.g. `設`) produces corrupt
    # output like `設̄` because _vowel_index_in_nfd falls through to 0.
    if _has_han_char(word):
        return word
    # v8 manual-break marker `|` is non-phonetic — pass through; it
    # is stripped from the final output by apply_sandhi.
    if word == '|':
        return word
    # Lexical fixed compound (free-standing word: no -- present).
    # Matches the entire word against LEXICAL_NO_INTERNAL_SANDHI; if it
    # hits, the word stays at citation tone with no internal sandhi.
    if word in LEXICAL_NO_INTERNAL_SANDHI:
        return word
    if flags.enclitic_handling and _DOUBLE_DASH in word:
        head, *tails = word.split(_DOUBLE_DASH)
        # Lexical fixed compound (head of --bearing word): same rule
        # but applied only to the head before the enclitic.
        if head in LEXICAL_NO_INTERNAL_SANDHI:
            head_sandhi = head
        else:
            head_sandhi = _sandhi_segment(head, flags, last_keeps_citation=True,
                                          is_enclitic_head=True)
        if flags.sandhi_after_double_dash:
            tails = [_sandhi_segment(t, flags, last_keeps_citation=True)
                     for t in tails]
        return head_sandhi + _DOUBLE_DASH + _DOUBLE_DASH.join(tails)
    if not flags.enclitic_handling and _DOUBLE_DASH in word:
        # Treat -- as a regular - and process the whole word as one segment.
        flat = word.replace(_DOUBLE_DASH, '-')
        return _sandhi_segment(flat, flags, last_keeps_citation=True)
    return _sandhi_segment(word, flags, last_keeps_citation=True)


def _process_phrase(phrase: str, flags: SandhiFlags) -> str:
    """Sandhi a single phrase (no phrase punctuation inside)."""
    parts = re.split(r'(\s+)', phrase)
    out = []
    for part in parts:
        if not part or part.isspace():
            out.append(part)
            continue
        out.append(_process_word(part, flags))
    return ''.join(out)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def apply_sandhi(poj_text: str, *,
                 # tone targets — standard TW sandhi (T2->T1, T5->T7).
                 t2_target: int = 1,
                 t5_target: int = 7,
                 # per-rule toggles (defaults = "v1" 4.44% config)
                 t1_to_t7: bool = True,
                 t2_to_target: bool = True,
                 t3_to_t2: bool = True,
                 t4h_to_t2: bool = True,
                 t4ptk_to_t8: bool = True,
                 t5_to_target: bool = True,
                 # t7_to_t3 default False — empirically degrades long-sentence
                 # quality per ~/tts/_long_sandhi_ablation/REPORT.md (POJ-CER
                 # 19.48% -> 15.43% on 15 long TW sentences with no regression
                 # on canonical 5).
                 t7_to_t3: bool = True,
                 t8h_to_t3: bool = True,
                 t8ptk_to_t4: bool = True,
                 chit_lexical_t3: bool = True,
                 phrase_boundary: bool = True,
                 enclitic_handling: bool = True,
                 enclitic_protects_whole_head: bool = False,
                 sandhi_after_double_dash: bool = False,
                 # model calibration (default OFF; True is the v2 regression)
                 citation_t3_remap: bool = False,
                 citation_t3_to: int = 5,
                 # Subject pronoun auto-join (default ON as of 2026-06-06).
                 # See SUBJECT_PRONOUNS / _auto_join_subject_pronouns().
                 auto_join_subject_pronouns: bool = True,
                 # v12.2 (2026-12-19): the old v9.4 flattening of `--khí-lâi` /
                 # `--lo̍h-lâi` into a joined chain is now OFF by default.
                 # 耳仔 audit of SuiSiann: of 64 syllables right before `--` that the
                 # rules sandhi'd, 53 (83%) are spoken at citation tone — the
                 # syllable before a neutral-tone enclitic ends the tone group
                 # (告一段落), so it keeps its citation tone.  True restores v9.4
                 # (only for the old GPT-SoVITS r-series vocab).
                 flatten_directional_enclitic: bool = False,
                 # v12.3 (2026-12-19): a multi-syllable word (any hyphenated
                 # token, proper nouns included) is NOT a right-edge anchor: it
                 # joins the following word like a single syllable does, e.g.
                 # Tâi-pak tshia-tsām -> Tâi-pak-tshia-tsām, Án-ne khuànn--khí-lâi.
                 # User verdict on the SuiSiann 耳仔 audit: every "rules kept
                 # citation, audio sandhi'd" case was the audio right.
                 # Groups still end at punctuation, |, --, right anchors and
                 # standalone break particles.
                 # v13 (2026-12-19): ON by default.  The user: a word that is not
                 # joined (keeps citation) is a speaker's break for emphasis; write
                 # `|` there (kā-kha-tián | giú--khí-lâi).  Training labels insert
                 # `|` wherever the recording breaks (relabel_v13.py), so labels
                 # always equal what was spoken.
                 hyphen_words_join: bool = False,
                 break_before_pronoun_after_word: bool = True,
                 v123_lexicon: bool = True,
                 default_break_words: bool = False,
                 ) -> str:
    """Top-level: apply Taiwanese tone sandhi to citation POJ.

    See module docstring for the full flag inventory and the historical
    note on the citation_t3_remap default change (True -> False).

    The default targets are the standard TW connected-speech sandhi
    (T2->T1, T5->T7).  The legacy `t2_target=3` (an r4-model-specific
    quirk) is retired; pass `t2_target=3` explicitly only if you are
    deliberately reproducing the old r4 e15 config for comparison.

    ORTHOGRAPHY: as of r14 (2026-06-05) the input is auto-normalized from
    POJ → Tâi-lô at the very top of this function so all downstream
    sandhi logic, all callers, and the model g2p see a single
    orthography (Tâi-lô).  Already-Tâi-lô input is idempotent — the
    normalize call is a no-op on it.  This fixes the r13 silent-collapse
    bug where ``khoàⁿ`` / ``chia̍h`` / ``kò͘`` etc. produced OOV tokens
    against the model's Tâi-lô-only vocab and dropped the nasal tail.
    """
    poj_text = _poj_to_tailo(poj_text)
    # v9.4 (2026-06-21): normalize directional aspect enclitics.
    # Training corpus has chained `X-khi-lâi` form (146 rows) but only
    # 1 row of `X--khí-lâi` form. Inference output with `--` marker is
    # OOV-like for the model. Convert `--khí-lâi` / `--lo̍h-lâi` etc.
    # to plain ` khí-lâi` form so v9 chain pass produces training-style
    # `siō-khi-lâi` / `khuánn-khi-lâi`.
    if flatten_directional_enclitic:
        poj_text = re.sub(r'--khí-lâi\b', ' khí-lâi', poj_text)
        poj_text = re.sub(r'--loh-lâi\b', ' loh-lâi', poj_text)
        poj_text = re.sub(r'--lo̍h-lâi\b', ' lo̍h-lâi', poj_text)
    # v8: ensure manual-break marker `|` is whitespace-isolated so the
    # join pass treats it as a standalone token (and tokens on either
    # side cannot fuse across it).  The marker itself is stripped after
    # sandhi runs.
    poj_text = re.sub(r'\s*\|\s*', ' | ', poj_text)
    global _HYPHEN_WORDS_JOIN, _BREAK_BEFORE_PRONOUN_AFTER_WORD, _V123_LEX
    _HYPHEN_WORDS_JOIN = hyphen_words_join
    _BREAK_BEFORE_PRONOUN_AFTER_WORD = break_before_pronoun_after_word
    _V123_LEX = v123_lexicon
    global _DEFAULT_BREAKS
    _DEFAULT_BREAKS = default_break_words
    if auto_join_subject_pronouns:
        poj_text = _auto_join_subject_pronouns(poj_text)
    flags = SandhiFlags(
        t1_to_t7=t1_to_t7,
        t2_to_target=t2_to_target,
        t3_to_t2=t3_to_t2,
        t4h_to_t2=t4h_to_t2,
        t4ptk_to_t8=t4ptk_to_t8,
        t5_to_target=t5_to_target,
        t7_to_t3=t7_to_t3,
        t8h_to_t3=t8h_to_t3,
        t8ptk_to_t4=t8ptk_to_t4,
        chit_lexical_t3=chit_lexical_t3,
        phrase_boundary=phrase_boundary,
        enclitic_handling=enclitic_handling,
        enclitic_protects_whole_head=enclitic_protects_whole_head,
        sandhi_after_double_dash=sandhi_after_double_dash,
        citation_t3_remap=citation_t3_remap,
        citation_t3_to=citation_t3_to,
        t2_target=t2_target,
        t5_target=t5_target,
        auto_join_subject_pronouns=auto_join_subject_pronouns,
    )
    parts = PHRASE_SPLIT_RE.split(poj_text)
    out = []
    for chunk in parts:
        if not chunk:
            continue
        if chunk[0] in PHRASE_PUNCT:
            out.append(chunk)
        else:
            out.append(_process_phrase(chunk, flags))
    result = ''.join(out)
    # v8: strip manual-break markers and collapse the surrounding
    # whitespace.  ` | ` -> ` `, then any runs of spaces collapse.
    result = re.sub(r'\s*\|\s*', ' ', result)
    result = re.sub(r'  +', ' ', result)
    return result


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    cases = [
        ("Guá beh tńg-khì--ah.",       "tńg before -- keeps citation; --ah neutral"),
        ("Lí tsia̍h-pá--bē?",          "tsia̍h non-final (T8 -h -> T3 grave drop h); pá keeps; --bē neutral"),
        ("Kin-á-ji̍t thinn-khì tsiok hó.", "Kin(T1)->T7, á(T2)->t2_target; ji̍t last keeps; thinn(T1)->T7, khì last keeps; tsiok one-syl; hó one-syl"),
        ("Lí khì tó-uī?",              "Lí, khì one-syl; tó(T2)->t2_target; uī last keeps"),
        ("To̍h-siā lí.",                "To̍h(T8 -h -> T3 drop h); siā last keeps; lí one-syl"),
    ]
    print("-- default flags (standard TW sandhi: t2->1, t5->7, citation_t3_remap=False) --")
    for c, remark in cases:
        print(f"  {c!r} -> {apply_sandhi(c)!r}    [{remark}]")
    print('\n-- with t2_target=3 (legacy r4-model quirk; retired) --')
    for c, _ in cases:
        print(f"  {c!r} -> {apply_sandhi(c, t2_target=3)!r}")
    print('\n-- with citation_t3_remap=True (v2 calibration; known r4 e17 regression) --')
    for c, _ in cases:
        print(f"  {c!r} -> {apply_sandhi(c, citation_t3_remap=True)!r}")
    print('\n-- with phrase_boundary=False (every syllable sandhis) --')
    for c, _ in cases:
        print(f"  {c!r} -> {apply_sandhi(c, phrase_boundary=False)!r}")
