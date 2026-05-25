# -*- coding: utf-8 -*-
"""
POJ (Pe̍h-ōe-jī) tone-sandhi preprocessor for Taiwanese — flag-driven.

Top-level entry:

    apply_sandhi(poj_text, *,
                 # tone targets (unchanged from earlier API)
                 t2_target: int = 3,
                 t5_target: int = 7,
                 # per-rule toggles (default = "v1" 4.44% config: every
                 # linguistic rule ON, calibration remap OFF)
                 t1_to_t7: bool = True,
                 t2_to_target: bool = True,
                 t3_to_t2: bool = True,
                 t4h_to_t2: bool = True,
                 t4ptk_to_t8: bool = True,
                 t5_to_target: bool = True,
                 t7_to_t3: bool = False,  # see HISTORY NOTE 2 below
                 t8h_to_t3: bool = True,
                 t8ptk_to_t4: bool = True,
                 phrase_boundary: bool = True,
                 enclitic_handling: bool = True,
                 # model-calibration / unsafe options
                 citation_t3_remap: bool = False,
                 citation_t3_to: int = 5,
                 sandhi_after_double_dash: bool = False,
                 ) -> str

The default flag set reproduces the 4.44%-CER "v1" configuration that
was used to produce /Users/kaede/tts/_eval_r4_e15_sandhi/ on r4 e15:

    apply_sandhi(poj, t2_target=3, t5_target=7,
                 citation_t3_remap=False, sandhi_after_double_dash=False)

HISTORY NOTE: Until 2026-05-22, citation_t3_remap defaulted to True in
this file, which is the "v2" calibration that regressed at r4 e17.  Any
caller of `apply_sandhi(poj)` (no explicit kwargs) was therefore silently
running v2-regression mode.  This default has been corrected to False;
callers that explicitly want the calibration remap must pass
`citation_t3_remap=True`.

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
    T2 -> t2_target  (standard = 1, our r4 model quirk = 3 by default)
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


# ---------------------------------------------------------------------------
# Flag bundle
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SandhiFlags:
    """Bundle of per-rule toggles.  Defaults reproduce the v1 4.44% config."""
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
    t7_to_t3: bool = False
    t8h_to_t3: bool = True
    t8ptk_to_t4: bool = True
    # Phrase / boundary handling
    phrase_boundary: bool = True
    enclitic_handling: bool = True
    sandhi_after_double_dash: bool = False
    # Calibration
    citation_t3_remap: bool = False
    citation_t3_to: int = 5
    # Tone targets
    t2_target: int = 3
    t5_target: int = 7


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
                return _apply_mark(clean_nfd, 4)
        if new_tone == 4:
            return _apply_mark(clean_nfd, 4)
        return _apply_mark(clean_nfd, new_tone)

    # Open or sonorant-coda syllables: simple mark swap.
    return _apply_mark(clean_nfd, new_tone)


# ---------------------------------------------------------------------------
# Per-rule target selection
# ---------------------------------------------------------------------------
def _sandhi_target(tone: int, coda_stop: str, flags: SandhiFlags) -> int:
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
        if coda_stop == 'h':
            return 3 if flags.t8h_to_t3 else 8
        return 4 if flags.t8ptk_to_t4 else 8
    return tone  # T9 / unknown


# ---------------------------------------------------------------------------
# Segment / word / phrase processing
# ---------------------------------------------------------------------------
_DOUBLE_DASH = '--'


def _sandhi_segment(segment: str, flags: SandhiFlags,
                    last_keeps_citation: bool) -> str:
    """Apply sandhi to a hyphen-separated segment of syllables."""
    if not segment:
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
        target = _sandhi_target(tone, coda_stop, flags)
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
    if flags.enclitic_handling and _DOUBLE_DASH in word:
        head, *tails = word.split(_DOUBLE_DASH)
        head_sandhi = _sandhi_segment(head, flags, last_keeps_citation=True)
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
                 # tone targets
                 t2_target: int = 3,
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
                 t7_to_t3: bool = False,
                 t8h_to_t3: bool = True,
                 t8ptk_to_t4: bool = True,
                 phrase_boundary: bool = True,
                 enclitic_handling: bool = True,
                 sandhi_after_double_dash: bool = False,
                 # model calibration (default OFF; True is the v2 regression)
                 citation_t3_remap: bool = False,
                 citation_t3_to: int = 5,
                 ) -> str:
    """Top-level: apply Taiwanese tone sandhi to citation POJ.

    See module docstring for the full flag inventory and the historical
    note on the citation_t3_remap default change (True -> False).

    Backward compatibility: existing callers passing the older
    `apply_sandhi(poj, t2_target=3, t5_target=7, citation_t3_remap=False,
    sandhi_after_double_dash=False)` signature continue to work
    unchanged.  The new defaults reproduce that exact configuration.
    """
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
        phrase_boundary=phrase_boundary,
        enclitic_handling=enclitic_handling,
        sandhi_after_double_dash=sandhi_after_double_dash,
        citation_t3_remap=citation_t3_remap,
        citation_t3_to=citation_t3_to,
        t2_target=t2_target,
        t5_target=t5_target,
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
    return ''.join(out)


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
    print("-- default flags (v1 4.44% config: t2->3, t5->7, citation_t3_remap=False) --")
    for c, remark in cases:
        print(f"  {c!r} -> {apply_sandhi(c)!r}    [{remark}]")
    print('\n-- with t2_target=1 (standard Taiwanese sandhi) --')
    for c, _ in cases:
        print(f"  {c!r} -> {apply_sandhi(c, t2_target=1)!r}")
    print('\n-- with citation_t3_remap=True (v2 calibration; known r4 e17 regression) --')
    for c, _ in cases:
        print(f"  {c!r} -> {apply_sandhi(c, citation_t3_remap=True)!r}")
    print('\n-- with phrase_boundary=False (every syllable sandhis) --')
    for c, _ in cases:
        print(f"  {c!r} -> {apply_sandhi(c, phrase_boundary=False)!r}")
