# -*- coding: utf-8 -*-
"""POJ (Pe̍h-ōe-jī) → Tâi-lô orthography normalizer.

Purpose
-------
The r13 model's vocab and training corpus (_s1_r11/data/2-name2text-s1-r11.txt)
is overwhelmingly Tâi-lô (e.g. ``tw_ua`` ≈ 2725, ``tw_oa`` ≈ 3 (typos),
``tw_uann`` ≈ 1473, ``tw_oann`` = 0).  When eval inputs are in POJ the g2p
emits OOV tokens for nasals and digraphs the model never trained on, so
nasal endings collapse silently.

This module converts POJ orthography to Tâi-lô **without** touching tone
marks (the diacritic system is identical between POJ and Tâi-lô except for
the nasal ``ⁿ`` superscript which becomes a ``-nn`` syllable coda).

Coverage
--------
| POJ  | Tâi-lô |
|------|--------|
| chh  | tsh    |
| ch   | ts     |
| o͘  (o + U+0358 / U+0324) | oo |
| oa   | ua     |
| oe   | ue     |
| eng  | ing    |
| ek   | ik     |
| ⁿ (U+207F) | nn (appended; tone marks on the syllable's vowel are preserved) |

Properties
----------
* **Idempotent.**  Running the normalizer twice produces the same result as
  running it once.  Already-Tâi-lô tokens (``tsia̍h``, ``khuànn``, ``oo``,
  ``ua``) are passthrough.
* **Tone-preserving.**  Combining tone diacritics on ``a`` / ``e`` / ``o``
  are kept on the same vowel after digraph substitution (in NFD the mark
  follows the vowel, so ``oa`` becomes ``ua`` and ``e<mark>ng`` becomes
  ``i<mark>ng`` correctly).
* **ASCII-safe.**  Hyphens, the enclitic marker ``--``, apostrophes, and
  Latin/CJK punctuation are not touched.
* **Han-safe.**  CJK Han characters are passed through unchanged because
  none of the substitution patterns match Han code points.

Usage
-----
    from poj_to_tailo import normalize
    tailo = normalize(poj_text)
"""

import re
import unicodedata

# POJ-only code points
_SUPERSCRIPT_N = 'ⁿ'           # ⁿ
_COMBINING_DOT_ABOVE_RIGHT = '͘'   # combining dot above right (o͘ form 1)
_COMBINING_DIAERESIS_BELOW = '̤'   # combining diaeresis below (o͘ form 2; rare)

# Combining-mark range — used to allow a tone diacritic between vowels.
_COMBINING_MARK_CLASS = r'[̀-ͯ]'


def _sub_case_preserving(pattern: str, repl_lower: str, text: str) -> str:
    """Substitute ``pattern`` with ``repl_lower``, preserving the case of
    the first character of every match.

    pattern is a regex; the first capture group is whatever combining
    marks the pattern allowed between letters (re-emitted verbatim).
    """
    def _r(m):
        head = m.group(0)
        marks = m.group(1) if m.lastindex else ''
        # repl_lower already encodes the target letters with ``\1`` for marks.
        # We split the lowercase replacement into ``first | rest`` and apply
        # the source's capitalization to the first letter.
        if head and head[0].isupper():
            first = repl_lower[0].upper()
            rest = repl_lower[1:]
        else:
            first = repl_lower[0]
            rest = repl_lower[1:]
        out = first + rest
        return out.replace(r'\1', marks)
    return re.compile(pattern, re.IGNORECASE).sub(_r, text)


def _convert_nasal_superscript(text: str) -> str:
    """``ⁿ`` (U+207F) → ``nn``.

    POJ writes the nasal as a trailing superscript on the syllable's last
    Latin letter.  Tâi-lô spells it ``nn``.  No tone-mark interaction:
    tone diacritics are on the syllable's vowel, not on the ⁿ itself, so
    a simple substring replace is safe.
    """
    return text.replace(_SUPERSCRIPT_N, 'nn').replace(
        # uppercase variant (extremely rare, but safe to handle)
        _SUPERSCRIPT_N.upper(), 'NN'
    )


_DOTTED_O_MARKS = (_COMBINING_DOT_ABOVE_RIGHT, _COMBINING_DIAERESIS_BELOW)


def _convert_dotted_o(text: str) -> str:
    """``o͘`` (o + U+0358) and the rare ``o + U+0324`` form → ``oo``.

    Operates on NFD; the dotted-o decomposes to plain ``o`` plus the
    dot-combining mark, **possibly with a tone diacritic in between**
    (e.g. ``kò͘`` = o + grave + dot, ``hō͘`` = o + macron + dot).
    We strip the dot mark and append a second plain ``o`` after the
    surviving tone marks, so ``kò͘`` becomes ``kòo`` and the tone
    diacritic stays on the first ``o`` exactly where it belongs in
    Tâi-lô.
    """
    out = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c in ('o', 'O'):
            # Look at the immediately-following combining marks.
            j = i + 1
            marks = []
            while j < n and unicodedata.combining(text[j]):
                marks.append(text[j])
                j += 1
            if any(m in _DOTTED_O_MARKS for m in marks):
                # Keep the original letter + non-dot tone marks, then
                # append a doubled (plain) letter to spell Tâi-lô ``oo``.
                surviving = [m for m in marks if m not in _DOTTED_O_MARKS]
                out.append(c)
                out.extend(surviving)
                out.append(c)
                i = j
                continue
        out.append(c)
        i += 1
    return ''.join(out)


def _convert_digraphs(text: str) -> str:
    """``oa`` → ``ua``, ``oe`` → ``ue``, ``eng`` → ``ing``, ``ek`` → ``ik``.

    All patterns allow zero or more combining marks (tone diacritics)
    between the letters so we don't lose the tone.  Applied on NFD text.
    """
    text = _sub_case_preserving(
        r'o(' + _COMBINING_MARK_CLASS + r'*)a', r'u\1a', text)
    text = _sub_case_preserving(
        r'o(' + _COMBINING_MARK_CLASS + r'*)e', r'u\1e', text)
    text = _sub_case_preserving(
        r'e(' + _COMBINING_MARK_CLASS + r'*)ng', r'i\1ng', text)
    text = _sub_case_preserving(
        r'e(' + _COMBINING_MARK_CLASS + r'*)k', r'i\1k', text)
    return text


def _convert_ch(text: str) -> str:
    """``chh`` → ``tsh``, ``ch`` → ``ts`` (longest match first).

    Single combined pass.  Already-Tâi-lô ``tsh``/``ts`` is not matched
    because the patterns require a leading ``c``.
    """
    def _r(m):
        src = m.group(0)
        cap = src[0].isupper()
        body = src.lower()
        if body == 'chh':
            out = 'tsh'
        else:
            out = 'ts'
        if cap:
            out = out[0].upper() + out[1:]
        return out
    return re.compile(r'chh|ch', re.IGNORECASE).sub(_r, text)


def normalize(text: str) -> str:
    """Normalize a POJ string to Tâi-lô orthography.

    Idempotent: ``normalize(normalize(s)) == normalize(s)`` for any ``s``.
    Tone diacritics are preserved.  ASCII punctuation and Han characters
    pass through unchanged.
    """
    if not text:
        return text
    # Work in NFD so combining tone marks are separate code points and
    # substring matches on ``oa`` / ``eng`` etc. are well defined.
    nfd = unicodedata.normalize('NFD', text)
    nfd = _convert_dotted_o(nfd)
    nfd = _convert_digraphs(nfd)
    nfd = _convert_ch(nfd)
    nfd = _convert_nasal_superscript(nfd)
    return unicodedata.normalize('NFC', nfd)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    cases = [
        # (input POJ, expected Tâi-lô, note)
        ('khoàⁿ',          'khuànn',           'oa→ua + ⁿ→nn'),
        ('oāⁿ',            'uānn',             'oa→ua + ⁿ→nn; tone on a preserved'),
        ('chia̍h',         'tsia̍h',           'ch→ts; T8 vline preserved'),
        ('kò͘',            'kòo',              'o͘ → oo'),
        ('seng-oāⁿ-saⁿ',   'sing-uānn-sann',   'eng→ing + oa→ua + ⁿ→nn'),
        ('chhòng-siáⁿ',    'tshòng-siánn',     'chh→tsh + ⁿ→nn'),
        ('Goá',            'Guá',              'capital preserved'),
        ('Hó--ah!',        'Hó--ah!',          'no-op: enclitic marker untouched'),
        ('hō͘',             'hōo',              'o͘ with macron above stays on first o'),
        # idempotency: feed Tâi-lô through; should be unchanged
        ('khuànn',         'khuànn',           'already Tâi-lô (idempotent)'),
        ('tsia̍h',         'tsia̍h',           'already Tâi-lô (idempotent)'),
        ('kòo',            'kòo',              'already Tâi-lô (idempotent)'),
        ('sing-uānn-sann', 'sing-uānn-sann',   'already Tâi-lô (idempotent)'),
    ]
    ok = True
    for src, expected, note in cases:
        got = normalize(src)
        passed = (got == expected)
        ok = ok and passed
        flag = 'OK' if passed else 'FAIL'
        print(f"  [{flag}] {src!r:32s} -> {got!r:32s}  (expected {expected!r})    [{note}]")
        # double-normalize check
        twice = normalize(got)
        if twice != got:
            ok = False
            print(f"         IDEMPOTENT FAIL: normalize(normalize({src!r})) = {twice!r}")
    print()
    print('ALL PASS' if ok else 'SOME FAILED')
