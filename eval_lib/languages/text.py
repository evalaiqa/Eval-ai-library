"""Language-neutral text normalisation, tokenisation and language detection.

Everything here is pure Python (``re`` + ``unicodedata``), no dependencies.

* :func:`normalize` folds the differences that do not change meaning when a
  quote is compared with its source: case, ё/е, typographic quotes and dashes,
  Arabic-script letter variants and diacritics, zero-width characters.
* :func:`words` returns runs of letters, combining marks and digits. Marks are
  part of the word on purpose: Python's ``\\w`` does not match the Devanagari
  and Bengali vowel signs, so ``\\w+`` would cut Hindi words apart.
* Chinese and Japanese have no spaces between words, so :func:`content_tokens`
  compares them by overlapping two-character sequences instead of words.
* :func:`detect_language` picks one of :data:`SUPPORTED_LANGUAGES` from the
  script and, within a script, from function-word overlap.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List, Optional, Set

# ── character folding ─────────────────────────────────────────────────────────

_FOLD: Dict[int, Optional[str]] = {}


def _map(chars: str, to: Optional[str]) -> None:
    for ch in chars:
        _FOLD[ord(ch)] = to


# Quotes and dashes: the judge often re-types them when quoting.
_map("«»„“”‟″〝〞＂「」『』", '"')
_map("‘’‚‛′‹›＇`´", "'")
_map("‐‑‒–—―−﹘﹣－", "-")
# Russian: ё is written as е in most texts.
_map("ё", "е")
# Turkish dotless i and the combining dot left by casefold("İ").
_map("ı", "i")
_map("̇", None)
# Invisible characters: soft hyphen, zero-width space/joiner, word joiner, BOM.
_map("­​‍⁠﻿", None)
# Zero-width non-joiner separates parts of one Persian word; treat as a space
# so "می‌خواهم" and "می خواهم" tokenise the same way.
_map("‌", " ")
# Arabic script: tatweel, harakat/tanwin, Quranic marks.
_map("ـ", None)
_map("".join(chr(c) for c in range(0x064B, 0x0660)), None)
_map("ٰ", None)
_map("".join(chr(c) for c in range(0x06D6, 0x06EE)), None)
# Arabic-script letter variants that are written interchangeably.
_map("أإآٱ", "ا")
_map("ىیۍې", "ي")
_map("ک", "ك")
_map("ة", "ه")
_map("ۀ", "ه")
_map("ؤ", "و")
_map("ئ", "ي")
_map("٫", ".")
_map("،", ",")

_WS = re.compile(r"\s+")


def fold_chars(text: str) -> str:
    """Apply only the character folding table (no case folding, no NFKC)."""
    return text.translate(_FOLD)


def normalize(text: str) -> str:
    """Normalise text for comparison: NFKC, casefold, character folding, spaces."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).casefold().translate(_FOLD)
    return _WS.sub(" ", text).strip()


def fold_pattern(source: str) -> str:
    """Fold a regex *source* the same way :func:`normalize` folds text.

    Only non-ASCII characters are touched (casefold + folding table), so regex
    syntax such as ``\\S`` or ``\\W`` is never lower-cased. ASCII letters are
    left to ``re.IGNORECASE``.
    """
    out = []
    for ch in source:
        if ord(ch) < 128:
            out.append(ch)
        else:
            out.append(unicodedata.normalize("NFKC", ch).casefold().translate(_FOLD))
    return "".join(out)


# ── scripts ───────────────────────────────────────────────────────────────────

# Combining marks used by the supported scripts (Python's \w misses them).
_MARKS = (
    "̀-ͯ"  # combining diacritics (Latin, Vietnamese leftovers)
    "҃-҉"  # Cyrillic
    "ؐ-ًؚ-ٰٟۖ-ۭ"  # Arabic
    "ऀ-ःऺ-ॏ॑-ॗॢॣ"  # Devanagari
    "ঁ-ঃ়-ৗৢৣ"  # Bengali
    "᪰-᫿᷀-᷿⃐-⃿︠-︯"
    "゙゚"  # Japanese voicing marks
)
# Han, kana and their extensions: scripts written without spaces.
_CJK = (
    "぀-ヿ"  # hiragana, katakana
    "ㇰ-ㇿ"  # katakana phonetic extensions
    "㐀-䶿"  # Han extension A
    "一-鿿"  # Han
    "豈-﫿"  # Han compatibility
    "\U00020000-\U0002ffff"  # Han extensions B-F
)
_CJK_RUN = re.compile(f"[{_CJK}]+")
_WORD = re.compile(rf"(?:[^\W_]|[{_MARKS}])+")
_HANGUL = re.compile(r"[가-힯ᄀ-ᇿ㄰-㆏]")

# One word character, counting combining marks (vowel signs) as part of words.
WORD_CHAR = rf"(?:[^\W_]|[{_MARKS}])"
# Unicode-aware replacement for ``\b``: Python's ``\b`` sees a boundary inside
# a Hindi word (between a consonant and its vowel sign) and none after it.
WORD_BOUNDARY = rf"(?:(?<!{WORD_CHAR})(?={WORD_CHAR})|(?<={WORD_CHAR})(?!{WORD_CHAR}))"


def compile_phrase_patterns(sources: Iterable[str]) -> List["re.Pattern[str]"]:
    """Compile regex sources meant to run on :func:`normalize`-d text.

    ``\\b`` in a source becomes :data:`WORD_BOUNDARY`, non-ASCII characters are
    folded like the text (:func:`fold_pattern`), matching is case-insensitive.
    """
    out = []
    for src in sources:
        src = fold_pattern(src).replace(r"\b", WORD_BOUNDARY)
        out.append(re.compile(src, re.IGNORECASE))
    return out


def is_cjk(ch: str) -> bool:
    """True for a Han or kana character (scripts written without spaces)."""
    return bool(_CJK_RUN.match(ch))


def cjk_runs(text: str) -> List[str]:
    """Maximal runs of Han/kana characters."""
    return _CJK_RUN.findall(text or "")


def words(text: str) -> List[str]:
    """Words of *text*: runs of letters, combining marks and digits.

    ``_`` and punctuation separate words. Han/kana runs are not words (they
    have no spaces); use :func:`cjk_runs` / :func:`content_tokens` for them.
    """
    return _WORD.findall(_CJK_RUN.sub(" ", text or ""))


def _min_len(word: str, min_len: int) -> int:
    # Korean nouns are often two syllables (배송, 환불); a syllable is a whole
    # character, so allow two-character Hangul words.
    return min(min_len, 2) if _HANGUL.search(word) else min_len


def content_tokens(text: str, min_len: int = 3) -> Set[str]:
    """Tokens used to compare a quote with its source text.

    Words of at least ``min_len`` characters (two for Hangul), plus overlapping
    character pairs of every Han/kana run (a lone character is kept as is).
    On lower-cased ASCII text this is exactly ``set(re.findall("[a-z0-9]{3,}"))``.
    """
    tokens = {w for w in words(text) if len(w) >= _min_len(w, min_len)}
    for run in cjk_runs(text):
        if len(run) == 1:
            tokens.add(run)
        else:
            tokens.update(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


# ── language detection ────────────────────────────────────────────────────────

_SCRIPT_RANGES = (
    ("latin", re.compile(r"[a-zA-ZÀ-ɏḀ-ỿ]")),
    ("cyrillic", re.compile(r"[Ѐ-ӿ]")),
    ("arabic", re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")),
    ("devanagari", re.compile(r"[ऀ-ॿ]")),
    ("bengali", re.compile(r"[ঀ-৿]")),
    ("han", re.compile(r"[㐀-䶿一-鿿豈-﫿\U00020000-\U0002ffff]")),
    ("kana", re.compile(r"[぀-ヿㇰ-ㇿ]")),
    ("hangul", _HANGUL),
)

# Letters that only one language of a script uses (checked on un-folded text).
_URDU_ONLY = set("ٹڈڑںےۓھہ")
_PERSIAN_HINTS = set("پچژگکی")
_UKRAINIAN_ONLY = set("іїєґ")
_RUSSIAN_ONLY = set("ыэъё")
# Letters typical of a Latin-script language. A letter shared by several
# languages (ö/ü: German and Turkish; ç: Turkish, French, Portuguese) counts
# for each of them, so function words decide between those.
_LATIN_HINTS = {
    "vi": set("ơưđạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ"),
    "pl": set("ąćęłńśźż"),
    "tr": set("ğışçöü̇"),  # U+0307: casefold("İ") leaves a combining dot
    "de": set("äöüß"),
    "es": set("ñ¿¡"),
    "pt": set("ãõç"),
    "fr": set("œèêëîïûùç"),
    "it": set("àèìòù"),
}

# Common one-word replies that are not function words but still tell the
# language apart ("Дякую!" vs "Спасибо!"). Used for detection only.
_DETECTION_EXTRA = {
    "en": {"thanks", "thank", "hello", "sorry", "please", "yes"},
    "ru": {"спасибо", "пожалуйста", "здравствуйте", "извините", "привет"},
    "uk": {"дякую", "будь", "ласка", "вітаю", "перепрошую", "привіт"},
    "es": {"gracias", "hola", "perdón", "lo", "siento"},
    "fr": {"merci", "bonjour", "désolé", "désolée"},
    "pt": {"obrigado", "obrigada", "olá", "desculpe"},
    "it": {"grazie", "ciao", "buongiorno", "scusa", "scusi", "entro", "sarà"},
    "de": {"danke", "hallo", "bitte", "entschuldigung"},
    "pl": {"dziękuję", "dzięki", "cześć", "przepraszam", "proszę"},
    "tr": {"teşekkürler", "teşekkür", "merhaba", "lütfen", "özür"},
    "id": {"terima", "kasih", "halo", "maaf", "silakan"},
    "vi": {"cảm", "ơn", "xin", "chào", "lỗi"},
}


def script_counts(text: str) -> Dict[str, int]:
    """Number of characters of each supported script in *text*."""
    counts = {name: 0 for name, _ in _SCRIPT_RANGES}
    for ch in text or "":
        if ch.isspace() or ch.isdigit():
            continue
        for name, rx in _SCRIPT_RANGES:
            if rx.match(ch):
                counts[name] += 1
                break
    return counts


def _function_word_hits(tokens: Iterable[str], langs: Iterable[str]) -> Dict[str, float]:
    from eval_lib.languages.stopwords import STOPWORDS

    toks = list(tokens)
    hits: Dict[str, float] = {}
    for lang in langs:
        extra = _DETECTION_EXTRA.get(lang, ())
        hits[lang] = sum(1 for t in toks if t in STOPWORDS[lang] or t in extra)
    return hits


def _best(scores: Dict[str, float], prefer: str) -> Optional[str]:
    if not scores:
        return None
    top = max(scores.values())
    if top <= 0:
        return None
    winners = [lang for lang, s in scores.items() if s == top]
    return prefer if prefer in winners else winners[0]


def detect_language(text: str) -> Optional[str]:
    """Best guess of the language of *text* among the supported languages.

    Returns an ISO 639-1 code from :data:`SUPPORTED_LANGUAGES`, or ``None``
    when the text has no letters or no function words to go by (callers fall
    back to English).
    """
    if not text or not text.strip():
        return None
    raw = unicodedata.normalize("NFKC", text).casefold()
    counts = script_counts(raw)
    if not any(counts.values()):
        return None
    # Japanese mixes Han with kana; any real amount of kana means Japanese.
    if counts["kana"] and counts["kana"] >= 0.1 * (counts["kana"] + counts["han"]):
        if counts["kana"] + counts["han"] >= max(counts.values()):
            return "ja"
    script = max(counts, key=lambda k: counts[k])
    if script == "han":
        return "zh"
    if script == "kana":
        return "ja"
    if script == "hangul":
        return "ko"
    if script == "devanagari":
        return "hi"
    if script == "bengali":
        return "bn"

    letters = set(raw)
    folded = normalize(text)
    toks = words(folded)
    if script == "arabic":
        if letters & _URDU_ONLY:
            return "ur"
        hits = _function_word_hits(toks, ("ar", "fa", "ur"))
        if letters & _PERSIAN_HINTS:
            hits["fa"] += 2
        return _best(hits, prefer="ar") or "ar"
    if script == "cyrillic":
        hits = _function_word_hits(toks, ("ru", "uk"))
        hits["uk"] += 2 * len(letters & _UKRAINIAN_ONLY)
        hits["ru"] += 2 * len(letters & _RUSSIAN_ONLY)
        return _best(hits, prefer="ru") or "ru"
    # Latin script. One-letter words ("a", "e", "o", "y", "i") are function
    # words in half of these languages, so they are no evidence on their own.
    latin = ("en", "es", "fr", "pt", "id", "de", "tr", "vi", "it", "pl")
    hits = _function_word_hits([t for t in toks if len(t) > 1], latin)
    english = hits["en"]
    for lang, hint in _LATIN_HINTS.items():
        n = len(letters & hint)
        if n:
            hits[lang] += 1.5 * n
    best = _best(hits, prefer="en")
    # A borrowed name ("Zürich", "São Paulo") must not flip an English text:
    # another language has to beat English by a clear margin.
    if best and best != "en" and english > 0 and hits[best] < english + 1:
        return "en"
    return best
