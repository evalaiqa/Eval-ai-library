"""Supported languages and the language-dependent data used by the metrics.

The list of supported languages lives here and nowhere else. Every table in
this package (stop words, refusal phrases, non-claim phrases, reason
templates) has exactly one entry per code in :data:`SUPPORTED_LANGUAGES`,
which ``tests/test_languages.py`` checks.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from eval_lib.languages.text import (
    WORD_BOUNDARY,
    compile_phrase_patterns,
    content_tokens,
    detect_language,
    fold_pattern,
    is_cjk,
    normalize,
    words,
)

# ISO 639-1 codes, in the order of the 0.8.5 specification.
SUPPORTED_LANGUAGES: Tuple[str, ...] = (
    "en",  # English
    "zh",  # Chinese
    "hi",  # Hindi
    "es",  # Spanish
    "fr",  # French
    "ar",  # Arabic
    "bn",  # Bengali
    "pt",  # Portuguese
    "ru",  # Russian
    "ur",  # Urdu
    "id",  # Indonesian
    "de",  # German
    "ja",  # Japanese
    "tr",  # Turkish
    "ko",  # Korean
    "vi",  # Vietnamese
    "it",  # Italian
    "fa",  # Persian
    "pl",  # Polish
    "uk",  # Ukrainian
)

LANGUAGE_NAMES: Dict[str, str] = {
    "en": "English",
    "zh": "Chinese",
    "hi": "Hindi",
    "es": "Spanish",
    "fr": "French",
    "ar": "Arabic",
    "bn": "Bengali",
    "pt": "Portuguese",
    "ru": "Russian",
    "ur": "Urdu",
    "id": "Indonesian",
    "de": "German",
    "ja": "Japanese",
    "tr": "Turkish",
    "ko": "Korean",
    "vi": "Vietnamese",
    "it": "Italian",
    "fa": "Persian",
    "pl": "Polish",
    "uk": "Ukrainian",
}


def phrases_for_all_languages(table: Dict[str, List[str]]) -> List[str]:
    """Concatenate a per-language phrase table in SUPPORTED_LANGUAGES order."""
    return [src for lang in SUPPORTED_LANGUAGES for src in table.get(lang, [])]


__all__ = [
    "SUPPORTED_LANGUAGES",
    "LANGUAGE_NAMES",
    "WORD_BOUNDARY",
    "compile_phrase_patterns",
    "content_tokens",
    "detect_language",
    "fold_pattern",
    "is_cjk",
    "normalize",
    "phrases_for_all_languages",
    "words",
]
