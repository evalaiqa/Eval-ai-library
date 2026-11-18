"""Optional word-form folding (stemming) via the Snowball stemmers.

``snowballstemmer`` is a small pure-Python package installed with
``pip install eval-ai-library[stemming]``. It is imported lazily, only when a
caller asks for a stemmer. Languages without a Snowball algorithm (Chinese,
Japanese, Korean, Vietnamese, Bengali, Urdu, Persian, ... depending on the
installed version) get ``None`` and are compared as they are.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, Optional

# ISO code -> Snowball algorithm name. Only the names the installed
# snowballstemmer actually provides are used (checked at runtime).
_SNOWBALL_NAMES = {
    "en": "english",
    "es": "spanish",
    "fr": "french",
    "pt": "portuguese",
    "ru": "russian",
    "de": "german",
    "it": "italian",
    "tr": "turkish",
    "id": "indonesian",
    "ar": "arabic",
    "hi": "hindi",
    "pl": "polish",
    "uk": "ukrainian",
}

_INSTALL_HINT = (
    "Stemming needs the 'snowballstemmer' package. "
    "Install it with: pip install eval-ai-library[stemming]"
)


def _module():
    try:
        import snowballstemmer
    except ImportError as e:  # pragma: no cover - exercised via monkeypatch in tests
        raise ImportError(_INSTALL_HINT) from e
    return snowballstemmer


def stemming_languages() -> frozenset:
    """Supported language codes that the installed snowballstemmer can stem."""
    available = set(_module().algorithms())
    return frozenset(code for code, name in _SNOWBALL_NAMES.items() if name in available)


@lru_cache(maxsize=None)
def get_stemmer(lang: Optional[str]) -> Optional[Callable[[str], str]]:
    """A ``word -> stem`` function for *lang*, or ``None`` if there is none.

    Raises ImportError (with an install hint) when snowballstemmer is missing.
    """
    module = _module()
    name = _SNOWBALL_NAMES.get(lang or "")
    if not name or name not in module.algorithms():
        return None
    return module.stemmer(name).stemWord
