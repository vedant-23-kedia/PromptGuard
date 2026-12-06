"""Input normalization.

Everything downstream (rules, digests, span offsets) operates on the normalized
text, so normalization must be deterministic and versioned.
"""

from __future__ import annotations

import re
import unicodedata

NORMALIZER_VERSION = "1"

# Zero-width and bidi-control characters often used to hide instructions,
# given as numeric code point ranges so this file stays plain ASCII.
_INVISIBLE_RANGES = (
    (0x200B, 0x200F),  # zero-width space/joiners, LRM/RLM
    (0x202A, 0x202E),  # bidi embedding/override controls
    (0x2060, 0x2064),  # word joiner and invisible operators
    (0xFEFF, 0xFEFF),  # zero-width no-break space / BOM
)
_STRIP = {cp: None for lo, hi in _INVISIBLE_RANGES for cp in range(lo, hi + 1)}
_WHITESPACE = re.compile(r"[ \t\r\f\v]+")


def normalize(text: str) -> str:
    """NFKC-normalize, strip invisible characters, and collapse runs of blanks.

    Newlines are kept (some rules use them as sentence boundaries).
    """
    text = unicodedata.normalize("NFKC", text).translate(_STRIP)
    text = _WHITESPACE.sub(" ", text)
    return text.strip()
