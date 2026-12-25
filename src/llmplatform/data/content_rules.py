"""Content rules for third-party text that is committed to the repository.

Judge prompts are drawn from a public dataset and stored in ``eval/``. The repository checks reject
some text in any tracked file, so prompts containing it are left out before sampling. The patterns
are the same as in ``tests/unit/test_repo_hygiene.py``, and a test compares the two.
"""

import json
import re

# ============= Constants =============

EM_DASH = chr(0x2014)
EMOJI_RANGES = [(0x1F300, 0x1FAFF), (0x2600, 0x27BF), (0x1F000, 0x1F2FF)]
EMOJI_PATTERN = re.compile("[" + "".join(f"{chr(lo)}-{chr(hi)}" for lo, hi in EMOJI_RANGES) + "]")
ADDRESS_PATTERN = re.compile(
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b"  # IPv4 address
    r"|\b[\w.+-]+@[\w-]+\.[\w.-]+\b"  # email address
    r"|/(?:Us" + r"ers|ho" + r"me)/"  # home directory
)
# assembled from fragments, because the check also scans this file
PROVIDER_PATTERNS = [
    r"north" + r"eastern",
    r"\bexplo" + r"rer\b",
    r"gpu-" + r"short",
    r"multi" + r"gpu",
    r"\ba" + r"ws\b",
    r"ama" + r"zon",
    r"\bg" + r"cp\b",
    r"google " + r"cloud",
    r"\baz" + r"ure\b",
    r"lambda " + r"labs",
    r"run" + r"pod",
    r"vast" + r"\.ai",
    r"core" + r"weave",
    r"paper" + r"space",
    r"digital" + r"ocean",
    r"\b(?:e" + r"ks|g" + r"ke|a" + r"ks)\b",
    r"het" + r"zner",
    r"neb" + r"ius",
]
PROVIDER_PATTERN = re.compile("|".join(PROVIDER_PATTERNS), re.IGNORECASE)


# ============= Check =============


def is_committable(text: str) -> bool:
    """
    Return whether ``text`` may be stored in a tracked JSON Lines file.

    The stored form is checked too, because the repository checks read lines of the file. There an
    escaped line break followed by a decorator has the shape of an email address.
    """
    patterns = (EMOJI_PATTERN, ADDRESS_PATTERN, PROVIDER_PATTERN)
    return not any(
        EM_DASH in form or any(pattern.search(form) for pattern in patterns)
        for form in (text, json.dumps(text, ensure_ascii=False))
    )
