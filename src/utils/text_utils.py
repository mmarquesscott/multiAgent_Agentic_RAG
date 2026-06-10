
# src/utils/text_utils.py

import hashlib
import re

_RE_WS = re.compile(r"\s+")

def normalize_text(text: str) -> str:
    return " ".join(text.split())

def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def _norm(s: str) -> str:
    return _RE_WS.sub(" ", (s or "").strip())

def _tokens_from_attr(val) -> set[str]:
    """
    Turn class/id/aria-label values into searchable lowercase tokens.
    Handles strings, lists (class), etc.
    """
    if val is None:
        return set()
    if isinstance(val, (list, tuple)):
        s = " ".join(str(x) for x in val)
    else:
        s = str(val)
    s = s.replace("_", " ").replace("-", " ")
    return {t.lower() for t in re.findall(r"[a-zA-Z0-9]+", s)}