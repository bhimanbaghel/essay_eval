"""Linguistic feature computation matching Hou et al. (2025) / essay_eval/features.py.

Computes the 5 calibrated L3 features:
  - WORD_COUNT
  - SENTENCE_COUNT
  - LEMMA_COUNT
  - COMPLEX_WORDS_DC (via readability.getmeasures when available, with deterministic fallback)
  - HAPAX (types occurring exactly once in punctuation-stripped tokens)
"""

from __future__ import annotations

import os
import re
import string
import warnings
from collections import Counter
from typing import Any, Dict, List, Optional

from apo_asap.constants import DEFAULT_NLTK_DATA

if DEFAULT_NLTK_DATA.is_dir():
    os.environ.setdefault("NLTK_DATA", str(DEFAULT_NLTK_DATA))

_PUNCT_TRANS = str.maketrans("", "", string.punctuation)
_ENTITY_TAG_RE = re.compile(r"@(?:CAPS|PERSON|ORGANIZATION|LOCATION|DATE|TIME|MONEY|PERCENT|NUM|MONTH|DR|EMAIL)\d*\b")

# Common irregular verb/noun/adjective lemmas for fast deterministic fallback
_IRREGULAR_LEMMAS: Dict[str, str] = {
    "am": "be", "is": "be", "are": "be", "was": "be", "were": "be", "been": "be", "being": "be",
    "has": "have", "had": "have", "having": "have",
    "does": "do", "did": "do", "doing": "do", "done": "do",
    "went": "go", "goes": "go", "gone": "go", "going": "go",
    "saw": "see", "seen": "see", "sees": "see", "seeing": "see",
    "came": "come", "comes": "come", "coming": "come",
    "made": "make", "makes": "make", "making": "make",
    "took": "take", "taken": "take", "takes": "take", "taking": "take",
    "gave": "give", "given": "give", "gives": "give", "giving": "give",
    "got": "get", "gotten": "get", "gets": "get", "getting": "get",
    "knew": "know", "known": "know", "knows": "know", "knowing": "know",
    "thought": "think", "thinks": "think", "thinking": "think",
    "told": "tell", "tells": "tell", "telling": "tell",
    "said": "say", "says": "say", "saying": "say",
    "found": "find", "finds": "find", "finding": "find",
    "felt": "feel", "feels": "feel", "feeling": "feel",
    "kept": "keep", "keeps": "keep", "keeping": "keep",
    "held": "hold", "holds": "hold", "holding": "hold",
    "wrote": "write", "written": "write", "writes": "write", "writing": "write",
    "read": "read", "reads": "read", "reading": "read",
    "ran": "run", "runs": "run", "running": "run",
    "sat": "sit", "sits": "sit", "sitting": "sit",
    "stood": "stand", "stands": "stand", "standing": "stand",
    "children": "child", "people": "person", "men": "man", "women": "woman",
    "mice": "mouse", "teeth": "tooth", "feet": "foot", "geese": "goose",
    "better": "good", "best": "good", "worse": "bad", "worst": "bad",
    "more": "much", "most": "much", "less": "little", "least": "little",
}

_VOWELS = set("aeiouy")


def _simple_lemma(token: str) -> str:
    w = token.lower().strip()
    if not w:
        return ""
    if w in _IRREGULAR_LEMMAS:
        return _IRREGULAR_LEMMAS[w]
    if len(w) <= 3 or not w.isalpha():
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ied") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ves") and len(w) > 4:
        return w[:-3] + "f"
    if w.endswith("es") and len(w) > 4 and w[-3] in ("s", "x", "z") or w.endswith(("ches", "shes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        return w[:-1]
    if w.endswith("ing") and len(w) > 5:
        stem = w[:-3]
        if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in ("l", "s", "z"):
            stem = stem[:-1]
        return stem
    if w.endswith("ed") and len(w) > 4:
        stem = w[:-2]
        if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in ("l", "s", "z"):
            stem = stem[:-1]
        return stem
    return w


def _count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


_NLTK_READY: Optional[bool] = None
_READABILITY_MOD: Any = None
_READABILITY_CHECKED: bool = False


def _ensure_nltk() -> bool:
    global _NLTK_READY
    if _NLTK_READY is not None:
        return _NLTK_READY
    try:
        import nltk

        if DEFAULT_NLTK_DATA.is_dir() and str(DEFAULT_NLTK_DATA) not in nltk.data.path:
            nltk.data.path.insert(0, str(DEFAULT_NLTK_DATA))
        nltk.sent_tokenize("Hello world. Test sentence.")
        nltk.word_tokenize("Hello world")
        _NLTK_READY = True
    except Exception:
        _NLTK_READY = False
    return _NLTK_READY


def _get_readability():
    global _READABILITY_MOD, _READABILITY_CHECKED
    if _READABILITY_CHECKED:
        return _READABILITY_MOD
    _READABILITY_CHECKED = True
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            import readability
        _READABILITY_MOD = readability
    except Exception:
        _READABILITY_MOD = None
    return _READABILITY_MOD


def tokenize_words_nopunct(text: str) -> List[str]:
    """Match essay_eval/features.py: strip ASCII punctuation then tokenize."""
    cleaned = (text or "").translate(_PUNCT_TRANS)
    if _ensure_nltk():
        import nltk

        return [t for t in nltk.word_tokenize(cleaned) if t.strip()]
    return [t for t in cleaned.split() if t.strip()]


def count_sentences(text: str) -> int:
    """Match essay_eval/features.py: nltk.sent_tokenize with regex fallback."""
    t = (text or "").strip()
    if not t:
        return 0
    if _ensure_nltk():
        import nltk

        sents = [s for s in nltk.sent_tokenize(t) if s.strip()]
        return max(1, len(sents)) if sents else 0
    # Fallback sentence boundary splitter
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", t) if p.strip()]
    return max(1, len(parts))


def compute_complex_words_dc(text: str, tokens: Optional[List[str]] = None) -> int:
    """Compute Dale-Chall complex word count via readability.getmeasures with fallback."""
    t = (text or "").strip()
    if not t:
        return 0
    rb = _get_readability()
    if rb is not None:
        try:
            # readability.getmeasures expects non-empty alphabetic tokens
            measures = rb.getmeasures(t, lang="en")
            return int(measures["sentence info"]["complex_words_dc"])
        except Exception:
            pass
    toks = tokens if tokens is not None else tokenize_words_nopunct(t)
    return sum(1 for tok in toks if tok.isalpha() and _count_syllables(tok) >= 3)


def compute_ling_features(text: str) -> Dict[str, int]:
    """Compute the 5 Hou et al. (2025) linguistic features + @ENTITY tag count."""
    t = text or ""
    tokens = tokenize_words_nopunct(t)
    counts = Counter(tokens)
    word_count = len(tokens)
    hapax = sum(1 for c in counts.values() if c == 1)
    sentence_count = count_sentences(t)
    lemmas = {_simple_lemma(tok) for tok in tokens if _simple_lemma(tok)}
    lemma_count = len(lemmas)
    complex_dc = compute_complex_words_dc(t, tokens=tokens)
    entity_tags = len(_ENTITY_TAG_RE.findall(t))
    return {
        "WORD_COUNT": int(word_count),
        "SENTENCE_COUNT": int(sentence_count),
        "LEMMA_COUNT": int(lemma_count),
        "COMPLEX_WORDS_DC": int(complex_dc),
        "HAPAX": int(hapax),
        "ENTITY_TAG_COUNT": int(entity_tags),
    }


def classify_feature_band(value: float, q25: float, q50: float, q75: float) -> str:
    """Label a feature value against set-specific Split-4 quartiles."""
    if value <= q25:
        return "Q1 (low)"
    if value <= q50:
        return "Q2 (below-median)"
    if value <= q75:
        return "Q3 (above-median)"
    return "Q4 (high)"


def format_ling_feature_block(
    feats: Dict[str, int],
    set_calib: Dict[str, Any],
) -> str:
    """Format calibrated linguistic features for L3_expert user prompts."""
    lines = ["CALIBRATED LINGUISTIC FEATURES (contextualized against held-out dev quartile bands for this prompt):"]
    feat_order = (
        ("WORD_COUNT", "Word count"),
        ("SENTENCE_COUNT", "Sentence count"),
        ("LEMMA_COUNT", "Unique lemmas"),
        ("COMPLEX_WORDS_DC", "Dale-Chall complex words"),
        ("HAPAX", "Hapax legomena (words used once)"),
    )
    feat_stats = set_calib.get("features", {})
    for key, label in feat_order:
        val = int(feats.get(key, 0))
        st = feat_stats.get(key, {})
        q25 = float(st.get("q25", 0.0))
        q50 = float(st.get("q50", 0.0))
        q75 = float(st.get("q75", 0.0))
        band = classify_feature_band(val, q25, q50, q75)
        lines.append(
            f"  - {label} ({key}): {val} [{band}; dev quartiles Q1={q25:.0f}, median={q50:.0f}, Q3={q75:.0f}]"
        )
    ent_n = int(feats.get("ENTITY_TAG_COUNT", 0))
    if ent_n > 0:
        lines.append(
            f"  - Anonymization placeholders (@CAPS/@PERSON/@NUM/etc.): {ent_n} (official redactions — NOT errors)"
        )
    return "\n".join(lines)
