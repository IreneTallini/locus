import math
import re
import string
from collections import Counter


def _stopwords() -> frozenset[str]:
    import nltk
    from nltk.corpus import stopwords

    try:
        words = stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = stopwords.words("english")
    return frozenset(words)


_PUNCT_PATTERN = re.compile(
    r"[" + re.escape(string.punctuation) + r"‘’“”—–…]+"
)


def simple_tokenize(text: str) -> list[str]:
    """Lowercase, replace punctuation with spaces, split on whitespace."""
    assert isinstance(text, str), f"text must be str, got {type(text)}"
    return _PUNCT_PATTERN.sub(" ", text.lower()).split()


def count_words(texts: list[str]) -> Counter:
    assert isinstance(texts, list), f"texts must be list, got {type(texts)}"
    counter: Counter = Counter()
    for text in texts:
        counter.update(simple_tokenize(text))
    return counter


def compute_word_probabilities(counts: Counter, vocab: set[str], alpha: float = 0.01) -> dict[str, float]:
    """Dirichlet-smoothed unigram probabilities P(w) = (count(w) + alpha) / (total + alpha |V|)."""
    assert alpha > 0, f"alpha must be positive, got {alpha}"
    assert len(vocab) > 0, "vocab cannot be empty"
    total = sum(counts.values())
    return {w: (counts.get(w, 0) + alpha) / (total + alpha * len(vocab)) for w in vocab}


def compute_kl_divergence_scores(p_src: dict[str, float], p_dst: dict[str, float]) -> dict[str, float]:
    """Pointwise KL contribution of every word: p_S(w) log(p_S(w) / p_D(w))."""
    assert set(p_src.keys()) == set(p_dst.keys()), "p_src and p_dst must have the same keys"
    scores = {}
    for word, p_s in p_src.items():
        p_d = p_dst[word]
        assert p_s > 0 and p_d > 0, (word, p_s, p_d)
        scores[word] = p_s * math.log(p_s / p_d)
    return scores


def extract_top_k_words(
    kl_scores: dict[str, float],
    k: int,
    min_count: int = 2,
    src_counts: Counter | None = None,
    filter_stopwords: bool = True,
    min_word_length: int = 2,
) -> list[str]:
    """Top-k words by KL score, after dropping words below `min_count` occurrences in the
    source corpus (when `src_counts` is given), stopwords and words shorter than
    `min_word_length`."""
    assert k > 0, f"k must be positive, got {k}"
    assert min_word_length >= 1, f"min_word_length must be >= 1, got {min_word_length}"
    scores = dict(kl_scores)
    if src_counts is not None:
        assert min_count >= 0, f"min_count must be non-negative, got {min_count}"
        scores = {w: s for w, s in scores.items() if src_counts.get(w, 0) >= min_count}
    if filter_stopwords:
        stop = _stopwords()
        scores = {w: s for w, s in scores.items() if w not in stop}
    scores = {w: s for w, s in scores.items() if len(w) >= min_word_length}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [w for w, _ in ranked[:k]]
