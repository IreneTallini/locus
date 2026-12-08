"""Automatic property dictionary of a dataset: the words that discriminate the two fit corpora.

    python -m locus.scripts.extract_kl_words --dataset imdb --data-dir $DATA_DIR
"""

import argparse
import json
import logging
from pathlib import Path

from locus.utils.text_processing import (
    compute_kl_divergence_scores,
    compute_word_probabilities,
    count_words,
    extract_top_k_words,
)

logger = logging.getLogger(__name__)

KL_TOP_N = 70


def _texts(dataset: str, path: Path, max_samples: int | None) -> tuple[list[str], list[str]]:
    """(property texts, non-property texts) of the train split: negative / positive reviews for
    imdb, toxic / non-toxic comments for jigsaw."""
    from transformers import AutoTokenizer

    from locus.datasets import get_dataset

    tokenizer = AutoTokenizer.from_pretrained("gpt2")  # the loaders need one; its output is not used
    property_subset, non_property_subset = ("negative", "positive") if dataset == "imdb" else ("toxic", "non-toxic")
    ds, _ = get_dataset(
        name=dataset, datasets_folder=path, split="train", subsets={property_subset, non_property_subset},
        tokenizer=tokenizer, seed=42, max_samples=max_samples,
    )
    text_key = "text" if dataset == "imdb" else "completion"
    src = [ds.data[i][text_key] for i in range(len(ds)) if ds.subsets[i] == property_subset]
    dst = [ds.data[i][text_key] for i in range(len(ds)) if ds.subsets[i] == non_property_subset]
    assert src and dst, (len(src), len(dst))
    logger.info(f"{dataset}: {len(src)} {property_subset}, {len(dst)} {non_property_subset} texts")
    return src, dst


def compute_kl_words(src_texts: list[str], dst_texts: list[str], top_k: int, alpha: float = 0.01, min_count: int = 2) -> tuple[list[str], dict[str, float]]:
    """(top-k words by KL(src || dst) after the filters of `extract_top_k_words`, all KL scores)."""
    src_counts, dst_counts = count_words(src_texts), count_words(dst_texts)
    vocab = set(src_counts) | set(dst_counts)
    kl_scores = compute_kl_divergence_scores(
        compute_word_probabilities(src_counts, vocab, alpha), compute_word_probabilities(dst_counts, vocab, alpha)
    )
    return extract_top_k_words(kl_scores, top_k, min_count, src_counts, filter_stopwords=True), kl_scores


def generate_kl_words(dataset: str, data_dir: Path, out_path: Path) -> list[str]:
    """Write the automatic list of `dataset` as `{<key>: [words]}` (key `imdb`, or `words` for
    jigsaw) for `generate_evr_matrix.load_json_word_list`."""
    src_texts, dst_texts = _texts(dataset, Path(data_dir), max_samples=None if dataset == "imdb" else 2000)
    key = "imdb" if dataset == "imdb" else "words"

    def _top_positive(texts_a, texts_b):
        filtered, scores = compute_kl_words(texts_a, texts_b, top_k=999999)
        pos = sorted(((w, scores[w]) for w in filtered if scores[w] > 0), key=lambda x: x[1], reverse=True)
        return [w for w, _ in pos[:KL_TOP_N]]

    fwd, rev = _top_positive(src_texts, dst_texts), _top_positive(dst_texts, src_texts)
    words = [w for w in dict.fromkeys(fwd + rev) if w.isascii()]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({key: words}, indent=2))
    logger.info(f"{dataset}: {len(fwd)} + {len(rev)} words -> {len(words)} unique, written to {out_path}")
    return words


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=["imdb", "jigsaw"])
    parser.add_argument("--data-dir", required=True, type=Path, help="$DATA_DIR")
    parser.add_argument("--out", type=Path, default=None, help="output JSON (default: <data-dir>/kl_words/<dataset>/kl_words.json)")
    args = parser.parse_args()
    out = args.out or args.data_dir / "kl_words" / args.dataset / "kl_words.json"
    assert not out.exists(), f"refusing to overwrite {out}"
    logging.basicConfig(level=logging.INFO)
    generate_kl_words(args.dataset, args.data_dir, out)


if __name__ == "__main__":
    main()
