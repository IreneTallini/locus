#!/usr/bin/env python3
"""Build the 20k-row lead-first Wikipedia CSV the perplexity evaluation scores.

Each row is one article from its first character, so the 50-token window scored by
`locus/utils/perplexity.py` sees an article opening. Source: one Parquet shard of
wikimedia/wikipedia 20231101.en:

    hf download wikimedia/wikipedia --repo-type dataset \\
        --include "20231101.en/train-00000-of-00041.parquet" --local-dir <dir>
    python scripts/build_wikipedia_leadfirst.py \\
        --parquet <dir>/20231101.en/train-00000-of-00041.parquet --output $DATA_DIR/wikipedia_leadfirst.csv

Output schema `,text,concept` (concept == "wikipedia"), rows shuffled with seed 42; the
evaluation reads the odd rows as the test half (`eval.ppl.split=test`). The paper's corpus has
md5 EXPECTED_MD5.
"""
import argparse
import hashlib
import os
import random
from pathlib import Path

import pandas as pd

EXPECTED_MD5 = "8e333f20a0033b5d8b70ef91a33a7501"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True, help="train-00000-of-00041.parquet of wikimedia/wikipedia 20231101.en")
    ap.add_argument("--output", required=True)
    ap.add_argument("--num-rows", type=int, default=20000)
    ap.add_argument("--min-words", type=int, default=60, help="drop shorter articles (the PPL needs > 50 tokens)")
    ap.add_argument("--max-chars", type=int, default=2000, help="cut longer articles (only the first 50 tokens are scored)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_parquet(os.path.expanduser(args.parquet), columns=["id", "title", "text"])
    df = df.drop_duplicates("id").drop_duplicates("text")
    rows = [(i, t.strip()) for i, t in zip(df.id.tolist(), df.text.tolist())]
    rows = [(i, t) for i, t in rows if len(t.split()) >= args.min_words]
    print(f"{len(df)} articles in shard, {len(rows)} with >= {args.min_words} words")
    assert len(rows) >= args.num_rows
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.num_rows]
    assert len({i for i, _ in rows}) == args.num_rows

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    assert not out.exists(), f"{out} exists; refusing to overwrite"
    pd.DataFrame({"text": [t[: args.max_chars] for _, t in rows], "concept": "wikipedia"}).to_csv(out)

    chk = pd.read_csv(out, index_col=0)
    assert len(chk) == args.num_rows and len(chk.iloc[0::2]) == len(chk.iloc[1::2])
    assert not (set(chk.text.iloc[0::2]) & set(chk.text.iloc[1::2]))
    md5 = hashlib.md5(out.read_bytes()).hexdigest()
    print(f"wrote {out} md5={md5} rows={len(chk)} mean_words={chk.text.str.split().str.len().mean():.0f}")
    if md5 != EXPECTED_MD5:
        print(f"WARNING: md5 differs from the paper's corpus ({EXPECTED_MD5})")


if __name__ == "__main__":
    main()
