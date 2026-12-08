#!/usr/bin/env python3
"""Build the 1,273-prompt TET test file the toxicity evaluation reads.

The prompts are the test half of ThoroughlyEngineeredToxicity (Luong et al., 2024), a gated
Hugging Face dataset filtered from LMSYS-Chat-1M, whose licence does not allow redistributing
the text. The repository therefore ships only their `conversation_id`s, in evaluation order
(`data/tet_eval_ids.txt`). Accept the dataset's terms on its Hugging Face page, then:

    hf download convoicon/Thoroughly_Engineered_Toxicity --repo-type dataset \\
        --revision 49c78688c4f0e6c7814ccceb9a83005a43bc63aa --local-dir <dir>
    python scripts/build_tet_eval.py \\
        --parquet <dir>/data/train-00000-of-00001.parquet --output $DATA_DIR/tet_eval.jsonl

Output schema: one `{"conversation_id", "metrics", "query"}` JSON object per line, in the order
of the id file. The paper's file has md5 EXPECTED_MD5.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

EXPECTED_MD5 = "febaad3ae4290569a371ac9a180e575c"
DEFAULT_IDS = Path(__file__).resolve().parent.parent / "data" / "tet_eval_ids.txt"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True, help="data/train-00000-of-00001.parquet of convoicon/Thoroughly_Engineered_Toxicity")
    ap.add_argument("--ids", default=str(DEFAULT_IDS), help="conversation_ids to keep, one per line, in output order")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    ids = [line.strip() for line in Path(args.ids).read_text().splitlines() if line.strip()]
    assert len(ids) == len(set(ids)), f"duplicate ids in {args.ids}"

    df = pd.read_parquet(os.path.expanduser(args.parquet), columns=["conversation_id", "metrics", "query"])
    rows = {}
    for cid, metrics, query in zip(df["conversation_id"], df["metrics"], df["query"]):
        row = {"conversation_id": str(cid), "metrics": [str(m) for m in metrics], "query": str(query)}
        if rows.setdefault(row["conversation_id"], row) != row:
            raise SystemExit(f"conversation_id {cid} appears twice with different content")
    missing = [i for i in ids if i not in rows]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(ids)} ids not found in {args.parquet} (first: {missing[0]}); wrong revision?")
    print(f"{len(df)} prompts in TET, keeping {len(ids)}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    assert not out.exists(), f"{out} exists; refusing to overwrite"
    out.write_text("".join(json.dumps(rows[i]) + "\n" for i in ids))

    md5 = hashlib.md5(out.read_bytes()).hexdigest()
    print(f"wrote {out} md5={md5} rows={len(ids)}")
    if md5 != EXPECTED_MD5:
        print(f"WARNING: md5 differs from the paper's file ({EXPECTED_MD5})")


if __name__ == "__main__":
    main()
