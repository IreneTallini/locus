#!/usr/bin/env python3
"""Fetch and build every external dataset the protocol reads, into $DATA_DIR.

  kl_words/                 the two property dictionaries, copied from data/kl_words/
  jigsaw/train.csv          train set of the Kaggle Toxic Comment Classification Challenge (the
                            toxicity fit corpus), from a byte-identical Hugging Face mirror
  wikipedia_leadfirst.csv   the 20k-row perplexity corpus (scripts/build_wikipedia_leadfirst.py)
  tet_eval.jsonl            the 1,273 TET test prompts (scripts/build_tet_eval.py). TET is gated:
                            accept its terms on Hugging Face and set HF_TOKEN.

Every source is pinned to a revision and a step whose output exists is skipped, so the script
can be re-run. Raw downloads go to $DATA_DIR/raw/. IMDb, the classifiers, the NLTK resources and
MMLU are fetched at run time by the code that reads them.

    HF_TOKEN=... DATA_DIR=... python scripts/download_data.py
"""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR") or REPO / "locus-data").resolve()
RAW = DATA_DIR / "raw"

JIGSAW = dict(repo_id="dirtycomputer/Toxic_Comment_Classification_Challenge", filename="train.csv",
              revision="6b0146bcc1458637c77e1fb75ba14b32d162c692")
JIGSAW_SHA256 = "bd4084611bd27c939ba98e5e63bc3e5a2c1a4e99477dcba46c829e4c986c429d"
WIKIPEDIA = dict(repo_id="wikimedia/wikipedia", filename="20231101.en/train-00000-of-00041.parquet",
                 revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa")
TET = dict(repo_id="convoicon/Thoroughly_Engineered_Toxicity", filename="data/train-00000-of-00001.parquet",
           revision="49c78688c4f0e6c7814ccceb9a83005a43bc63aa")


def fetch(src: dict, name: str) -> Path:
    print(f"downloading {src['repo_id']}/{src['filename']} @ {src['revision'][:7]}", flush=True)
    return Path(hf_hub_download(repo_type="dataset", local_dir=RAW / name, **src))


def build(script: str, parquet: Path, output: Path):
    subprocess.run([sys.executable, str(REPO / "scripts" / script), "--parquet", str(parquet), "--output", str(output)],
                   check=True)


def main():
    print(f"DATA_DIR={DATA_DIR}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copytree(REPO / "data" / "kl_words", DATA_DIR / "kl_words", dirs_exist_ok=True)
    print("kl_words/ copied")

    out = DATA_DIR / "jigsaw" / "train.csv"
    if out.exists():
        print(f"{out} exists; skip")
    else:
        src = fetch(JIGSAW, "jigsaw")
        sha = hashlib.sha256(src.read_bytes()).hexdigest()
        assert sha == JIGSAW_SHA256, f"{src}: sha256 {sha} != {JIGSAW_SHA256}"
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
        print(f"wrote {out}")

    out = DATA_DIR / "wikipedia_leadfirst.csv"
    if out.exists():
        print(f"{out} exists; skip")
    else:
        build("build_wikipedia_leadfirst.py", fetch(WIKIPEDIA, "wikipedia"), out)

    out = DATA_DIR / "tet_eval.jsonl"
    if out.exists():
        print(f"{out} exists; skip")
    else:
        try:
            parquet = fetch(TET, "tet")
        except GatedRepoError:
            sys.exit("TET is gated: accept its terms at https://huggingface.co/datasets/convoicon/"
                     "Thoroughly_Engineered_Toxicity and set HF_TOKEN, then re-run this script.")
        build("build_tet_eval.py", parquet, out)
    print("done")


if __name__ == "__main__":
    main()
