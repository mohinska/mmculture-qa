"""Wikipedia knowledge base for the rag_wiki_v1 prompt. Kaggle (Internet on, GPU for the embeddings).

Usage:  python scripts/build_wiki_kb.py [--min-count 1] [--max-names 4000]
1. names: capitalised phrases in >= --min-count train gold answers (knowledge.candidate_names);
2. their Wikipedia summaries -> index/wiki_kb.jsonl (skipped if the file exists: delete it to fetch again);
3. SigLIP 2 text embeddings of "a photo of <title>." -> index/wiki_<model>.npz.
Needs the train jsonl only (no images). Wikipedia text is CC BY-SA: keep index/ out of git, like data/.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import requests
from tqdm import tqdm

from mmcqa.common.data import WIKI_KB, index_path, load_jsonl, load_split
from mmcqa.t2_text import knowledge, rag

ap = argparse.ArgumentParser()
ap.add_argument("--min-count", type=int, default=1, help="a name must occur in this many train answers")
ap.add_argument("--max-names", type=int, default=4000, help="look up only the most frequent names")
ap.add_argument("--workers", type=int, default=8, help="parallel Wikipedia requests (API limit: be polite)")
args = ap.parse_args()

if WIKI_KB.exists():
    entries = load_jsonl(WIKI_KB)
    print(f"{WIKI_KB} exists: {len(entries)} entries, not fetched again")
else:
    names = knowledge.candidate_names([row["answer"] for row in load_split("qa", "train")], args.min_count)
    names = names[: args.max_names]
    print(f"{len(names)} names, e.g. {names[:8]}")
    session = requests.Session()
    session.headers["User-Agent"] = "mmcqa-research/0.1 (non-commercial research; python-requests)"
    with ThreadPoolExecutor(args.workers) as pool:
        found = list(tqdm(pool.map(lambda name: knowledge.fetch_summary(session, name), names), total=len(names)))
    entries, seen = [], set()
    for entry in found:  # several names can redirect to one page
        if entry and entry["title"] not in seen:
            seen.add(entry["title"])
            entries.append(entry)
    if not entries:
        sys.exit("no Wikipedia page fetched: is Internet on? (a 403 for every name means the User-Agent was refused)")
    knowledge.save_kb(entries)
    print(f"{len(entries)} pages -> {WIKI_KB}")

texts = [knowledge.TEXT_TEMPLATE.format(title=entry["title"]) for entry in entries]
vectors = knowledge.embed_texts(*knowledge.load_embedder_text(rag.EMBED_MODEL), texts)
out = index_path("wiki", rag.EMBED_MODEL)
rag.save_index(out, [entry["title"] for entry in entries], vectors)
print(f"{len(entries)} text embeddings -> {out}")
