"""Image embeddings for the retrieval prompts of Task 2 (rag_v1, rag_length_v1). Kaggle GPU, minutes per 1k images.

Usage:  python scripts/build_image_index.py --splits train dev devtest
Writes index/<split>_<model>.npz (MMCQA_OUT/index on Kaggle): one embedding per unique image id.
A split whose index exists is skipped; delete the file to rebuild it.
"""

import argparse

from mmcqa.common.data import SPLITS, index_path, load_split, require_media
from mmcqa.t2_text.rag import EMBED_MODEL, embed_images, load_embedder, save_index

ap = argparse.ArgumentParser()
ap.add_argument("--splits", nargs="+", default=["train", "dev"], choices=SPLITS)
ap.add_argument("--model", default=EMBED_MODEL, help="open-weight image-text model from the HF Hub")
ap.add_argument("--batch-size", type=int, default=32)
args = ap.parse_args()

if args.model != EMBED_MODEL:
    print(f"warning: rag.EMBED_MODEL is {EMBED_MODEL}; the prompts only read that model's index")

embedder = None
for split in args.splits:
    out = index_path(split, args.model)
    if out.exists():
        print(f"{split}: {out} exists, skipped")
        continue
    rows = load_split("qa", split)
    require_media(rows)
    path_of_id = {row["id"]: row["image_path"] for row in rows}  # one image may have several questions
    embedder = embedder or load_embedder(args.model)
    vectors = embed_images(*embedder, list(path_of_id.values()), args.batch_size)
    save_index(out, list(path_of_id), vectors)
    print(f"{split}: {len(path_of_id)} images -> {out}")
