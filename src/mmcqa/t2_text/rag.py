"""Retrieval for T2_Text prompts: the train rows whose image and question are closest to the asked ones.

`fewshot.py` finds train rows by the question text alone. The questions are templated ("What dish is this?"), so its
examples share the style but rarely the entity. Here the image decides most of the score: a train photo of the same
landmark or dish brings answers with the right name and facts.

score = IMAGE_WEIGHT * image cosine (SigLIP embeddings) + (1 - IMAGE_WEIGHT) * question cosine (TF-IDF)

Image embeddings are computed once per split by scripts/build_image_index.py (GPU) into index/<split>_<model>.npz.
Train rows with the same image id as the query are never returned, so a train row never sees its own answer
(safe for LoRA training with a retrieval prompt).
Heavy imports (torch, transformers, PIL) are inside the functions: importing this file needs only numpy.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np

from mmcqa.common.data import SPLITS, index_path, load_split
from mmcqa.t2_text.fewshot import Retriever

EMBED_MODEL = "google/siglip2-so400m-patch14-384"  # open-weight; strong on landmarks and objects, fits a T4
IMAGE_WEIGHT = 0.7  # not tuned: the image should decide, the question breaks ties between similar photos


def load_embedder(model_id: str = EMBED_MODEL) -> tuple:
    """(image processor, vision-language model) on the GPU in float16 (CPU float32 without a GPU)."""
    import torch
    from transformers import AutoImageProcessor, AutoModel

    gpu = torch.cuda.is_available()
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16 if gpu else torch.float32)
    return processor, model.to("cuda" if gpu else "cpu").eval()


def embed_images(processor, model, paths: list[str], batch_size: int = 32) -> np.ndarray:
    """L2-normalised image embeddings, one row per path, float16."""
    import torch
    from PIL import Image
    from tqdm import tqdm

    chunks = []
    for start in tqdm(range(0, len(paths), batch_size), desc="embed"):
        images = [Image.open(p).convert("RGB") for p in paths[start : start + batch_size]]
        inputs = processor(images=images, return_tensors="pt").to(model.device).to(model.dtype)  # dtype: floats only
        with torch.inference_mode():
            vectors = model.get_image_features(**inputs).float()
        chunks.append(torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy())
    return np.concatenate(chunks).astype(np.float16)


def save_index(path: Path, ids: list[str], vectors: np.ndarray) -> None:
    """npz with `ids` (str) and `vectors` (one row per id)."""
    if len(ids) != len(vectors) or len(set(ids)) != len(ids):
        raise ValueError(f"{path.name}: need one vector per unique id, got {len(ids)} ids and {len(vectors)} vectors")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array(ids), vectors=vectors)


def load_index(path: Path) -> dict[str, np.ndarray]:
    """Image id -> embedding."""
    with np.load(path) as npz:
        return dict(zip(npz["ids"].tolist(), npz["vectors"].astype(np.float32), strict=True))


class RagRetriever:
    """Nearest train rows by image + question similarity. Ties go to the earlier train row (deterministic runs)."""

    def __init__(self, rows: list[dict], vectors: dict[str, np.ndarray], image_weight: float = IMAGE_WEIGHT):
        """rows: train rows (id, question, answer). vectors: image id -> embedding, for train and every query image."""
        missing = sorted({row["id"] for row in rows} - vectors.keys())
        if missing:
            raise KeyError(f"{len(missing)} train images have no embedding, e.g. {missing[:2]}")
        self.rows = rows
        self.vectors = vectors
        self.image_weight = image_weight
        self.matrix = np.stack([vectors[row["id"]] for row in rows])  # one row per train row
        self.text = Retriever(rows)
        self.rows_of_image: dict[str, list[int]] = {}
        for i, row in enumerate(rows):
            self.rows_of_image.setdefault(row["id"], []).append(i)

    def scores(self, image_id: str, question: str) -> np.ndarray:
        """Combined score for every train row; rows of the same image get -inf."""
        if image_id not in self.vectors:
            raise KeyError(f"no image embedding for {image_id[:12]}: run scripts/build_image_index.py for its split")
        image = self.matrix @ self.vectors[image_id]
        text = np.zeros(len(self.rows))
        for i, score in self.text.scores(question).items():
            text[i] = score
        total = self.image_weight * image + (1 - self.image_weight) * text
        total[self.rows_of_image.get(image_id, [])] = -np.inf
        return total

    def nearest(self, image_id: str, question: str, k: int) -> list[dict]:
        order = np.argsort(-self.scores(image_id, question), kind="stable")[:k]
        return [self.rows[i] for i in order]


@cache
def rag_retriever(embed_model: str = EMBED_MODEL) -> RagRetriever:
    """Train rows + the image index of every split built so far (index/<split>_<model>.npz)."""
    train_index = index_path("train", embed_model)
    if not train_index.exists():
        raise FileNotFoundError(f"{train_index} not found: python scripts/build_image_index.py --splits train dev")
    vectors = {}
    for split in SPLITS:
        if index_path(split, embed_model).exists():
            vectors |= load_index(index_path(split, embed_model))
    return RagRetriever(load_split("qa", "train"), vectors)


def settings() -> dict:
    """What changes the retrieved examples, for the run meta file."""
    return {"embed_model": EMBED_MODEL, "image_weight": IMAGE_WEIGHT}
