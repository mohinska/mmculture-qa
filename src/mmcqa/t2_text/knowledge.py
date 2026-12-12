"""Background knowledge for T2_Text prompts: Wikipedia summaries of the entities that are probably in the image.

Knowledge base (scripts/build_wiki_kb.py, Kaggle with Internet on):
1. entity names = capitalised phrases in the train gold answers ("Kuwait Airways", "Mansaf"), about 3,600;
2. the Wikipedia summary of each name (REST API, redirects followed, disambiguation pages dropped);
3. a SigLIP 2 text embedding of "a photo of <title>." per entry, in the same space as the image index of rag.py.

At answer time the image embedding is compared with the entry embeddings (zero-shot image -> text retrieval, the
way CLIP-style models classify images), and the summaries of the closest entries go into the prompt.
This finds entities that no similar train photo has, which rag.py cannot.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from mmcqa.common.data import WIKI_KB, index_path, load_jsonl
from mmcqa.t2_text import rag

# a capitalised word, then more of them, optionally joined by a lowercase particle ("Dome of the Rock")
NAME = re.compile(r"[A-Z][\w'’-]+(?:\s+(?:(?:of|the|al|el|de|and|bin|ibn)\s+)*[A-Z][\w'’-]+)*")
# capitalised only because they start a sentence or are too generic to look up
NOT_NAMES = frozenset(
    "The This These That Those It Its A An In On At For From With As And Or But If While Although Their They "
    "He She His Her Islamic Arab Arabic Muslim Middle East Eastern North Africa African".split()
)
SUMMARY_WORDS = 60  # a summary longer than this is cut at the last sentence end before it
TEXT_TEMPLATE = "a photo of {title}."


def candidate_names(answers: list[str], min_count: int = 1) -> list[str]:
    """Capitalised phrases found in at least min_count answers, most frequent first (ties: alphabetical)."""
    counts = Counter()
    for answer in answers:
        found = set()
        for match in NAME.findall(answer):
            words = match.split()
            while words and (words[0] in NOT_NAMES or words[0].islower()):  # "The Blue Mosque" -> "Blue Mosque"
                words = words[1:]
            if words and " ".join(words) not in NOT_NAMES:
                found.add(" ".join(words))
        counts.update(found)
    return [name for name, n in sorted(counts.items(), key=lambda item: (-item[1], item[0])) if n >= min_count]


def short_summary(text: str, max_words: int = SUMMARY_WORDS) -> str:
    """The first sentences of a summary, at most max_words words (one long sentence is cut at max_words)."""
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    cut = " ".join(words[:max_words])
    end = cut.rfind(". ")
    return cut[: end + 1] if end > 0 else cut + " ..."


def fetch_summary(session, name: str) -> dict | None:
    """{"title", "summary"} from the Wikipedia REST API, or None (no page, disambiguation, empty extract)."""
    from urllib.parse import quote

    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + quote(name.replace(" ", "_"), safe="")
    for _ in range(3):
        response = session.get(url, timeout=20)
        if response.status_code != 429:  # rate limited: try again after a pause
            break
        time.sleep(5)
    if response.status_code != 200:
        return None
    page = response.json()
    if page.get("type") != "standard" or not page.get("extract"):
        return None
    return {"title": page["title"], "summary": short_summary(page["extract"])}


def load_embedder_text(model_id: str = rag.EMBED_MODEL) -> tuple:
    """(tokenizer, model) for SigLIP text embeddings, GPU float16 if there is one."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    gpu = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16 if gpu else torch.float32)
    return tokenizer, model.to("cuda" if gpu else "cpu").eval()


def embed_texts(tokenizer, model, texts: list[str], batch_size: int = 64) -> np.ndarray:
    """L2-normalised text embeddings, float16. SigLIP was trained on text padded to 64 tokens, so pad the same way."""
    import torch

    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[start : start + batch_size], padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(model.device)
        with torch.inference_mode():
            vectors = model.get_text_features(**batch).float()
        chunks.append(torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy())
    return np.concatenate(chunks).astype(np.float16)


class KnowledgeRetriever:
    """Knowledge entries closest to an image (cosine of image and entry-text embeddings)."""

    def __init__(self, entries: list[dict], entry_vectors: dict[str, np.ndarray], image_vectors: dict[str, np.ndarray]):
        """entries: {"title", "summary"}; entry_vectors: title -> text embedding; image_vectors: id -> embedding."""
        self.entries = [entry for entry in entries if entry["title"] in entry_vectors]
        self.matrix = np.stack([entry_vectors[entry["title"]] for entry in self.entries])
        self.image_vectors = image_vectors

    def nearest(self, image_id: str, k: int) -> list[dict]:
        if image_id not in self.image_vectors:
            raise KeyError(f"no image embedding for {image_id[:12]}: run scripts/build_image_index.py for its split")
        scores = self.matrix @ self.image_vectors[image_id]
        return [self.entries[i] for i in np.argsort(-scores, kind="stable")[:k]]


def save_kb(entries: list[dict], path: Path = WIKI_KB) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries), encoding="utf-8")


@cache
def knowledge_retriever(embed_model: str = rag.EMBED_MODEL) -> KnowledgeRetriever:
    """The Wikipedia KB with its embeddings, and the image index of rag.py."""
    vectors_path = index_path("wiki", embed_model)
    if not WIKI_KB.exists() or not vectors_path.exists():
        raise FileNotFoundError(f"{WIKI_KB} or {vectors_path} not found: python scripts/build_wiki_kb.py")
    return KnowledgeRetriever(load_jsonl(WIKI_KB), rag.load_index(vectors_path), rag.rag_retriever(embed_model).vectors)


def settings() -> dict:
    """What changes the background block, for the run meta file."""
    return {"knowledge": "wikipedia summaries", "kb_entries": len(knowledge_retriever().entries)}
