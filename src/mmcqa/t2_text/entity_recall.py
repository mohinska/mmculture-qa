"""Entity recall: how many of the named entities of a gold answer does a model answer mention.

BERTScore compares meaning, so an answer about the wrong landmark scores almost as high as the right one. This is the
check for the facts: the cultural entities (places, landmarks, peoples, languages, events) in the gold answer, found
with spaCy NER, that the answer names too. Entities that the question already contains are left out: a model can copy
them, they show no knowledge.

Two matches: `strict` is the whole entity as words in the answer ("Burj Khalifa"); `lenient` is at least half of the
entity's words ("Khalifa Tower" still matches "Burj Khalifa"). Only the gold needs NER; the answers are searched
as text.
"""

from __future__ import annotations

import re

SPACY_MODEL = "en_core_web_sm"
# the labels of cultural entities; numbers, dates, money and times are left out
ENTITY_LABELS = frozenset(
    {"GPE", "LOC", "FAC", "ORG", "NORP", "EVENT", "PERSON", "WORK_OF_ART", "LANGUAGE", "PRODUCT", "LAW"}
)
LENIENT_SHARE = 0.5  # the share of an entity's words that makes a lenient match
ARTICLES = ("the ", "a ", "an ")


def load_nlp():
    """The spaCy pipeline with only what NER needs."""
    import spacy

    return spacy.load(SPACY_MODEL, disable=["lemmatizer", "parser", "attribute_ruler"])


def words(text: str) -> list[str]:
    """Lower-case words of a text, without punctuation and apostrophe endings."""
    return re.findall(r"\w+", text.lower())


def normalize_entity(text: str) -> str:
    """The entity as lower-case words separated by one space, without a leading article."""
    clean = " ".join(words(text))
    for article in ARTICLES:
        clean = clean.removeprefix(article)
    return clean


def entities_of(doc, question: str) -> list[str]:
    """Normalized, unique cultural entities of a spaCy doc, in text order, minus those the question contains."""
    asked = f" {' '.join(words(question))} "
    found = {}
    for ent in doc.ents:
        name = normalize_entity(ent.text)
        if ent.label_ in ENTITY_LABELS and name and f" {name} " not in asked:
            found[name] = None
    return list(found)


def mentions(answer: str, entity: str, lenient: bool) -> bool:
    """Does the answer name the entity (all its words in a row, or with `lenient` at least half of its words)?"""
    answer_words = words(answer)
    if lenient:
        entity_words = entity.split()
        return sum(w in answer_words for w in entity_words) >= LENIENT_SHARE * len(entity_words)
    return f" {entity} " in f" {' '.join(answer_words)} "


def recall(answer: str, entities: list[str], lenient: bool) -> float:
    """The share of `entities` that the answer names."""
    return sum(mentions(answer, e, lenient) for e in entities) / len(entities)


def gold_entities(nlp, rows: list[dict]) -> dict[str, list[str]]:
    """Example id -> cultural entities of its gold answer (`question` and `answer` of each row)."""
    docs = nlp.pipe([r["answer"] for r in rows], batch_size=64)
    return {r["id"]: entities_of(doc, r["question"]) for r, doc in zip(rows, docs, strict=True)}


def score_run(entities: dict[str, list[str]], preds: list[dict]) -> dict:
    """Entity recall of one run: the mean over the examples whose gold has entities, strict and lenient.

    Every pred id must be a key of `entities`; examples without gold entities are counted in `n_without_entities`."""
    unknown = [p["id"] for p in preds if p["id"] not in entities]
    if unknown:
        raise ValueError(f"{len(unknown)} pred ids are not in the gold split, e.g. {unknown[0]}")
    scored = [(p["answer"] or "", entities[p["id"]]) for p in preds if entities[p["id"]]]
    n = len(scored)
    return {
        "n": len(preds),
        "n_with_entities": n,
        "n_without_entities": len(preds) - n,
        "entity_recall_strict": sum(recall(a, e, lenient=False) for a, e in scored) / n,
        "entity_recall_lenient": sum(recall(a, e, lenient=True) for a, e in scored) / n,
    }


def worst_examples(entities: dict[str, list[str]], preds: list[dict], k: int) -> list[dict]:
    """The `k` answers that miss the most gold entities (strict): id, answer, entities, missed."""
    rows = []
    for pred in preds:
        gold = entities[pred["id"]]
        missed = [e for e in gold if not mentions(pred["answer"] or "", e, lenient=False)]
        if missed:
            rows.append({"id": pred["id"], "answer": pred["answer"], "entities": gold, "missed": missed})
    return sorted(rows, key=lambda r: len(r["missed"]), reverse=True)[:k]
