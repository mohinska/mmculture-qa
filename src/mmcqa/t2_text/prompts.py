"""Prompts for T2_Text (image + text question). prompt_id is used in preds_path().

Slots that build_prompt() fills: {question}; {examples} (nearest train questions with their gold answers);
{target_words} (median gold length of the nearest train questions); {similar} (nearest train rows by image and
question, see rag.py; needs the image id and the image index); {background} (Wikipedia summaries of the entities
closest to the image, see knowledge.py). All but {question} need the train jsonl.
"""

from mmcqa.t2_text import knowledge, rag
from mmcqa.t2_text.fewshot import target_words, train_retriever

N_EXAMPLES = 3
N_FACTS = 2  # Wikipedia summaries per prompt: about 120 words, more would bury the question

GOLD_STYLE = """\
You are an expert on Middle Eastern and North African culture. Look at the image and answer the question about it.

Write the answer in this style:
- One or two declarative sentences, about 20-30 words in total. Never more than 45 words.
- Begin with "The <subject> ..." and restate the subject of the question (for example "The lanterns shown ...", "The dish in the image ...").
- Name the specific entity you recognise (landmark, dish, garment, airline, city, country) and add one short clause of cultural or historical context.
- If you are not fully sure, hedge mildly ("likely", "appears to be", "suggests") instead of refusing.
- Identification questions ("What is", "Which", "Name") get a short answer, around 20 words. Questions about significance, symbolism or meaning get a fuller answer, around 30 words.
- Plain text only: no yes/no opening, no "Answer:", no bullets, no markdown. End with a period.

Question: {question}"""

# gold_style_v1 with the fixed 20-30 word range replaced by a length predicted from similar train questions
LENGTH = """\
You are an expert on Middle Eastern and North African culture. Look at the image and answer the question about it.

Write the answer in this style:
- About {target_words} words: one sentence, or two if the question asks two things.
- Begin with "The <subject> ..." and restate the subject of the question (for example "The lanterns shown ...", "The dish in the image ...").
- Name the specific entity you recognise (landmark, dish, garment, airline, city, country) and add cultural or historical context as far as the length allows.
- If you are not fully sure, hedge mildly ("likely", "appears to be", "suggests") instead of refusing.
- Plain text only: no yes/no opening, no "Answer:", no bullets, no markdown. End with a period.

Question: {question}"""

EXAMPLES_BLOCK = """

Examples: answers to similar questions about OTHER images. Copy their style and length, never their facts; describe only what is in your image.

{examples}"""

# gold_style_v1 plus 3 train examples; fewshot_length_v1: the same with the predicted length
FEWSHOT = GOLD_STYLE.replace("\n\nQuestion: {question}", EXAMPLES_BLOCK + "\n\nQuestion: {question}")
FEWSHOT_LENGTH = LENGTH.replace("\n\nQuestion: {question}", EXAMPLES_BLOCK + "\n\nQuestion: {question}")

RAG_BLOCK = """

Reference: questions and answers about OTHER photos from the training data, the ones most similar to your image and question. If one of them shows the same landmark, dish, object or place as your image, reuse its names and facts. If none does, copy only their style and length, and describe what is in your image.

{similar}"""

# rag_v1: gold_style_v1 plus 3 train rows retrieved by image + question (the prompt of lora_r16_n4000 + references);
# rag_length_v1: the same on top of length_v1 (compare with fewshot_length_v1)
RAG = GOLD_STYLE.replace("\n\nQuestion: {question}", RAG_BLOCK + "\n\nQuestion: {question}")
RAG_LENGTH = LENGTH.replace("\n\nQuestion: {question}", RAG_BLOCK + "\n\nQuestion: {question}")

BACKGROUND_BLOCK = """

Background from Wikipedia about things that may be in your image, found by image similarity. Some may not match your image: use a fact only if it fits what you see, and keep the answer short.

{background}"""

# rag_wiki_v1: rag_v1 plus Wikipedia summaries of the entities closest to the image (knowledge.py)
RAG_WIKI = RAG.replace("\n\nQuestion: {question}", BACKGROUND_BLOCK + "\n\nQuestion: {question}")

# `official`: the instruction of the official Qwen2.5-Omni baseline. scripts/run_vlm.py builds that message
# layout itself (question text, then this instruction as a separate item), so build_prompt() is not used for it.
OFFICIAL = "Answer the question about the image in one or two sentences, in English. Give only the answer."

PROMPTS = {
    "plain": "{question}",
    "gold_style_v1": GOLD_STYLE,
    "official": OFFICIAL,
    "length_v1": LENGTH,
    "fewshot_v1": FEWSHOT,
    "fewshot_length_v1": FEWSHOT_LENGTH,
    "rag_v1": RAG,
    "rag_length_v1": RAG_LENGTH,
    "rag_wiki_v1": RAG_WIKI,
}


def format_examples(rows: list[dict]) -> str:
    return "\n\n".join(f"Q: {row['question'].strip()}\nA: {row['answer'].strip()}" for row in rows)


def uses_retrieval(prompt_id: str) -> bool:
    """True for prompts that retrieve by image: they need the image id and the image index (rag.py)."""
    return "{similar}" in PROMPTS[prompt_id] or "{background}" in PROMPTS[prompt_id]


def uses_knowledge(prompt_id: str) -> bool:
    """True for prompts with Wikipedia background: they also need the knowledge base (knowledge.py)."""
    return "{background}" in PROMPTS[prompt_id]


def format_background(entries: list[dict]) -> str:
    return "\n".join(f"- {entry['title']}: {entry['summary']}" for entry in entries)


def build_prompt(question: str, prompt_id: str = "gold_style_v1", image_id: str | None = None) -> str:
    """image_id: the dataset `id` of the asked image; needed only by prompts with {similar}."""
    question = question.strip()
    template = PROMPTS[prompt_id]
    fields = {"question": question}
    if "{examples}" in template:
        fields["examples"] = format_examples(train_retriever().nearest(question, N_EXAMPLES))
    if uses_retrieval(prompt_id) and image_id is None:
        raise ValueError(f"prompt {prompt_id} retrieves by image: pass image_id")
    if "{similar}" in template:
        fields["similar"] = format_examples(rag.rag_retriever().nearest(image_id, question, N_EXAMPLES))
    if "{background}" in template:
        fields["background"] = format_background(knowledge.knowledge_retriever().nearest(image_id, N_FACTS))
    if "{target_words}" in template:
        fields["target_words"] = target_words(question)
    return template.format(**fields)
