"""LoRA fine-tuning of a VLM on Task 2 train: model setup and the batch collator for scripts/train_lora.py.

The loss is on the answer tokens only (gold answer + end-of-turn token); the image and prompt tokens are masked.
Heavy imports (torch, peft, PIL) are inside the functions: tests import this file without them.
"""

from __future__ import annotations

from mmcqa.t2_text.prompts import build_prompt
from mmcqa.t2_text.vlm import chat_messages

# attention + MLP projections of the language model. The vision tower uses other names (qkv, linear_fc*),
# so it stays frozen.
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PIXELS_PER_IMAGE_TOKEN = 32 * 32  # Qwen3-VL: 16 px patches, 2x2 merged into one token
MAX_IMAGE_TOKENS = 512  # default image size cap of scripts/train_lora.py (--max-image-tokens)
# fewshot_* and *length* prompts would show a train row its own gold answer (TF-IDF neighbours include the row);
# rag_v1 is safe: rag.py never returns rows of the asked image
TRAIN_PROMPTS = ("plain", "gold_style_v1", "rag_v1")
IGNORE = -100  # label of tokens without loss (HF convention)


def limit_image_tokens(processor, max_image_tokens: int) -> None:
    """Caps the image size of a Qwen-VL processor at max_image_tokens visual tokens (uncapped: ~1,200 here)."""
    size = dict(processor.image_processor.size)
    size["longest_edge"] = max_image_tokens * PIXELS_PER_IMAGE_TOKEN
    processor.image_processor.size = size


def add_lora(model, rank: int, alpha: int, dropout: float):
    """PeftModel with trainable LoRA weights (fp32) on LORA_TARGETS; the base weights are frozen."""
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=list(LORA_TARGETS), task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, config)
    model.config.use_cache = False  # no KV cache while training with gradient checkpointing
    return model


def load_adapter_trainable(model, adapter_dir: str):
    """PeftModel that continues training the LoRA weights saved in adapter_dir (rejection sampling, GRPO)."""
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
    model.config.use_cache = False  # no KV cache while training with gradient checkpointing
    return model


def answer_suffix(prompt_text: str, full_text: str, answer: str) -> str:
    """Chat text after the generation prompt: the answer plus end-of-turn tokens. Raises if the template differs."""
    if not full_text.startswith(prompt_text):
        raise ValueError("chat template: the text with the answer does not start with the generation prompt")
    suffix = full_text[len(prompt_text) :]
    if not suffix.startswith(answer):
        raise ValueError(f"chat template adds text before the answer: {suffix[:80]!r}")
    return suffix


def answer_spans(seq_lens: list[int], n_answer_tokens: list[int]) -> list[tuple[int, int]]:
    """(start, end) of the answer tokens in each right-padded row: the last n_answer_tokens of its real tokens."""
    spans = []
    for seq_len, n_answer in zip(seq_lens, n_answer_tokens, strict=True):
        if not 0 < n_answer < seq_len:
            raise ValueError(f"{n_answer} answer tokens in a row of {seq_len} tokens")
        spans.append((seq_len - n_answer, seq_len))
    return spans


class AnswerCollator:
    """Turns train rows (image_path, question, answer) into a model batch with labels on the answer tokens only."""

    def __init__(self, processor, prompt_id: str):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.tokenizer.padding_side = "right"  # answer_spans() counts from the end of the real tokens
        self.prompt_id = prompt_id

    def __call__(self, rows: list[dict]) -> dict:
        import torch
        from PIL import Image

        images, texts, suffixes = [], [], []
        for row in rows:
            image = Image.open(row["image_path"]).convert("RGB")
            prompt = build_prompt(row["question"], self.prompt_id, row["id"])
            answer = row["answer"].strip()
            template = self.processor.apply_chat_template
            prompt_text = template(chat_messages(image, prompt), add_generation_prompt=True, tokenize=False)
            full_text = template(chat_messages(image, prompt, answer), tokenize=False)
            images.append(image)
            texts.append(full_text)
            suffixes.append(answer_suffix(prompt_text, full_text, answer))

        batch = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        n_answer = [len(self.tokenizer(s, add_special_tokens=False)["input_ids"]) for s in suffixes]
        spans = answer_spans(batch["attention_mask"].sum(dim=1).tolist(), n_answer)
        labels = torch.full_like(batch["input_ids"], IGNORE)
        for i, (start, end) in enumerate(spans):
            labels[i, start:end] = batch["input_ids"][i, start:end]
            decoded = self.tokenizer.decode(labels[i, start:end], clean_up_tokenization_spaces=False)
            if decoded != suffixes[i]:  # token boundary moved: the loss would be on the wrong tokens
                raise ValueError(f"answer tokens decode to {decoded!r}, expected {suffixes[i]!r}")
        batch["labels"] = labels
        return batch
