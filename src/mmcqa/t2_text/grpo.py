"""The model-facing steps of GRPO (scripts/train_grpo.py): sample a group of answers, and the log-probability of one.

GRPO here: for one question the current model samples a group of answers, each is scored (BERTScore F1 to the gold
answer), and answers above the group average are made more likely, answers below it less likely. One optimizer step
follows a batch of groups drawn from the current weights, so the update is exactly on-policy (no ratio or clipping).
Heavy imports (torch) are inside the functions: tests import this file without them.
"""

from __future__ import annotations

from mmcqa.t2_text.selftrain import completion_ids
from mmcqa.t2_text.vlm import prompt_inputs

TOKEN_KEYS = ("input_ids", "attention_mask")  # the inputs that grow with the answer; the image tensors stay as they are


def disable_dropout(model) -> None:
    """Dropout off everywhere (LoRA dropout too): the log-probabilities then match the sampling distribution."""
    import torch

    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0


def eos_token_ids(model) -> set[int]:
    """Ids that end an answer (generation_config.eos_token_id is one id or a list)."""
    eos = model.generation_config.eos_token_id
    return set(eos) if isinstance(eos, list | tuple) else {eos}


def sample_group(
    processor, model, image, prompt: str, group_size: int, max_new_tokens: int
) -> tuple[dict, list[list[int]]]:
    """(prompt inputs, `group_size` completions as token ids) sampled from the model: temperature 1, no top-k/p."""
    import torch

    inputs = prompt_inputs(processor, model, image, prompt)
    model.eval()
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            num_return_sequences=group_size,
            use_cache=True,
        )
    new_tokens = generated[:, inputs["input_ids"].shape[1] :].tolist()
    return inputs, completion_ids(new_tokens, eos_token_ids(model))


def mean_logprob(model, inputs: dict, completion: list[int]):
    """Mean log-probability (with gradient) that the model gives the completion tokens after the prompt in `inputs`."""
    import torch

    prompt_ids = inputs["input_ids"][0]
    tokens = torch.tensor(completion, device=prompt_ids.device)
    ids = torch.cat([prompt_ids, tokens])[None]
    image_inputs = {key: value for key, value in inputs.items() if key not in TOKEN_KEYS}
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, **image_inputs).logits
    log_probs = torch.log_softmax(logits[0, len(prompt_ids) - 1 : -1].float(), dim=-1)
    return log_probs.gather(-1, tokens[:, None]).mean()
