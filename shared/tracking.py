"""Optional Weights & Biases tracking. Proposed as shared/tracking.py (not committed).

Off unless WANDB_API_KEY is set (in .env on the Mac, or as a Kaggle secret).
Without a key every call is a no-op, so nothing breaks for whoever doesn't use wandb.

    from tracking import wandb_init, log_result
    run = wandb_init("t2_text_lora", config=vars(args))   # None if tracking is off
    ...
    log_result(evaluate(path, "dev"))                     # after scoring
"""

from __future__ import annotations

import os

PROJECT = os.environ.get("WANDB_PROJECT", "mmculture-qa")


def _kaggle_secret() -> None:
    """On Kaggle, copy the WANDB_API_KEY secret into the environment if it exists."""
    if os.environ.get("WANDB_API_KEY") or not os.path.isdir("/kaggle"):
        return
    try:
        from kaggle_secrets import UserSecretsClient

        os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
    except Exception:
        pass


def enabled() -> bool:
    _kaggle_secret()
    return bool(os.environ.get("WANDB_API_KEY")) and os.environ.get("WANDB_MODE") != "disabled"


def wandb_init(name: str, config: dict | None = None, **kw):
    """Starts a run, or returns None when tracking is off. Also sets report_to for HF Trainer."""
    if not enabled():
        os.environ.setdefault("WANDB_DISABLED", "true")
        return None
    import wandb

    return wandb.init(project=PROJECT, name=name, config=config or {}, **kw)


def log_result(res: dict) -> None:
    """Logs the flat keys of evaluate() output (bertscore_f1, bleu, rouge_l, by_category...)."""
    if not enabled():
        return
    import wandb

    keys = ("bertscore_f1", "bertscore_p", "bertscore_r", "bleu", "rouge_l", "coverage", "n")
    data = {k: res[k] for k in keys if k in res}
    data.update({f"by_category/{k}": v for k, v in res.get("by_category", {}).items()})
    run = wandb.run or wandb.init(project=PROJECT, name=res.get("preds", "eval"), job_type="eval")
    run.log(data)
    run.summary.update(data)
