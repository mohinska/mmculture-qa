"""Task 2 results figure: dev F1 of each step of our system.

Reads results/t2_text/*.json, writes results/t2_text/t2_results.png.

    python scripts/plot_t2_results.py
"""

import argparse
import json

from mmcqa.common.data import RESULTS_DIR

T2_DIR = RESULTS_DIR / "t2_text"
SYSTEM = "Qwen3-VL-4B-Instruct"
DEV_STEPS = [  # (label, results file name without .json), from the weakest to the last step
    ("Official baseline (Qwen2.5-Omni-3B, n=1000)", "t2_text_dev_en_Qwen2.5-Omni-3B_official"),
    (f"{SYSTEM}, plain prompt", f"t2_text_dev_en_{SYSTEM}_plain"),
    ("+ gold-style prompt", f"t2_text_dev_en_{SYSTEM}_gold_style_v1"),
    ("+ few-shot and length target", f"t2_text_dev_en_{SYSTEM}_fewshot_length_v1"),
    ("+ LoRA (4,000 rows)", f"t2_text_dev_en_{SYSTEM}-lora_r16_n4000_gold_style_v1"),
    ("+ retrieval in prompt and training (final)", f"t2_text_dev_en_{SYSTEM}-lora_rag_r16_n4000_rag_v1"),
    ("+ rejection sampling", f"t2_text_dev_en_{SYSTEM}-lora_rag_rs_r16_n4000_rag_v1"),
    ("+ GRPO", f"t2_text_dev_en_{SYSTEM}-lora_rag_grpo_r16_n4000_rag_v1"),
]
FINAL_LABEL = "+ retrieval in prompt and training (final)"
ACCENT, GRAY, INK = "#007AFF", "#9AA0A6", "#202124"


def dev_scores() -> list[dict]:
    """Label and dev BERTScore F1 of every step in DEV_STEPS, from results/t2_text."""
    rows = []
    for label, name in DEV_STEPS:
        rows.append({"label": label, "f1": json.loads((T2_DIR / f"{name}.json").read_text())["bertscore_f1"]})
    return rows


def draw(dev: list[dict], out) -> None:
    """Dev F1 per step, as dots on a line; the final system is highlighted."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK)
    ys = list(range(len(dev)))[::-1]
    for y, row in zip(ys, dev, strict=True):
        color = ACCENT if row["label"] == FINAL_LABEL else GRAY
        ax.hlines(y, 0.70, row["f1"], color=color, linewidth=2)
        ax.plot(row["f1"], y, "o", color=color, markersize=8)
        ax.text(row["f1"] + 0.002, y, f"{row['f1']:.4f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, [r["label"] for r in dev], fontsize=9)
    ax.set_xlim(0.70, 0.89)
    ax.set_xlabel("BERTScore F1 on dev (n=200; differences under 0.005 are noise)", fontsize=9, color=INK)
    ax.set_title("Task 2: what each step added", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=170)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(T2_DIR / "t2_results.png"))
    args = ap.parse_args()
    draw(dev_scores(), args.out)
    print("saved", args.out)
