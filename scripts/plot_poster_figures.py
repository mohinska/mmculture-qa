"""Figures for the A2 poster: 3:1, 300 dpi, text >= 20 pt at the printed size (13.5 x 4.5 in), no titles.

Answer length on the 200 dev ids (gold, zero-shot plain prompt, final speech system) and the Task 2 steps
(the data of scripts/plot_t2_results.py, short labels, plus the final speech system).
Needs the two preds files below locally.

    python scripts/plot_poster_figures.py
"""

import json
import statistics

from plot_t2_results import DEV_STEPS, FINAL_LABEL, T2_DIR, dev_scores

from mmcqa.common.data import RESULTS_DIR, load_jsonl, load_split, preds_path, result_path

SIZE_IN = (13.5, 4.5)  # printed size; scaling the image down on the poster scales the text down too
DPI = 300
FONT_PT = 20
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e0e0e0"
GOLD_GRAY, BLUE, ORANGE = "#8a8a8a", "#257de0", "#f47230"  # validated categorical slots (dataviz palette)
TASK1_RED = "#B5124F"  # Task 1 colour of the poster
SPEECH_LABEL = "spoken Q: Whisper \u2192 final"
ZERO_SHOT_MAX_NEW_TOKENS = 96

PLAIN = preds_path("t2_text", "dev", "Qwen3-VL-4B-Instruct", "plain")
FINAL = preds_path("t1_speech_cascade", "dev", "whisperturbo+Qwen3-VL-4B-Instruct-lora_rag_r16_n4000", "rag_v1")
T2_SHORT_LABELS = [  # one per DEV_STEPS row, same order
    "Official baseline (Omni-3B)",
    "Plain prompt (Qwen3-VL-4B)",
    "+ gold-style prompt",
    "+ few-shot, length target",
    "+ LoRA",
    "+ retrieval (final)",
    "+ rejection sampling",
    "+ GRPO",
]


def answer_lengths() -> dict[str, list[int]]:
    """Answer length in words of gold, zero-shot and final speech answers, over the same dev ids."""
    plain = {r["id"]: r["answer"] for r in load_jsonl(PLAIN)}
    final = {r["id"]: r["answer"] for r in load_jsonl(FINAL)}
    gold = {r["id"]: r["answer"] for r in load_split("qa", "dev") if r["id"] in final}
    assert set(plain) == set(final) == set(gold), "the three answer sets must cover the same ids"
    ids = sorted(final)
    return {name: [len(d[i].split()) for i in ids] for name, d in [("gold", gold), ("final", final), ("plain", plain)]}


def new_figure():
    """A poster-sized figure with thin margins and the poster font size."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": FONT_PT,
            "axes.labelsize": FONT_PT,
            "xtick.labelsize": FONT_PT,
            "ytick.labelsize": FONT_PT,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )
    fig, ax = plt.subplots(figsize=SIZE_IN, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.tick_params(axis="x", colors=INK)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    return fig, ax


def draw_lengths(lengths: dict[str, list[int]], out) -> None:
    """Horizontal box plots of answer length, the median written above each box."""
    rows = [
        ("Gold", lengths["gold"], GOLD_GRAY),
        ("Final (speech)", lengths["final"], BLUE),
        ("Zero-shot", lengths["plain"], ORANGE),
    ]
    fig, ax = new_figure()
    pos = [3, 2, 1]
    bp = ax.boxplot(
        [r[1] for r in rows],
        positions=pos,
        orientation="horizontal",
        widths=0.5,
        patch_artist=True,
        medianprops={"color": INK, "linewidth": 3},
        whiskerprops={"color": MUTED, "linewidth": 2},
        capprops={"color": MUTED, "linewidth": 2},
        flierprops={"marker": "o", "markersize": 6, "markerfacecolor": "none", "markeredgecolor": MUTED},
    )
    for patch, (_, _, color) in zip(bp["boxes"], rows, strict=True):
        patch.set(facecolor=color, edgecolor="white", linewidth=2)
    for y, (_, values, _) in zip(pos, rows, strict=True):
        median = statistics.median(values)
        ax.annotate(f"median {median:g}", (median, y + 0.3), ha="center", va="bottom")
    zero_shot_max = max(lengths["plain"])
    ax.annotate(f"cut at {ZERO_SHOT_MAX_NEW_TOKENS} tokens", (zero_shot_max + 1.5, 1), va="center", color=MUTED)
    ax.set_yticks(pos, [r[0] for r in rows])
    ax.set_ylim(0.45, 3.8)
    ax.set_xlim(0, zero_shot_max + 24)
    ax.set_xlabel("Answer length (words)")
    fig.savefig(out, dpi=DPI, facecolor="white")


def t2_steps_with_speech(dev: list[dict]) -> list[dict]:
    """The Task 2 steps with short labels and a colour, plus the final speech system right below the final one."""
    rows = []
    for row, label in zip(dev, T2_SHORT_LABELS, strict=True):
        rows.append({"label": label, "f1": row["f1"], "color": BLUE if row["label"] == FINAL_LABEL else GOLD_GRAY})
        if row["label"] == FINAL_LABEL:
            speech_f1 = json.loads(result_path(FINAL).read_text())["bertscore_f1"]
            rows.append({"label": SPEECH_LABEL, "f1": speech_f1, "color": TASK1_RED})
    return rows


def draw_t2_steps(rows: list[dict], out) -> None:
    """Dev F1 per step as lollipops; the final text system in blue and its speech twin in red, values in bold."""
    fig, ax = new_figure()
    ys = list(range(len(rows)))[::-1]
    for y, row in zip(ys, rows, strict=True):
        ax.hlines(y, 0.70, row["f1"], color=row["color"], linewidth=3)
        ax.plot(row["f1"], y, "o", color=row["color"], markersize=12)
        bold = row["color"] != GOLD_GRAY
        ax.text(row["f1"] + 0.002, y, f"{row['f1']:.3f}", va="center", fontweight="bold" if bold else None)
    ax.set_yticks(ys, [r["label"] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0.70, 0.885)
    ax.set_xticks([0.70, 0.75, 0.80, 0.85])
    ax.set_xlabel("BERTScore-F1 on dev")
    fig.savefig(out, dpi=DPI, facecolor="white")


if __name__ == "__main__":
    assert len(T2_SHORT_LABELS) == len(DEV_STEPS)
    lengths = answer_lengths()
    for name, values in lengths.items():
        print(f"{name}: median {statistics.median(values):g}, n {len(values)}")
    draw_lengths(lengths, RESULTS_DIR / "eda" / "answer_length_by_system.png")
    draw_t2_steps(t2_steps_with_speech(dev_scores()), T2_DIR / "t2_results_poster.png")
    print("saved", RESULTS_DIR / "eda" / "answer_length_by_system.png", T2_DIR / "t2_results_poster.png")
