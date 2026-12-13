"""Task 2 predictions viewer, two pages.

- Browse runs: one dev example at a time, with the answers and BERTScore F1 of several runs. For error analysis and
  the poster demo. Reads preds/ and the per-example scores that `make reproduce` wrote; nothing is generated or scored
  there. With HF_RUNS_REPO set, a sidebar button pulls new runs from the runs repo on the Hugging Face Hub
  (docs/hub.md).
- Chat: a dev example or an uploaded image, a question, and the answer of Qwen3-VL-4B with or without a LoRA
  adapter from models/ (mmcqa.t2_text.chat). The model loads at the first question only, so browsing stays light.
  Needs torch, transformers and peft, and a GPU or Apple Silicon to be quick.

    make viewer        # same as: streamlit run app/streamlit_app.py
"""

import os
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from mmcqa.common import hub
from mmcqa.common.data import REPO, load_split, split_path
from mmcqa.common.metrics import f1_one
from mmcqa.t2_text import chat
from mmcqa.t2_text.prompts import build_prompt
from mmcqa.t2_text.viewer import answer_col, build_table, f1_col, list_runs, scores_path
from mmcqa.t2_text.vlm import MAX_NEW_TOKENS, answer_image

SPLIT = "dev"  # the only split with gold answers
DEFAULT_RUNS = (  # zero-shot baseline, best prompt, LoRA
    "Qwen3-VL-4B-Instruct_gold_style_v1",
    "Qwen3-VL-4B-Instruct_fewshot_length_v1",
    "Qwen3-VL-4B-Instruct-lora_r16_n4000_gold_style_v1",
)
FILTER_FIELDS = ("country", "category", "subcategory")
ORDER_DATASET = "dataset order"
ORDER_GAP = "F1 gap between two runs"
ORDER_SPREAD = "F1 spread across runs (max - min)"


def require_dev_data() -> None:
    """On a machine without the dev data (data/ is not in git): a download button instead of a traceback."""
    if split_path("qa", SPLIT).exists():
        return
    st.warning(f"The {SPLIT} data is not on this machine (data/ is not in git, the dataset is CC BY-NC).")
    if not os.environ.get("HF_TOKEN"):
        st.info(
            "Put `HF_TOKEN=...` into `.env` and restart the app. The same Hugging Face account must have accepted "
            "the terms of `QCRI/MMCQA-SemEval27`."
        )
    if st.button(f"Download the {SPLIT} data (text questions and images) from Hugging Face"):
        script = REPO / "scripts" / "download_data.py"
        with st.spinner("Downloading, a few minutes"):
            done = subprocess.run([sys.executable, str(script), SPLIT, "--task", "qa"], capture_output=True, text=True)
        if done.returncode:
            st.error(f"Download failed:\n\n```\n{done.stderr[-1500:]}\n```")
        else:
            st.rerun()
    st.stop()


@st.cache_data
def load_table(run_names: tuple[str, ...]) -> pd.DataFrame:
    runs = list_runs(SPLIT)
    return build_table(SPLIT, {name: runs[name] for name in run_names})


def pull_button() -> None:
    """Sidebar button that downloads the dev preds and scores from the runs repo, if HF_RUNS_REPO is set."""
    if not os.environ.get(hub.RUNS_REPO_ENV):
        return
    if st.sidebar.button("Pull new runs from the Hub", width="stretch"):
        with st.spinner(f"Downloading preds from {hub.runs_repo()}"):
            hub.pull([f"preds/t2_text_{SPLIT}_*"])
        load_table.clear()


def pick_runs() -> list[str]:
    runs = list_runs(SPLIT)
    scored = [name for name, path in runs.items() if scores_path(path).exists()]
    unscored = [name for name in runs if name not in scored]
    if not scored:
        st.error(f"No scored {SPLIT} preds in preds/. Score them first: `make reproduce`")
        st.stop()
    chosen = st.sidebar.multiselect(
        "Runs", scored, default=[name for name in DEFAULT_RUNS if name in scored] or scored[:1]
    )
    if unscored:
        st.sidebar.caption("Not scored yet (`make reproduce`): " + ", ".join(unscored))
    if not chosen:
        st.info("Pick at least one run in the sidebar.")
        st.stop()
    return chosen


def filter_rows(table: pd.DataFrame) -> pd.DataFrame:
    for field in FILTER_FIELDS:
        if field in table and table[field].notna().any():
            values = st.sidebar.multiselect(field.capitalize(), sorted(table[field].dropna().unique()))
            if values:
                table = table[table[field].isin(values)]
    text = st.sidebar.text_input("Search question or gold answer")
    if text:
        hit = table["question"].str.contains(text, case=False, regex=False)
        hit |= table["gold"].str.contains(text, case=False, regex=False)
        table = table[hit]
    return table


def sort_rows(table: pd.DataFrame, runs: list[str]) -> pd.DataFrame:
    orders = [ORDER_DATASET] + [f"F1: {run}" for run in runs]
    if len(runs) > 1:
        orders += [ORDER_GAP, ORDER_SPREAD]
    order = st.sidebar.selectbox("Sort by", orders)
    if order == ORDER_DATASET:
        return table
    if order == ORDER_GAP:
        run_a = st.sidebar.selectbox("Run A", runs, index=len(runs) - 1)
        run_b = st.sidebar.selectbox("Run B", runs, index=0)
        key = table[f1_col(run_a)] - table[f1_col(run_b)]
        st.sidebar.caption("Key = F1(A) - F1(B)")
    elif order == ORDER_SPREAD:
        f1s = table[[f1_col(run) for run in runs]]
        key = f1s.max(axis=1) - f1s.min(axis=1)
    else:
        key = table[f1_col(order.removeprefix("F1: "))]
    ascending = st.sidebar.toggle("Lowest first", value=True)
    return table.loc[key.sort_values(ascending=ascending, kind="stable").index]


def step(delta: int, n_rows: int) -> None:
    st.session_state.position = min(max(st.session_state.position + delta, 1), n_rows)


def current_example(table: pd.DataFrame) -> pd.Series:
    if "position" not in st.session_state or st.session_state.position > len(table):
        st.session_state.position = 1
    return table.iloc[st.session_state.position - 1]


def example_picker(where, n_rows: int) -> None:
    """Previous / number / Next in one row across `where`; the buttons and the box are in the same session state."""
    previous, counter, following = where.columns([1.15, 1.35, 1.0], vertical_alignment="bottom", gap="small")
    previous.button("Previous", on_click=step, args=(-1, n_rows), width="stretch")
    counter.number_input(f"Example 1-{n_rows}", 1, n_rows, key="position", help="In the sidebar order")
    following.button("Next", on_click=step, args=(1, n_rows), width="stretch")


IMAGE_COLUMNS = [1, 2]  # image column : text column, the same on both pages so the square frame has the same size

# every image sits in a square frame: the whole picture scaled to fit its larger side, the rest is a neutral
# background, so the layout does not jump when the next example has another shape
SQUARE_FRAME_CSS = """
[data-testid="stImage"] img {
  width: 100%; aspect-ratio: 1 / 1; object-fit: contain; background: rgba(128, 128, 128, 0.12); border-radius: 6px;
}
"""


def image_frame(css: str = "") -> None:
    """Square frames for every st.image on the page (plus `css` for the page), a click on an image opens it fullscreen.

    st.image has no click handler, so a small script (st.html with JavaScript) installs one listener in the page, once,
    that listens for clicks on st.image images; it needs only Streamlit's `stImage` test id."""
    st.markdown(f"<style>{SQUARE_FRAME_CSS}{css}</style>", unsafe_allow_html=True)
    st.html(INSTALL_FULLSCREEN, unsafe_allow_javascript=True)


def show_example(row: pd.Series, runs: list[str], n_rows: int) -> None:
    image, text = st.columns(IMAGE_COLUMNS)
    if Path(row["image_path"]).is_file():
        image.image(row["image_path"])
    else:
        image.warning(f"Image not found: {row['image_path']}. Run `python scripts/download_data.py {SPLIT}`")
    tags = [f"{field}: {row[field]}" for field in FILTER_FIELDS if field in row and pd.notna(row[field])]
    image.caption(" · ".join([f"id {row['id'][:12]}", *tags]))
    example_picker(image, n_rows)
    image.markdown(f"**Question.** {row['question']}")
    image.markdown(f"**Gold answer.** {row['gold']}")

    base = runs[0]
    text.caption(f"Delta: F1 minus the first run ({base})")
    for run in runs:
        box = text.container(border=True)
        f1 = row[f1_col(run)]
        delta = None if run == base else f"{f1 - row[f1_col(base)]:+.3f}"
        box.metric(run, f"{f1:.3f}", delta)
        box.write(row[answer_col(run)] or "_(empty answer)_")


def show_list(table: pd.DataFrame, runs: list[str]) -> None:
    with st.expander(f"All {len(table)} shown examples"):
        columns = ["question", "gold", *[f1_col(run) for run in runs]]
        config = {"question": st.column_config.TextColumn(width="large")}
        st.dataframe(table[columns], hide_index=True, column_config=config)


TIGHT_TOP_CSS = """<style>
[data-testid="stMainBlockContainer"] { padding-top: 4.25rem; }
[data-testid="stMainBlockContainer"] h1 { padding: 0 0 0.75rem; }
[data-testid="stSidebarHeader"] { display: none; }
.st-key-page_tag { margin-bottom: -0.9rem; }
/* the <style> and script holders are invisible but would each add a layout gap */
[data-testid="stElementContainer"]:has(style), [data-testid="stElementContainer"]:has([data-testid="stHtml"]) {
  position: absolute;
}
[data-testid="stSidebarUserContent"] { padding-top: 1rem; }
</style>"""


def page_title(title: str) -> None:
    with st.container(key="page_tag"):
        st.badge("Task 2", color="blue")  # a tag: the viewer shows Task 2 runs only
    st.title(title)


def browse_page() -> None:
    page_title("Viewer")
    image_frame()
    require_dev_data()
    pull_button()
    runs = pick_runs()
    table = load_table(tuple(runs))
    st.sidebar.caption(f"{len(table)} {SPLIT} examples answered by every chosen run")
    table = sort_rows(filter_rows(table), runs)
    if table.empty:
        st.info("No example matches the filters.")
        return
    show_example(current_example(table), runs, len(table))
    st.divider()
    show_list(table, runs)


# ---------------------------------------------------------------- Chat

NO_ADAPTER = "base model (no adapter)"
SOURCE_DEV = "dev example"
SOURCE_UPLOAD = "upload"
CHAT_HEIGHT = 450  # px; the least the chat box gets, it is stretched to the window height by CHAT_BOX_CSS
# the chat box fills the window: the height of the window minus the title above it and the input under it. The border
# and the height belong to the layout wrapper around the keyed block, so both get the height.
CHAT_BOX_CSS = """
html body [data-testid="stLayoutWrapper"]:has(> .st-key-chat_box) {
  height: calc(100vh - 390px) !important; min-height: calc(100vh - 390px) !important;
}
html body .st-key-chat_box { height: 100% !important; }
"""


@st.cache_resource(max_entries=1, show_spinner=False)  # one model in memory: another adapter replaces it
def chat_model(adapter: str | None, device: str) -> tuple:
    return chat.load_chat_model(adapter, device)


@st.cache_data
def dev_rows() -> list[dict]:
    return load_split("qa", SPLIT)


def pull_adapter_form() -> None:
    """Sidebar field that downloads <owner>/mmcqa-<name> into models/<name>/, if HF_RUNS_REPO is set."""
    if not os.environ.get(hub.RUNS_REPO_ENV):
        return
    with st.sidebar.form("pull_adapter", border=False):
        name = st.text_input("Download an adapter from the Hub", placeholder="lora_r16_n4000").strip()
        if st.form_submit_button("Download", width="stretch") and name:
            try:
                with st.spinner(f"Downloading {hub.adapter_repo(name)}"):
                    hub.pull_adapter(name)
            except (ValueError, OSError) as err:  # bad name, missing repo, no access (HTTP errors are OSErrors)
                st.error(f"Could not download adapter {name}: {err}")


def pick_adapter() -> str | None:
    pull_adapter_form()
    names = chat.local_adapters()
    choice = st.sidebar.selectbox("Model", [NO_ADAPTER, *names], index=1 if names else 0)
    if not names:
        st.sidebar.caption("No adapters in models/. Get one: `python scripts/hub_sync.py pull-adapter <name>`")
    st.sidebar.caption(f"Base: {chat.BASE_MODEL}. Loads at the first question (and after a model change): ~1 min.")
    return None if choice == NO_ADAPTER else choice


def pick_dev_row() -> dict:
    """A dev example found by a word in its question or gold answer, from a drop-down of questions, or with Random."""
    require_dev_data()
    rows = dev_rows()
    text = st.sidebar.text_input("Search question or gold answer").strip().lower()
    if text:
        rows = [r for r in rows if text in r["question"].lower() or text in r["answer"].lower()]
    if not rows:
        st.info("No dev example matches the search.")
        st.stop()
    by_id = {r["id"]: r for r in rows}
    if st.session_state.get("dev_id") not in by_id:  # first run, or the search removed the earlier choice
        st.session_state.pop("dev_id", None)

    def choose_random() -> None:
        st.session_state.dev_id = random.choice(list(by_id))

    def label(id_: str) -> str:
        return by_id[id_]["question"][:90]

    st.sidebar.button("Random example", on_click=choose_random, width="stretch")
    st.sidebar.selectbox(f"Dev example ({len(rows)})", list(by_id), format_func=label, key="dev_id")
    return by_id[st.session_state.dev_id]


def pick_image() -> dict:
    """The asked image: {"key", "image", "id", "question", "gold"}; id, question and gold only for dev examples."""
    source = st.sidebar.radio("Image", [SOURCE_DEV, SOURCE_UPLOAD], horizontal=True)
    if source == SOURCE_UPLOAD:
        upload = st.sidebar.file_uploader("Image file", type=["jpg", "jpeg", "png", "webp"])
        if upload is None:
            st.info("Upload an image in the sidebar.")
            st.stop()
        image = Image.open(upload).convert("RGB")
        return {"key": f"upload {upload.file_id}", "image": image, "id": None, "question": "", "gold": None}
    row = pick_dev_row()
    if not Path(row["image_path"]).is_file():
        st.warning(f"Image not found: {row['image_path']}. Run `python scripts/download_data.py {SPLIT}`")
        st.stop()
    image = Image.open(row["image_path"]).convert("RGB")
    return {"key": row["id"], "image": image, "id": row["id"], "question": row["question"], "gold": row["answer"]}


def ask(question: str, picked: dict, adapter: str | None, prompt_id: str) -> None:
    """Answers one question and adds the turn to the chat history of the session."""
    try:
        prompt = build_prompt(question, prompt_id, picked["id"])
        device = chat.pick_device()
        with st.spinner(f"Loading {adapter or chat.BASE_MODEL} on {device} (only once)"):
            processor, model = chat_model(adapter, device)
        with st.spinner("Answering"):
            answer = answer_image(processor, model, picked["image"], prompt, MAX_NEW_TOKENS)
    except ModuleNotFoundError as err:  # e.g. an install without torch
        st.error(f"{err}. The chat needs torch, transformers and peft: `pip install -r requirements.txt`.")
        return
    except (FileNotFoundError, KeyError) as err:  # train split, image index or knowledge base missing
        st.error(f"Prompt {prompt_id} cannot be built here: {err}")
        return
    gold = picked["gold"] if question == picked["question"] else None  # gold only for the dataset question
    f1 = None
    if gold:
        with st.spinner("Scoring (the first time it loads the BERTScore model)"):
            f1 = f1_one(answer, gold)
    turn = {"key": picked["key"], "question": question, "answer": answer, "gold": gold, "f1": f1}
    st.session_state.chat.append(turn | {"model": adapter or NO_ADAPTER, "prompt_id": prompt_id})


def show_turns(key: str) -> None:
    for turn in [t for t in st.session_state.chat if t["key"] == key]:
        st.chat_message("user").write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"] or "_(empty answer)_")
            st.caption(f"{turn['model']} · prompt {turn['prompt_id']}")
            if turn["gold"]:
                st.caption(f"Gold answer: {turn['gold']}")
                st.caption(f"BERTScore F1: {turn['f1']:.3f} (official scorer, mmBERT-base)")


# Runs in the page itself, once (guarded by window.mmcqaFullscreen): a second copy would only add another listener.
FULLSCREEN_SCRIPT = """
function show(src) {
  const overlay = document.createElement("div");
  overlay.style.cssText = "position:fixed;inset:0;z-index:999999;background:rgba(0,0,0,0.92);cursor:zoom-out;" +
    "display:flex;align-items:center;justify-content:center";
  const big = document.createElement("img");
  big.src = src;
  big.style.cssText = "max-width:96vw;max-height:96vh;object-fit:contain";
  overlay.appendChild(big);
  const close = () => { overlay.remove(); document.removeEventListener("keydown", onKey); };
  const onKey = (event) => { if (event.key === "Escape") close(); };
  overlay.addEventListener("click", close);
  document.addEventListener("keydown", onKey);
  document.body.appendChild(overlay);
}
// one listener for the whole page; only images of st.image (stImage) react
document.addEventListener("click", (event) => {
  const img = event.target;
  if (img.tagName === "IMG" && img.closest('[data-testid="stImage"]')) show(img.src);
});
const style = document.createElement("style");
style.textContent = '[data-testid="stImage"] img { cursor: zoom-in; }';
document.head.appendChild(style);
"""
# st.html drops a script-only snippet without running it, hence the empty <span>
INSTALL_FULLSCREEN = (
    "<span hidden></span><script>if (!window.mmcqaFullscreen) { window.mmcqaFullscreen = true;"
    + FULLSCREEN_SCRIPT
    + "}</script>"
)


def chat_page() -> None:
    page_title("Chat with model")
    image_frame(CHAT_BOX_CSS)
    st.session_state.setdefault("chat", [])
    adapter = pick_adapter()
    picked = pick_image()
    prompts = chat.chat_prompts(with_retrieval=picked["id"] is not None)
    default = chat.default_prompt(adapter, prompts)
    prompt_id = st.sidebar.selectbox("Prompt", prompts, index=prompts.index(default))
    st.sidebar.caption("Default: the adapter's training prompt. Each question is answered on its own, as in the eval.")
    if st.sidebar.button("Clear chat", width="stretch"):
        st.session_state.chat = []

    image, text = st.columns(IMAGE_COLUMNS)
    with image:  # the whole image, always in view: only the chat scrolls
        st.image(picked["image"], width="stretch")
    question = None
    if picked["id"] is not None:
        image.markdown(f"**Dataset question.** {picked['question']}")
        if image.button("Ask the dataset question"):
            question = picked["question"]
    chat_box = text.container(height=CHAT_HEIGHT, key="chat_box")
    typed = text.chat_input("Ask about this image")  # in a column it sits under the chat box, not at the page bottom
    question = typed or question
    with chat_box:
        if question:
            ask(question, picked, adapter, prompt_id)
        show_turns(picked["key"])


def main() -> None:
    st.set_page_config(page_title="MMCultureQA Task 2 viewer", layout="wide")
    st.markdown(TIGHT_TOP_CSS, unsafe_allow_html=True)
    st.sidebar.title("MMCultureQA")
    pages = [st.Page(browse_page, title="Browse runs", default=True), st.Page(chat_page, title="Chat")]
    st.navigation(pages, position="top").run()


main()
