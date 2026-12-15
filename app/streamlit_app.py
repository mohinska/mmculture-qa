"""MMCultureQA viewer: two pages in the top menu, a Task 1 / Task 2 switch at the top of the sidebar.

- Browse runs: one dev example at a time, with the answers and BERTScore F1 of several runs. For error analysis and
  the poster demo. Reads preds/ and the per-example scores that `make reproduce` wrote; nothing is generated or scored
  there. A sidebar list names what this machine lacks (data, runs on the Hugging Face Hub, scores, adapters, base
  model; docs/hub.md), and one button downloads all of it that can be downloaded.
  Task 1 adds the spoken question (audio player) and, for a cascade run, the transcript and its WER.
- Chat: a dev example or an uploaded image, a question, and the answer of Qwen3-VL-4B with or without a LoRA
  adapter from models/ (mmcqa.t2_text.chat). The model loads at the first question only, so browsing stays light.
  Needs torch, transformers and peft, and a GPU or Apple Silicon to be quick (an Intel Mac runs it on the CPU with
  torch 2.2.2, slowly and without the F1 of the answer: the scorer needs torch >= 2.6). In Task 1 the question is spoken
  (a dev example's audio, an uploaded file or the microphone): Whisper transcribes it, then the same VLM answers
  (the cascade; the end-to-end model is not in the chat).

    make viewer        # same as: streamlit run app/streamlit_app.py
"""

import random
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from mmcqa.common.data import load_split, split_path
from mmcqa.common.metrics import f1_one, wer_one
from mmcqa.t1_speech import speech
from mmcqa.t1_speech import viewer as speech_viewer
from mmcqa.t2_text import chat, missing
from mmcqa.t2_text import viewer as text_viewer
from mmcqa.t2_text.prompts import build_prompt
from mmcqa.t2_text.viewer import answer_col, f1_col, scores_path
from mmcqa.t2_text.vlm import MAX_NEW_TOKENS, answer_image

SPLIT = "dev"  # the only split with gold answers
VIEWERS = {1: speech_viewer, 2: text_viewer}  # task -> module with list_runs() and build_table()
DEFAULT_RUNS = {  # Task 2: zero-shot baseline, best prompt, LoRA; Task 1: the first scored runs
    2: (
        "Qwen3-VL-4B-Instruct_gold_style_v1",
        "Qwen3-VL-4B-Instruct_fewshot_length_v1",
        "Qwen3-VL-4B-Instruct-lora_r16_n4000_gold_style_v1",
    ),
    1: (),
}
CHAT_ASR = [speech.DEFAULT_ASR, "whisper-small.en"]  # the model of the cascade runs and a fast one for a CPU
FILTER_FIELDS = ("country", "category", "subcategory")
SEARCH_KEY = "browse_search"
LIST_KEY = "browse_list"
CHAT_SEARCH_KEY = "chat_search"
CHAT_LIST_KEY = "chat_list"
ORDER_DATASET = "dataset order"
ORDER_GAP = "F1 gap between two runs"
ORDER_SPREAD = "F1 spread across runs (max - min)"


def require_dev_data() -> None:
    """On a machine without the dev data (data/ is not in git): a hint to the sidebar button instead of a traceback."""
    if split_path("qa", SPLIT).exists():
        return
    st.warning(f"The {SPLIT} data is not on this machine (data/ is not in git, the dataset is CC BY-NC).")
    st.info("Download it with the button in the sidebar (needs `HF_TOKEN` in `.env`).")
    st.stop()


@st.cache_data
def load_table(task: int, run_names: tuple[str, ...]) -> pd.DataFrame:
    runs = VIEWERS[task].list_runs(SPLIT)
    return VIEWERS[task].build_table(SPLIT, {name: runs[name] for name in run_names})


@st.cache_data
def example_audio() -> dict[str, str]:
    return speech_viewer.audio_paths(SPLIT)


@st.cache_data(ttl=60, show_spinner=False)  # a run uploaded from Colab shows up within a minute
def hub_preds(task: int) -> list[str] | None:
    return missing.hub_preds(task)


@st.cache_data(ttl=60, show_spinner=False)
def hub_adapters() -> list[str] | None:
    return missing.hub_adapters()


DOWNLOADABLE = {"Data", "Runs", "Models"}  # what the button can fetch; Settings and Scores need a local action


def missing_panel(task: int) -> None:
    """Sidebar list of what this machine lacks, by category, and one button that downloads all of it."""
    found = missing.find(task, hub_preds(task), hub_adapters())
    if not found:
        return
    box = st.sidebar.expander(f"Missing on this machine ({sum(map(len, found.values()))})", expanded=True)
    for category, items in found.items():
        box.markdown(f"**{category}**" + "".join(f"\n- {item}" for item in items))
    if "Scores" in found:
        box.caption("Scores the Hub does not have: `make reproduce` writes them, the button cannot.")
    for error in st.session_state.pop("fetch_errors", []):
        box.error(error)
    if not DOWNLOADABLE.intersection(found):
        return
    if box.button("Download everything", type="primary", width="stretch"):
        with st.spinner("Downloading: the data and the base model can take several minutes"):
            st.session_state.fetch_errors = missing.fetch(task, found, hub_adapters())
        for cached in (hub_preds, hub_adapters, load_table, dev_rows):
            cached.clear()
        st.rerun()


SYSTEMS = {"All": "", "Cascade (Whisper + VLM)": "cascade_", "End-to-end (Qwen2.5-Omni)": "e2e_"}  # Task 1 run prefixes


def pick_runs(task: int) -> list[str]:
    runs = VIEWERS[task].list_runs(SPLIT)
    if task == 1:  # the two kinds of system have different columns (transcript and WER only for the cascade)
        prefix = SYSTEMS[st.sidebar.radio("System", list(SYSTEMS))]
        runs = {name: path for name, path in runs.items() if name.startswith(prefix)}
    scored = [name for name, path in runs.items() if scores_path(path).exists()]
    unscored = [name for name in runs if name not in scored]
    if not scored:
        st.error(
            f"No scored {SPLIT} runs of this system in preds/. Download them (the panel in the sidebar lists "
            "what the Hub has) or score your own: `make reproduce`"
        )
        st.stop()
    chosen = st.sidebar.multiselect(
        "Runs", scored, default=[name for name in DEFAULT_RUNS[task] if name in scored] or scored[:2]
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
    text = st.session_state.get(SEARCH_KEY, "")  # the box is in the list at the bottom of the page (show_list)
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


def show_example(row: pd.Series, runs: list[str], n_rows: int, task: int) -> None:
    image, text = st.columns(IMAGE_COLUMNS)
    if Path(row["image_path"]).is_file():
        image.image(row["image_path"])
    else:
        image.warning(f"Image not found: {row['image_path']}. Run `python scripts/download_data.py {SPLIT}`")
    tags = [f"{field}: {row[field]}" for field in FILTER_FIELDS if field in row and pd.notna(row[field])]
    image.caption(" · ".join([f"id {row['id'][:12]}", *tags]))
    example_picker(image, n_rows)
    if task == 1:
        show_spoken_question(image, row["id"])
    image.markdown(f"**Question.** {row['question']}")
    image.markdown(f"**Gold answer.** {row['gold']}")

    base = runs[0]
    text.caption(f"Delta: F1 minus the first run ({base})")
    for run in runs:
        box = text.container(border=True)
        f1 = row[f1_col(run)]
        delta = None if run == base else f"{f1 - row[f1_col(base)]:+.3f}"
        box.metric(run, f"{f1:.3f}", delta)
        heard = row.get(speech_viewer.transcript_col(run))
        if pd.notna(heard):  # a cascade run: what the speech recognition heard
            wer = row[speech_viewer.wer_col(run)]
            box.caption(f"Heard: {heard}" + (f" (WER {wer:.2f})" if pd.notna(wer) else ""))
        box.write(row[answer_col(run)] or "_(empty answer)_")


def show_spoken_question(where, example_id: str) -> None:
    """Audio player of a Task 1 example under its image, or the command that downloads the audio."""
    path = example_audio().get(example_id)
    if path and Path(path).is_file():
        where.audio(path)
    else:
        where.caption(f"Audio not on this machine: `python scripts/download_data.py {SPLIT} --task sqa`")


def open_selected_row() -> None:
    """Callback of the list: a click on a row makes it the current example (runs before the page is redrawn)."""
    rows = st.session_state[LIST_KEY].selection.rows
    if rows:
        st.session_state.position = rows[0] + 1


def show_list(table: pd.DataFrame, runs: list[str]) -> None:
    """The search box and the table of every shown example; a click on a row opens that example above."""
    with st.expander(f"All {len(table)} shown examples"):
        st.text_input("Search question or gold answer", key=SEARCH_KEY)
        columns = ["question", "gold", *[f1_col(run) for run in runs]]
        config = {"question": st.column_config.TextColumn(width="large")}
        st.dataframe(
            table[columns],
            hide_index=True,
            column_config=config,
            key=LIST_KEY,
            on_select=open_selected_row,
            selection_mode="single-row",
        )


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


def page_title(title: str, task: int) -> None:
    with st.container(key="page_tag"):
        st.badge(f"Task {task}", color="blue")
    st.title(title)


def browse_page(task: int) -> None:
    page_title("Viewer", task)
    image_frame()
    require_dev_data()
    runs = pick_runs(task)
    table = load_table(task, tuple(runs))
    st.sidebar.caption(f"{len(table)} {SPLIT} examples answered by every chosen run")
    table = sort_rows(filter_rows(table), runs)
    if table.empty:
        st.info("No example matches the filters.")
    else:
        show_example(current_example(table), runs, len(table), task)
        st.divider()
    show_list(table, runs)  # also when empty: it holds the search box, which has to be cleared


# ---------------------------------------------------------------- Chat

NO_ADAPTER = "base model (no adapter)"
SOURCE_DEV = "dev example"
SOURCE_UPLOAD = "upload"
CHAT_HEIGHT = 450  # px; the least the chat box gets, it is stretched to the window height by CHAT_BOX_CSS
# the chat box fills the window: the height of the window minus the title above it and the input under it. The border
# and the height belong to the layout wrapper around the keyed block, so both get the height.
CHAT_BOX_CSS = """
html body [data-testid="stLayoutWrapper"]:has(> .st-key-chat_box) {
  height: calc(100vh - OFFSETpx) !important; min-height: calc(100vh - OFFSETpx) !important;
}
html body .st-key-chat_box { height: 100% !important; }
"""
BELOW_CHAT_BOX = {2: 390, 1: 470}  # px above and under the box; Task 1 has the (taller) recorder under it


@st.cache_resource(max_entries=1, show_spinner=False)  # one model in memory: another adapter replaces it
def chat_model(adapter: str | None, device: str) -> tuple:
    return chat.load_chat_model(adapter, device)


@st.cache_data
def dev_rows() -> list[dict]:
    return load_split("qa", SPLIT)


def pick_adapter() -> str | None:
    names = chat.local_adapters()
    choice = st.sidebar.selectbox("Model", [NO_ADAPTER, *names], index=1 if names else 0)
    if not names:
        st.sidebar.caption("No adapters in models/. Get one: `python scripts/hub_sync.py pull-adapter <name>`")
    st.sidebar.caption("Loads at the first question and after a model change: ~1 min.")
    return None if choice == NO_ADAPTER else choice


def searched_dev_rows() -> list[dict]:
    """The dev examples whose question or gold answer has the text of the search box (all of them without a text)."""
    text = st.session_state.get(CHAT_SEARCH_KEY, "").strip().lower()
    rows = dev_rows()
    if text:
        rows = [r for r in rows if text in r["question"].lower() or text in r["answer"].lower()]
    return rows


def open_chat_row() -> None:
    """Callback of the chat list: a click on a row selects that dev example (runs before the page is redrawn)."""
    picked = st.session_state[CHAT_LIST_KEY].selection.rows
    if picked:
        st.session_state.dev_id = searched_dev_rows()[picked[0]]["id"]


def show_dev_list() -> None:
    """The search box and the table of the found dev examples; a click on a row asks about that example."""
    rows = searched_dev_rows()
    with st.expander(f"All {len(rows)} shown examples"):
        st.text_input("Search question or gold answer", key=CHAT_SEARCH_KEY)
        table = pd.DataFrame(rows, columns=["question", "answer"]).rename(columns={"answer": "gold"})
        config = {"question": st.column_config.TextColumn(width="large")}
        st.dataframe(
            table,
            hide_index=True,
            column_config=config,
            key=CHAT_LIST_KEY,
            on_select=open_chat_row,
            selection_mode="single-row",
        )


def pick_dev_row() -> dict:
    """A dev example: the Random button, or a click in the list under the chat (the first one at the start)."""
    require_dev_data()
    rows = searched_dev_rows()
    if not rows:
        st.info("No dev example matches the search.")
        show_dev_list()  # it holds the search box, which has to be cleared
        st.stop()
    by_id = {r["id"]: r for r in rows}
    if st.session_state.get("dev_id") not in by_id:  # first run, or the search removed the earlier choice
        st.session_state.dev_id = next(iter(by_id))

    def choose_random() -> None:
        st.session_state.dev_id = random.choice(list(by_id))

    st.sidebar.button("Random example", on_click=choose_random, width="stretch")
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


def bertscore_available() -> bool:
    """Is torch new enough for the scorer? Its mmBERT checkpoint is a .bin file, which transformers loads only with
    torch >= 2.6; an Intel Mac gets torch 2.2.2 (requirements.txt), so the chat answers there without a score."""
    from importlib.metadata import version

    from packaging.version import Version

    return Version(version("torch").split("+")[0]) >= Version("2.6")


def ask(
    question: str,
    picked: dict,
    adapter: str | None,
    prompt_id: str,
    task: int,
    dataset_question: bool,
    note: str | None = None,
) -> None:
    """Answers one question and adds the turn to the chat history of the session.

    dataset_question: the question is the dev example's own (its gold answer is shown and scored).
    note: a line under the question, e.g. what the speech recognition heard."""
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
    gold = picked["gold"] if dataset_question else None
    f1 = None
    if gold and bertscore_available():
        with st.spinner("Scoring (the first time it loads the BERTScore model)"):
            f1 = f1_one(answer, gold)
    turn = {"key": picked["key"], "task": task, "question": question, "note": note, "answer": answer}
    turn |= {"gold": gold, "f1": f1}
    st.session_state.chat.append(turn | {"model": adapter or NO_ADAPTER, "prompt_id": prompt_id})


def show_turns(key: str, task: int) -> None:
    for turn in [t for t in st.session_state.chat if t["key"] == key and t["task"] == task]:
        with st.chat_message("user"):
            st.write(turn["question"])
            if turn["note"]:
                st.caption(turn["note"])
        with st.chat_message("assistant"):
            st.write(turn["answer"] or "_(empty answer)_")
            st.caption(f"{turn['model']} · prompt {turn['prompt_id']}")
            if turn["gold"]:
                st.caption(f"Gold answer: {turn['gold']}")
                if turn["f1"] is None:
                    st.caption("BERTScore F1 is not computed: the scorer needs torch >= 2.6 (an Intel Mac has 2.2.2).")
                else:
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


@st.cache_data(show_spinner=False, max_entries=16)
def transcribe_audio(audio: bytes, suffix: str, asr_model: str) -> str:
    """The Whisper transcript of an audio clip (the bytes of a file), kept for a repeated clip."""
    with tempfile.NamedTemporaryFile(suffix=suffix) as clip:
        clip.write(audio)
        clip.flush()
        return speech.transcribe([clip.name], model=asr_model)[0]


def pick_asr() -> str:
    asr_model = st.sidebar.selectbox("Speech recognition", CHAT_ASR, index=CHAT_ASR.index(speech.DEFAULT_ASR))
    backend = speech.default_backend()
    st.sidebar.caption(f"Whisper, {backend} backend. On a CPU use whisper-small.en: the large ones are slow.")
    return asr_model


def new_audio(key: str, file) -> tuple | None:
    """(bytes, suffix, from the dataset) of a recorded or uploaded clip, once: the widget keeps it on every rerun."""
    if file is None or st.session_state.get(f"asked_{key}") == file.file_id:
        return None
    st.session_state[f"asked_{key}"] = file.file_id
    return file.getvalue(), Path(file.name).suffix or ".wav", False


def ask_spoken(clip: tuple, picked: dict, adapter: str | None, prompt_id: str, asr_model: str) -> None:
    """The cascade: Whisper transcribes the clip, the VLM answers the transcript."""
    audio, suffix, from_dataset = clip
    try:
        with st.spinner(f"Transcribing with {asr_model} (the first time it loads the model)"):
            transcript = transcribe_audio(audio, suffix, asr_model)
    except ModuleNotFoundError as err:
        st.error(f"{err}. Speech recognition needs the ASR packages: `pip install -r requirements.txt`.")
        return
    except (RuntimeError, ValueError, OSError) as err:  # an audio file that cannot be decoded
        st.error(f"Could not transcribe the audio: {err}")
        return
    if not transcript:
        st.warning("The speech recognition heard nothing in this clip.")
        return
    note = f"Heard by {asr_model}"
    if from_dataset:  # the text question of the example is the reference
        note += f", WER {wer_one(transcript, picked['question']):.2f} against its text question"
    ask(transcript, picked, adapter, prompt_id, task=1, dataset_question=from_dataset, note=note)


def chat_page(task: int) -> None:
    page_title("Chat with model", task)
    spoken = task == 1
    image_frame(CHAT_BOX_CSS.replace("OFFSET", str(BELOW_CHAT_BOX[task])))
    st.session_state.setdefault("chat", [])
    adapter = pick_adapter()
    picked = pick_image()
    prompts = chat.chat_prompts(with_retrieval=picked["id"] is not None)
    default = chat.default_prompt(adapter, prompts)
    prompt_id = st.sidebar.selectbox("Prompt", prompts, index=prompts.index(default))
    st.sidebar.caption("Default: the adapter's training prompt.")
    if spoken:
        asr_model = pick_asr()
        upload = st.sidebar.file_uploader("Audio file with the question", type=["wav", "mp3", "flac", "ogg"])
        st.sidebar.caption("Cascade: Whisper transcript, then the VLM above. The end-to-end model is not in the chat.")
    if st.sidebar.button("Clear chat", width="stretch"):
        st.session_state.chat = []

    image, text = st.columns(IMAGE_COLUMNS)
    with image:  # the whole image, always in view: only the chat scrolls
        st.image(picked["image"], width="stretch")
    question = clip = None
    if picked["id"] is not None:
        image.markdown(f"**Dataset question.** {picked['question']}")
        if spoken:
            show_spoken_question(image, picked["id"])
        dataset_audio = example_audio().get(picked["id"]) if spoken else None
        if spoken and not dataset_audio:
            pass  # show_spoken_question said how to get the audio
        elif image.button("Ask the dataset audio" if spoken else "Ask the dataset question"):
            if spoken:
                clip = (Path(dataset_audio).read_bytes(), Path(dataset_audio).suffix, True)
            else:
                question = picked["question"]
    chat_box = text.container(height=CHAT_HEIGHT, key="chat_box")
    if spoken:  # in a column it sits under the chat box, not at the page bottom
        clip = clip or new_audio("mic", text.audio_input("Ask by voice")) or new_audio("upload", upload)
    else:
        question = text.chat_input("Ask about this image") or question
    with chat_box:
        if clip:
            ask_spoken(clip, picked, adapter, prompt_id, asr_model)
        elif question:
            ask(question, picked, adapter, prompt_id, task=2, dataset_question=question == picked["question"])
        show_turns(picked["key"], task)
    if picked["id"] is not None:
        show_dev_list()


def browse_current_task() -> None:
    browse_page(st.session_state.task)


def chat_current_task() -> None:
    chat_page(st.session_state.task)


def main() -> None:
    st.set_page_config(page_title="MMCultureQA viewer", layout="wide")
    st.markdown(TIGHT_TOP_CSS, unsafe_allow_html=True)
    st.sidebar.title("MMCultureQA")
    st.sidebar.radio("Task", [1, 2], index=1, format_func=lambda task: f"Task {task}", horizontal=True, key="task")
    missing_panel(st.session_state.task)
    pages = [
        st.Page(browse_current_task, title="Browse runs", url_path="browse", default=True),
        st.Page(chat_current_task, title="Chat", url_path="chat"),
    ]
    st.navigation(pages, position="top").run()


main()
