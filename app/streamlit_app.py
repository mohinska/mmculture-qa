"""Task 2 predictions viewer: one dev example at a time, with the answers and BERTScore F1 of several runs.

For error analysis and the poster demo. Reads preds/ and the per-example scores that `make reproduce` wrote;
nothing is generated or scored here.

    make viewer        # same as: streamlit run app/streamlit_app.py
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from mmcqa.t2_text.viewer import answer_col, build_table, f1_col, list_runs, scores_path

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


@st.cache_data
def load_table(run_names: tuple[str, ...]) -> pd.DataFrame:
    runs = list_runs(SPLIT)
    return build_table(SPLIT, {name: runs[name] for name in run_names})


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


def pick_example(table: pd.DataFrame) -> pd.Series:
    n_rows = len(table)
    if "position" not in st.session_state or st.session_state.position > n_rows:
        st.session_state.position = 1
    left, middle, right = st.columns([1, 3, 1], vertical_alignment="bottom")
    left.button("Previous", on_click=step, args=(-1, n_rows), width="stretch")
    middle.number_input(f"Example (1-{n_rows}, in the sidebar order)", 1, n_rows, key="position")
    right.button("Next", on_click=step, args=(1, n_rows), width="stretch")
    return table.iloc[st.session_state.position - 1]


def show_summary(table: pd.DataFrame, runs: list[str]) -> None:
    st.caption(f"Mean BERTScore F1 over the {len(table)} shown examples (official scorer, mmBERT-base)")
    for column, run in zip(st.columns(len(runs)), runs, strict=True):
        column.metric(run, f"{table[f1_col(run)].mean():.4f}")


def show_example(row: pd.Series, runs: list[str]) -> None:
    image, text = st.columns([2, 3])
    if Path(row["image_path"]).is_file():
        image.image(row["image_path"])
    else:
        image.warning(f"Image not found: {row['image_path']}. Run `python scripts/download_data.py {SPLIT}`")
    tags = [f"{field}: {row[field]}" for field in FILTER_FIELDS if field in row and pd.notna(row[field])]
    text.caption(" · ".join([f"id {row['id'][:12]}", *tags]))
    text.markdown(f"**Question.** {row['question']}")
    text.markdown(f"**Gold answer.** {row['gold']}")

    base = runs[0]
    st.caption(f"Delta: F1 minus the first run ({base})")
    for column, run in zip(st.columns(len(runs)), runs, strict=True):
        f1 = row[f1_col(run)]
        delta = None if run == base else f"{f1 - row[f1_col(base)]:+.3f}"
        column.metric(run, f"{f1:.3f}", delta)
        column.write(row[answer_col(run)] or "_(empty answer)_")


def show_list(table: pd.DataFrame, runs: list[str]) -> None:
    with st.expander(f"All {len(table)} shown examples"):
        columns = ["question", "gold", *[f1_col(run) for run in runs]]
        config = {"question": st.column_config.TextColumn(width="large")}
        st.dataframe(table[columns], hide_index=True, column_config=config)


def main() -> None:
    st.set_page_config(page_title="MMCultureQA Task 2 viewer", layout="wide")
    st.title("MMCultureQA, Task 2: predictions viewer")
    runs = pick_runs()
    table = load_table(tuple(runs))
    st.sidebar.caption(f"{len(table)} {SPLIT} examples answered by every chosen run")
    table = sort_rows(filter_rows(table), runs)
    if table.empty:
        st.info("No example matches the filters.")
        return
    show_summary(table, runs)
    st.divider()
    show_example(pick_example(table), runs)
    st.divider()
    show_list(table, runs)


main()
