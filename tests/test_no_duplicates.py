"""No copied code blocks between (or inside) our .py files: a shared helper belongs in one place (STYLE.md, Scripts).

A block is WINDOW consecutive non-trivial lines, compared after stripping indentation. Imports, sys.path lines,
comments and lines like `)` or `],` are skipped, so only real logic counts.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FOLDERS = ("shared", "t1_speech", "t2_text")
VENDORED = ("shared/official_scorer", "shared/format_checker")  # organizers' code, kept as upstream
WINDOW = 6
TRIVIAL = re.compile(r"^(import |from |sys\.path|#|@)|^[\W_]*$")


def code_lines(path: Path) -> list[tuple[int, str]]:
    """(line number, stripped line) for the lines that count."""
    lines = []
    for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        text = line.strip()
        if text and not TRIVIAL.match(text):
            lines.append((no, text))
    return lines


def duplicate_blocks(paths: list[Path], window: int = WINDOW) -> list[list[str]]:
    """Start of each copied block ("file:line" of every copy). A longer copy is reported once, not per window."""
    seen: dict[tuple[str, ...], list[tuple[Path, int]]] = {}  # block -> (file, index in code_lines)
    numbers = {}
    for path in paths:
        lines = code_lines(path)
        numbers[path] = [no for no, _ in lines]
        for start in range(len(lines) - window + 1):
            block = tuple(text for _, text in lines[start : start + window])
            places = seen.setdefault(block, [])
            if not any(p == path and abs(k - start) < window for p, k in places):  # overlapping window
                places.append((path, start))
    copies = [places for places in seen.values() if len(places) > 1]
    starts = {tuple(places) for places in copies}
    return [
        [f"{p.relative_to(REPO)}:{numbers[p][k]}" for p, k in places]
        for places in copies
        if tuple((p, k - 1) for p, k in places) not in starts  # continues the block one line above
    ]


def our_py_files() -> list[Path]:
    return sorted(
        p
        for folder in FOLDERS
        for p in (REPO / folder).rglob("*.py")
        if not str(p.relative_to(REPO)).startswith(VENDORED)
    )


def test_no_copied_blocks():
    dups = duplicate_blocks(our_py_files())
    assert not dups, "same code in several places, move it into one function:\n" + "\n".join(map(str, dups[:10]))


def test_detector_finds_a_copy(tmp_path):
    body = "\n".join(f"x{i} = compute({i}, a, b)" for i in range(WINDOW)) + "\n"
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text("import os\n" + body, encoding="utf-8")
    b.write_text("y = 1\n" + body, encoding="utf-8")

    global REPO
    old, REPO = REPO, tmp_path
    try:
        assert duplicate_blocks([a, b]) == [["a.py:2", "b.py:2"]]
    finally:
        REPO = old
