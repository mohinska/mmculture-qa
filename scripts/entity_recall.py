"""Entity recall of Task 2 runs: how many cultural entities of the gold answer the answers name.

BERTScore does not see a wrong entity; this does.

Reads the dev gold and the preds files, writes results/t2_text/<preds name>.entity.json for each (the BERTScore file
of the run is not touched). Needs spaCy and its model (requirements.txt).

    python scripts/entity_recall.py                                  # every Task 2 dev run in preds/
    python scripts/entity_recall.py preds/t2_text_dev_en_<run>.jsonl --examples 5
"""

import argparse
import json
from datetime import date
from pathlib import Path

from mmcqa.common.data import check_ids, load_jsonl, load_split, require_answers, result_path
from mmcqa.t2_text import entity_recall as er
from mmcqa.t2_text.viewer import list_runs

SPLIT = "dev"  # the only split with gold answers


def entity_result_path(preds_file: Path) -> Path:
    """results/t2_text/<preds name>.entity.json, next to the BERTScore file of the run."""
    return result_path(preds_file).with_suffix(".entity.json")


def settings(gold_entities: dict[str, list[str]]) -> dict:
    """What the numbers depend on: the NER model, the labels, the lenient share and the gold entity counts."""
    import spacy

    return {
        "split": SPLIT,
        "spacy": spacy.__version__,
        "spacy_model": er.SPACY_MODEL,
        "labels": sorted(er.ENTITY_LABELS),
        "lenient_share": er.LENIENT_SHARE,
        "gold_entities": sum(map(len, gold_entities.values())),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", nargs="*", type=Path, help="preds files (default: every Task 2 dev run)")
    ap.add_argument("--examples", type=int, default=0, help="also print this many answers that miss most entities")
    args = ap.parse_args()

    files = args.preds or list(list_runs(SPLIT).values())
    gold = load_split("qa", SPLIT)
    assert not check_ids(gold)["duplicates"], f"ids in the {SPLIT} split are not unique"
    gold_entities = er.gold_entities(er.load_nlp(), gold)
    info = settings(gold_entities)

    for preds_file in files:
        preds = load_jsonl(preds_file)
        require_answers(preds, preds_file)
        result = er.score_run(gold_entities, preds) | {"date": date.today().isoformat(), "settings": info}
        out = entity_result_path(preds_file)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        strict, lenient = result["entity_recall_strict"], result["entity_recall_lenient"]
        print(f"{preds_file.name}: strict {strict:.3f}, lenient {lenient:.3f}", end=" ")
        print(f"(n={result['n_with_entities']} with entities of {result['n']})")
        for row in er.worst_examples(gold_entities, preds, args.examples):
            print(f"    missed {row['missed']} of {row['entities']}: {row['answer']}")


if __name__ == "__main__":
    main()
