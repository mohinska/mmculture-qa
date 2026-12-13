"""mmcqa.t2_text.selftrain: rows, targets and advantages for rejection sampling and GRPO (no model, no data)."""

import json

import pytest

from mmcqa.t2_text import selftrain


def fake_score(answer: str, gold: str) -> float:
    """1 for the gold answer itself, 0.9 for a longer version of it, 0.5 otherwise."""
    if answer == gold:
        return 1.0
    return 0.9 if answer.startswith(gold) else 0.5


@pytest.fixture
def train_split(fake_data):
    """data/qa/mena/train_en.jsonl with 10 rows (unique ids t0-t9)."""
    rows = [{"id": f"t{k}", "image": f"images/t{k}.jpg", "question": f"q{k}", "answer": f"a{k}"} for k in range(10)]
    path = fake_data / "qa" / "mena" / "train_en.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


def test_unseen_rows_are_the_train_rows_outside_the_training_subset(train_split):
    unseen = selftrain.unseen_rows(n_seen=4, seed=0)

    seen = {r["id"] for r in selftrain.load_split("qa", "train", n=4, seed=0)}
    assert len(unseen) == 6
    assert not seen & {r["id"] for r in unseen}
    assert [r["id"] for r in unseen] == [r["id"] for r in train_split if r["id"] not in seen]  # file order


def test_split_val_is_seeded_and_disjoint():
    rows = [{"id": f"r{k}"} for k in range(20)]

    val, pool = selftrain.split_val(rows, 5, seed=1)

    assert (val, pool) == selftrain.split_val(rows, 5, seed=1)
    assert len(val) == 5 and len(pool) == 15
    assert {r["id"] for r in val}.isdisjoint(r["id"] for r in pool)


def test_best_samples_keep_the_closest_candidate_above_the_threshold():
    candidates = {"a": ["xyz", "abc1", "abc1"], "b": ["zzz", "yyy"]}

    chosen = selftrain.best_samples(candidates, {"a": "abc", "b": "qqq"}, threshold=0.8, score=fake_score)

    assert chosen == [{"id": "a", "answer": "abc1", "f1": 0.9}]  # "b" never reaches 0.8


def test_best_samples_need_gold_for_every_id():
    with pytest.raises(ValueError, match="no gold answer"):
        selftrain.best_samples({"a": ["x"]}, {}, 0.5, score=fake_score)


def test_replace_answers_keeps_only_the_target_rows():
    rows = [{"id": "a", "answer": "gold a"}, {"id": "b", "answer": "gold b"}, {"id": "c", "answer": "gold c"}]

    out = selftrain.replace_answers(rows, [{"id": "c", "answer": "own c"}, {"id": "a", "answer": "own a"}])

    assert out == [{"id": "a", "answer": "own a"}, {"id": "c", "answer": "own c"}]  # file order of the rows


def test_replace_answers_reject_unknown_and_repeated_ids():
    rows = [{"id": "a", "answer": "x"}]
    with pytest.raises(ValueError, match="not in the rows"):
        selftrain.replace_answers(rows, [{"id": "z", "answer": "y"}])
    with pytest.raises(ValueError, match="twice"):
        selftrain.replace_answers(rows, [{"id": "a", "answer": "y"}, {"id": "a", "answer": "z"}])


def test_group_advantages_centre_the_group_and_floor_the_spread():
    assert sum(selftrain.group_advantages([0.8, 0.9, 1.0])) == pytest.approx(0)
    assert selftrain.group_advantages([0.9, 0.9, 0.9]) == [0.0, 0.0, 0.0]
    nearly_equal = selftrain.group_advantages([0.900, 0.902], std_floor=0.02)
    assert max(abs(a) for a in nearly_equal) < 0.1  # without the floor the pair would get +-1


def test_completion_ids_stop_after_the_first_end_token():
    generated = [[5, 6, 9, 0, 0], [5, 6, 7, 8, 9]]  # 9 ends an answer, 0 is padding after it

    assert selftrain.completion_ids(generated, {9}) == [[5, 6, 9], [5, 6, 7, 8, 9]]
    assert selftrain.completion_ids([[5, 6]], {9}) == [[5, 6]]  # cut by length: kept whole
