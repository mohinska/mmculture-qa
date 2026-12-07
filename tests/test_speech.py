"""mmcqa.t1_speech.speech: ASR resume and run settings, WER summary, cascade inputs, name check. No model is loaded."""

import pytest

from mmcqa.common import data
from mmcqa.t1_speech import speech


@pytest.fixture
def fake_asr(fake_data, tmp_path, monkeypatch):
    """transcribe() stub: echoes the reference question, except "img1" loses a word."""
    monkeypatch.setattr(data, "ASR_DIR", tmp_path / "asr")
    monkeypatch.setattr(speech, "RESULTS_DIR", tmp_path / "results")
    calls = []

    def transcribe(audio_paths, **kw):
        calls.append(list(audio_paths))
        return ["q1 x" if "img1_" in p else "q" + p.rsplit("_", 1)[1].split(".")[0] for p in audio_paths]

    monkeypatch.setattr(speech, "transcribe", transcribe)
    return calls


def test_run_asr_writes_one_row_per_question_and_resumes(fake_asr):
    out = speech.run_asr("dev", model="whisper-small.en", backend="ct2", batch_size=4)
    rows = data.load_jsonl(out)

    assert out == data.asr_path("dev", "whisper-small.en")
    assert [(r["id"], r["row_idx"]) for r in rows] == [(f"img{i}", k) for k, i in enumerate([0, 1, 2, 2, 3, 4])]
    assert {r["wer"] for r in rows if r["id"] != "img1"} == {0.0}

    speech.run_asr("dev", model="whisper-small.en", backend="ct2", batch_size=4)  # nothing left to do
    assert len(fake_asr) == 2 and len(data.load_jsonl(out)) == 6


def test_run_asr_with_initial_prompt_needs_a_tag(fake_asr):
    with pytest.raises(ValueError, match="tag"):
        speech.run_asr("dev", initial_prompt="Petra")


def test_asr_summary_counts_exact_transcripts(fake_asr):
    out = speech.run_asr("dev", model="whisper-small.en", backend="ct2")
    summary = speech.asr_summary(out, "dev")

    assert summary["n"] == 6
    assert summary["share_wer0"] == round(5 / 6, 4)  # img1 has an ASR error
    assert (speech.RESULTS_DIR / "asr" / f"asr_{out.stem}.json").exists()


def test_wer_uses_the_question_of_the_same_row(fake_asr):
    out = speech.run_asr("dev", model="whisper-small.en", backend="ct2")
    img2 = [r for r in data.load_jsonl(out) if r["id"] == "img2"]

    assert [r["wer"] for r in img2] == [0.0, 0.0]  # an image with two questions: each row uses its own


def test_cascade_inputs_swap_question_for_transcript(fake_data, tmp_path):
    asr_file = tmp_path / "asr.jsonl"
    data.save_jsonl([{"id": "img0", "transcript": "heard question"}], asr_file)

    rows = speech.cascade_inputs(asr_file, "dev", allow_missing=True)

    assert [(r["id"], r["question"], r["question_text"]) for r in rows] == [("img0", "heard question", "q0")]


def test_cascade_inputs_fail_on_a_missing_transcript(fake_data, tmp_path):
    asr_file = tmp_path / "asr.jsonl"
    data.save_jsonl([{"id": "img0", "transcript": "heard question"}], asr_file)

    with pytest.raises(ValueError, match="no transcript"):
        speech.cascade_inputs(asr_file, "dev")


def test_run_asr_refuses_to_resume_with_another_backend(fake_asr):
    speech.run_asr("dev", model="whisper-small.en", backend="ct2", n=2)

    with pytest.raises(ValueError, match="other settings"):
        speech.run_asr("dev", model="whisper-small.en", backend="mlx")


def test_asr_summary_reuses_the_stored_wer(fake_asr, monkeypatch):
    out = speech.run_asr("dev", model="whisper-small.en", backend="ct2")
    monkeypatch.setattr(speech, "wer_one", lambda hyp, ref: pytest.fail("wer recomputed"))

    assert speech.asr_summary(out, "dev")["n"] == 6


@pytest.mark.parametrize(("w", "name"), [(0, "0"), (0.05, "(0, .10]"), (0.25, "(.10, .25]"), (0.9, "> .50")])
def test_wer_bin_edges(w, name):
    assert speech.wer_bin(w) == name


def test_missed_names_ignores_case_and_first_word():
    assert speech.missed_names("What is Kushari in Cairo?", "what is the dish in cairo") == ["Kushari"]
