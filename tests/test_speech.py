"""mmcqa.t1_speech.speech: ASR resume and run settings, WER summary, cascade inputs, name check. No model is loaded."""

import json
from pathlib import Path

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


def _tone(seconds: float = 1.0, rate: int = 16000):
    import numpy as np

    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype("float32")


@pytest.fixture
def fake_audio(fake_data):
    """A 24 kHz tone for every sqa row, at the path the jsonl gives."""
    import soundfile as sf

    for row in data.load_split("sqa", "dev"):
        Path(row["audio_path"]).parent.mkdir(parents=True, exist_ok=True)
        sf.write(row["audio_path"], _tone(rate=24000), 24000)


def test_augment_noise_has_the_requested_snr():
    import numpy as np

    clean = _tone()
    noise = speech.augment(clean, "noise10", seed=0) - clean
    snr_db = 10 * np.log10(np.mean(clean**2) / np.mean(noise**2))

    assert snr_db == pytest.approx(10.0, abs=0.01)


def test_augment_noise_is_the_same_for_the_same_seed():
    import numpy as np

    clean = _tone()

    assert np.array_equal(speech.augment(clean, "noise10", seed=1), speech.augment(clean, "noise10", seed=1))
    assert not np.array_equal(speech.augment(clean, "noise10", seed=1), speech.augment(clean, "noise10", seed=2))


def test_augment_speed_shortens_the_clip():
    assert len(speech.augment(_tone(), "speed110", seed=0)) == pytest.approx(16000 / 1.1, abs=1)


def test_run_asr_with_augment_needs_a_tag(fake_asr):
    with pytest.raises(ValueError, match="tag"):
        speech.run_asr("dev", augment="noise10")


def test_run_asr_transcribes_the_augmented_clips(fake_asr, fake_audio):
    import soundfile as sf

    out = speech.run_asr("dev", backend="ct2", augment="noise10", tag="whisper-small.en+noise10")
    clips = [p for batch in fake_asr for p in batch]

    assert all(p.startswith(str(out.parent / f"{out.stem}_audio")) for p in clips) and len(clips) == 6
    assert sf.info(clips[0]).samplerate == 16000
    assert json.loads(data.meta_path(out).read_text())["settings"]["augment"] == "noise10"


def test_missed_names_ignores_case_and_first_word():
    assert speech.missed_names("What is Kushari in Cairo?", "what is the dish in cairo") == ["Kushari"]


def test_e2e_prompts_have_no_question_slot_left():
    for prompt in speech.E2E_PROMPTS.values():
        assert "{" not in prompt


def test_e2e_gold_style_is_gold_style_with_the_spoken_question():
    from mmcqa.t2_text.prompts import GOLD_STYLE

    spoken = "The question is spoken in the audio."
    prompt = speech.E2E_PROMPTS["e2e_gold_style_v1"]

    assert prompt.endswith(spoken)
    assert prompt.removesuffix(spoken) == GOLD_STYLE.removesuffix("Question: {question}")
