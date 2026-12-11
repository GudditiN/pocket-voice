"""Language detection, picking a voice per language, and routing English to the English model."""
import numpy as np
import pytest

import models
import tts
from config import get_settings


def voice(name):
    d = get_settings().profiles_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "profile.safetensors").write_bytes(b"x")
    (d / "reference.wav").write_bytes(b"x")


@pytest.mark.parametrize("text,code", [("Hello there", "en"), ("नमस्ते आज मौसम", "hi"), ("నమస్కారం", "te"),
                                       ("வணக்கம்", "ta"), ("ನಮಸ್ಕಾರ", "kn"), ("നമസ്കാരം", "ml"), ("", "en")])
def test_language_is_found_from_the_script(text, code):
    assert models.detect_language(text) == code


def test_picked_voice_is_used_for_its_language_only():
    voice("a")
    voice("b")
    assert tts.voice_for("नमस्ते", "a") == "a"  # nothing picked: the fallback
    assert tts.voice_for("नमस्ते आज", "a", {"hi": "b"}) == "b"
    assert tts.voice_for("Hello", "a", {"hi": "b"}) == "a"
    assert tts.voice_for("नमस्ते", "a", {"hi": "gone"}) == "a"  # a deleted voice is ignored


def test_turn_uses_the_voice_picked_for_the_language(monkeypatch):
    import pipeline

    voice("a")
    voice("b")
    used = []
    monkeypatch.setattr(tts, "synthesize", lambda text, profile=None, tuning=None: (used.append(profile) or b"RIFF", 1.0))
    monkeypatch.setattr(pipeline.llm, "answer", lambda *a, **k: ("नमस्ते दोस्त", {}))
    result = pipeline.run_turn(None, [], None, text="hi", profile="a", voices={"hi": "b"})
    assert result.status == "success" and used == ["b"] and result.voice == "b"
    assert pipeline.run_turn(None, [], None, text="hi", profile="a").voice == "a"  # nothing picked


def test_english_goes_to_the_english_model_when_multilingual_is_chosen(monkeypatch):
    monkeypatch.setattr(models, "active_key", lambda: "multilingual")
    assert models.route("Hello, how are you?") == "english"
    assert models.route("नमस्ते दोस्त") == "multilingual"
    assert models.route("Hello, नमस्ते") == "multilingual"  # mixed text needs the model that reads Indian scripts
    monkeypatch.setattr(models, "active_key", lambda: "english")
    assert models.route("नमस्ते") == "english"  # the English model chosen: it always speaks


def test_each_text_is_spoken_by_its_own_model(monkeypatch):
    voice("a")
    monkeypatch.setattr(models, "active_key", lambda: "multilingual")
    monkeypatch.setattr(tts, "_extra", {})
    monkeypatch.setattr(tts, "_extra_states", {})
    loaded, spoke = [], []

    class Fake:
        sample_rate = 24000

        def __init__(self, key):
            self.key = key

        def generate_audio(self, state, text):
            spoke.append((self.key, text))
            return np.zeros(2400, dtype=np.float32)

        def generate_audio_stream(self, state, text, max_tokens=None):
            yield np.zeros(2400, dtype=np.float32)

        def get_state_for_audio_prompt(self, path):
            return "state"

    monkeypatch.setattr(tts, "_model", Fake("multilingual"))
    monkeypatch.setattr(tts, "_model_key", "multilingual")
    monkeypatch.setattr(tts, "_load_model", lambda key: loaded.append(key) or Fake(key))
    monkeypatch.setattr(tts, "_encode_from_recording", lambda name, key=None: (tts._paths(name, key)[2].write_bytes(b"x")))
    monkeypatch.setattr("pocket_tts.export_model_state", lambda *a, **k: None, raising=False)
    tts._states["a"] = (tts._paths("a")[2].stat().st_mtime if tts._paths("a")[2].exists() else 0, "state")
    tts.synthesize("Good morning", profile="a", tuning={})
    assert loaded == ["english"] and spoke[-1] == ("english", "Good morning")
    tts.synthesize("Good evening", profile="a", tuning={})
    assert loaded == ["english"]  # loaded once, then reused


def test_the_test_question_exists_in_every_language_and_is_read_as_that_language():
    assert set(models.TEST_QUESTION) == set(models.LANGUAGE_NAMES)
    for code, text in models.TEST_QUESTION.items():
        assert "Docker" in text
        if code not in ("en", "mr"):  # Marathi shares Devanagari with Hindi
            assert models.detect_language(text) == code, code


def test_page_controls_are_applied_over_the_voice_settings(monkeypatch):
    import pipeline

    voice("a")
    tts.save_tuning({"temp": 0.5, "speed": 1.1}, voice="a")
    seen = []
    monkeypatch.setattr(tts, "synthesize", lambda text, profile=None, tuning=None: (seen.append(tuning) or b"RIFF", 1.0))
    monkeypatch.setattr(pipeline.llm, "answer", lambda *a, **k: ("Fine.", {}))
    pipeline.run_turn(None, [], None, text="hi", profile="a", controls={"speed": 0.9, "pitch": -2.0})
    assert seen[-1]["speed"] == 0.9 and seen[-1]["pitch"] == -2.0 and seen[-1]["temp"] == 0.5
    pipeline.run_turn(None, [], None, text="hi", profile="a")
    assert seen[-1] is None  # nothing changed on the page: the saved settings apply as before


def test_home_shows_speed_pitch_and_clarity_and_sends_clarity(monkeypatch):
    from pathlib import Path

    import pipeline
    from streamlit.testing.v1 import AppTest

    voice("a")
    got = {}

    def fake_turn(audio, history, prompt, **kw):
        got.update(kw)
        return pipeline.TurnResult("id", status="success", question="q", answer="a", audio_wav=b"RIFF",
                                   timings_ms={"total": 1})

    monkeypatch.setattr(pipeline, "run_turn", fake_turn)
    home = str(Path(__file__).resolve().parent.parent / "app" / "Home.py")
    at = AppTest.from_file(home, default_timeout=60).run()
    assert not at.exception, at.exception
    assert [s.label for s in at.slider] == ["Speed", "Pitch"] and at.select_slider[0].label == "Clarity"
    at.chat_input[0].set_value("hello").run()
    assert got["controls"] == {}  # untouched: nothing overrides the voice
    at.slider[0].set_value(1.2).run()
    at.chat_input[0].set_value("again").run()
    assert got["controls"] == {}  # speed and pitch are applied live in the browser, not when generating
    at.select_slider[0].set_value(2).run()
    at.chat_input[0].set_value("third").run()
    assert not at.exception, at.exception
    assert got["controls"] == {"clean": 2}  # clarity is applied to the next reply


def test_saving_the_controls_makes_them_the_point_reset_returns_to():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    voice("a")
    home = str(Path(__file__).resolve().parent.parent / "app" / "Home.py")
    at = AppTest.from_file(home, default_timeout=60).run()
    at.slider[0].set_value(1.2).run()
    at.button(key="ctl_reset_a").click().run()
    assert at.slider[0].value == 1.0  # reset: back to the saved settings
    at.slider[0].set_value(1.2).run()
    at.select_slider[0].set_value(2).run()
    at.button(key="ctl_save_a").click().run()
    assert not at.exception, at.exception
    saved = tts.get_tuning("a")
    assert saved["speed"] == 1.2 and saved["clean"] == 2  # the new saved point
    at.slider[0].set_value(0.9).run()
    at.button(key="ctl_reset_a").click().run()
    assert at.slider[0].value == 1.2 and at.select_slider[0].value == 2  # reset returns to what was saved


def test_live_speed_and_pitch_are_sent_to_the_browser_as_changes_from_the_saved_voice():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    voice("a")
    tts.save_tuning({"speed": 1.0, "pitch": 1.0}, voice="a")
    home = str(Path(__file__).resolve().parent.parent / "app" / "Home.py")
    at = AppTest.from_file(home, default_timeout=60).run()
    at.slider[0].set_value(1.2).run()  # speed 1.2 over a saved 1.0
    at.slider[1].set_value(3.0).run()  # pitch 3 over a saved 1
    assert not at.exception, at.exception
    page = " ".join(str(getattr(e, "value", "")) for e in at.get("html"))
    assert "pvLive = {speed: 1.2000, pitch: 2.000}" in page


def test_loud_peaks_are_rounded_not_clipped_and_quiet_audio_is_untouched():
    from audio import soft_limit

    quiet = np.linspace(-0.9, 0.9, 101).astype(np.float32)
    assert np.array_equal(soft_limit(quiet), quiet)
    loud = soft_limit(np.array([0.95, 1.5, -3.0, 5.0], dtype=np.float32))
    assert (np.abs(loud) <= 1.0).all()
    assert loud[0] < 0.95 and loud[1] > loud[0] and loud[2] < 0  # still ordered, sign kept, no flat top


def test_the_pause_between_pieces_is_faded_room_tone():
    tail = (0.06 * np.sin(np.arange(2000) / 7)).astype(np.float32)
    gap = tts._breath(tail, 24000)
    assert gap.size == int(24000 * tts.BREATH_S) and np.any(gap != 0)  # not digital silence
    assert gap[0] == 0 and np.abs(gap).max() < 0.02  # starts from zero (the piece before ends on a ramp), quiet
    assert np.abs(tts._breath(np.zeros(1, dtype=np.float32), 24000)).max() == 0  # a silent tail stays silent


def test_audio_starts_and_ends_without_a_step():
    wave = (0.5 * np.ones(4800)).astype(np.float32)  # worst case: a wave cut at full height
    start = tts._fade_in(wave, 24000)
    assert start[0] == 0 and start[-1] == 0.5 and start.size == wave.size
    end = tts._ramp_out(0.5, 24000)
    assert end[0] == 0.5 and end[-1] == 0 and np.all(np.diff(end) <= 0)  # starts where the audio stopped, ends at 0
