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
