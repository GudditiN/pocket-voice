"""Per-language auto-tune: language detection, glitch finding, ratings and automatic use of the best settings."""
import numpy as np
import pytest

import glitch
import models
import similarity
import tts
from config import get_settings
from errors import AppError


def voice(name):
    d = get_settings().profiles_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "profile.safetensors").write_bytes(b"x")
    (d / "reference.wav").write_bytes(b"x")


@pytest.mark.parametrize("text,code", [("Hello there", "en"), ("नमस्ते आज मौसम", "hi"), ("నమస్కారం", "te"),
                                       ("வணக்கம்", "ta"), ("ನಮಸ್ಕಾರ", "kn"), ("നമസ്കാരം", "ml"), ("", "en")])
def test_language_is_found_from_the_script(text, code):
    assert models.detect_language(text) == code


def tone(seconds=3, rate=24000):
    t = np.arange(int(seconds * rate)) / rate
    rng = np.random.default_rng(1)
    return (0.3 * np.sin(2 * np.pi * 150 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
            + 0.02 * rng.standard_normal(t.size)).astype(np.float32), rate


def test_clean_audio_scores_full_and_faults_are_named():
    x, rate = tone()
    assert glitch.analyse(x, rate)["score"] == 100
    bad = x.copy()
    bad[20000:20800] = 0  # a break inside speech
    bad[30000] = 0.9  # a click
    found = glitch.analyse(bad, rate)
    assert found["score"] < 80 and found["dropouts"] == 1 and found["clicks"] >= 1 and found["issues"]


def test_a_glitchy_clip_cannot_rate_high():
    assert tts.rate_clip(95, 100) == 97
    assert tts.rate_clip(95, 40) <= 55
    assert tts.rating_label(85) == "Excellent" and tts.rating_label(30) == "Weak"


def test_tune_languages_saves_best_settings_and_they_are_used(monkeypatch):
    voice("a")
    monkeypatch.setattr(models, "current", lambda: {"key": "multilingual", "languages": ["en", "hi"]})
    monkeypatch.setattr(models, "active_key", lambda: "multilingual")
    monkeypatch.setattr(tts, "voiceprint", lambda name: {"p": 1})

    def fake_synth(text, profile=None, tuning=None):
        return (b"hi" if tuning["temp"] == 0.4 else b"lo"), 1.0  # temp 0.4 is the good setting

    monkeypatch.setattr(tts, "synthesize", fake_synth)
    monkeypatch.setattr(similarity, "compare", lambda target, other: {"score": 90})
    monkeypatch.setattr(similarity, "profile", lambda wav: wav)
    monkeypatch.setattr(glitch, "analyse_wav", lambda wav: {"score": 100 if wav == b"hi" else 30,
                                                            "issues": [] if wav == b"hi" else ["2 clicks"]})
    seen = []
    result = tts.tune_languages("a", on_progress=lambda d, t, label: seen.append((d, t, label)))
    assert set(result) == {"en", "hi"}
    assert all(r["tuning"]["temp"] == 0.4 and r["rating"] >= 80 for r in result.values())
    assert all(r["tuning"]["pitch"] == 0.0 for r in result.values())
    assert seen[-1][0] == seen[-1][1] and seen[-1][2] == "Hindi"
    assert tts.get_tuning("a", "hi")["temp"] == 0.4  # picked automatically for Hindi
    assert tts.get_tuning("a")["temp"] == tts.DEFAULT_TUNING["temp"]  # untouched without a language
    assert tts.language_result("a", "te") is None
    assert tts.language_defaults() == {"en": "a", "hi": "a"}  # best voice became the default


def test_tune_languages_needs_the_stored_recording(monkeypatch):
    voice("a")
    monkeypatch.setattr(tts, "voiceprint", lambda name: None)
    with pytest.raises(AppError):
        tts.tune_languages("a")


def rated(name, **by_language):
    import json
    voice(name)
    path = get_settings().profiles_dir / name / "languages.json"
    path.write_text(json.dumps({models.active_key(): {
        code: {"tuning": {"temp": 0.3, "steps": 1, "eos_threshold": -4.0}, "match": r, "clean": 100, "rating": r,
               "issues": [], "at": 0} for code, r in by_language.items()}}))


def test_default_voice_per_language_is_used_and_survives_rename():
    voice("a")
    voice("b")
    assert tts.voice_for("नमस्ते", "a") == "a"  # no default yet: the fallback
    tts.set_language_default("hi", "b")
    assert tts.language_defaults() == {"hi": "b"}
    assert tts.voice_for("नमस्ते आज", "a") == "b" and tts.voice_for("Hello", "a") == "a"
    tts.rename_profile("b", "c")
    assert tts.language_defaults() == {"hi": "c"}
    tts.delete_profile("c")
    assert tts.language_defaults() == {}  # a deleted voice is no longer a default
    with pytest.raises(AppError):
        tts.set_language_default("hi", "missing")
    with pytest.raises(AppError):
        tts.set_language_default("xx", "a")


def test_turn_uses_the_language_default_voice(monkeypatch):
    import pipeline

    voice("a")
    voice("b")
    tts.set_language_default("hi", "b")
    used = []
    monkeypatch.setattr(tts, "synthesize", lambda text, profile=None, tuning=None: (used.append(profile) or b"RIFF", 1.0))
    monkeypatch.setattr(pipeline.llm, "answer", lambda *a, **k: ("नमस्ते दोस्त", {}))
    result = pipeline.run_turn(None, [], None, text="hi", profile="a", by_language=True)
    assert result.status == "success" and used == ["b"] and result.voice == "b"
    used.clear()
    assert pipeline.run_turn(None, [], None, text="hi", profile="a").voice == "a"  # off: the chosen voice


def test_language_ratings_page_shows_the_grid_and_sets_a_default():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    rated("alpha", hi=90, en=70)
    rated("beta", hi=60, en=95)
    page = str(Path(__file__).resolve().parent.parent / "app" / "pages" / "3_Language_Voices.py")
    at = AppTest.from_file(page, default_timeout=60).run()
    assert not at.exception, at.exception
    # the multilingual model is not active in tests, so only English is offered: pick beta (95) for it
    box = next(b for b in at.selectbox if b.key == "default_en")
    box.select("beta").run()
    assert not at.exception, at.exception
    assert tts.language_defaults() == {"en": "beta"}


def test_a_voice_can_be_tuned_from_the_ratings_page(monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    voice("fresh")  # never tuned
    calls = []
    monkeypatch.setattr(tts, "tune_languages", lambda name, languages=None, on_progress=None:
                        calls.append((name, languages)) or {})
    page = str(Path(__file__).resolve().parent.parent / "app" / "pages" / "3_Language_Voices.py")
    at = AppTest.from_file(page, default_timeout=60).run()
    assert not at.exception, at.exception
    at.button(key="tune_fresh").click().run()
    assert not at.exception, at.exception
    assert calls == [("fresh", ["en"])]  # only English is offered by the model used in tests


def test_pitch_is_corrected_when_every_take_is_off(monkeypatch):
    voice("a")
    monkeypatch.setattr(models, "current", lambda: {"key": "english", "languages": ["en"]})
    monkeypatch.setattr(tts, "voiceprint", lambda name: {"p": 1})
    tried = []

    def fake_synth(text, profile=None, tuning=None):
        tried.append(tuning["pitch"])
        return (b"fix" if tuning["pitch"] == -2.0 else b"off"), 1.0

    monkeypatch.setattr(tts, "synthesize", fake_synth)
    monkeypatch.setattr(similarity, "profile", lambda wav: wav)
    monkeypatch.setattr(similarity, "compare", lambda t, o: {"score": 90 if o == b"fix" else 55, "semitones":
                                                             0.0 if o == b"fix" else 2.0})
    monkeypatch.setattr(glitch, "analyse_wav", lambda wav: {"score": 100, "issues": []})
    result = tts.tune_languages("a")["en"]
    assert result["tuning"]["pitch"] == -2.0 and result["match"] == 90 and -2.0 in tried


def test_tuning_never_replaces_a_voice_you_chose(monkeypatch):
    rated("alpha", en=60)
    rated("beta", en=95)
    tts.set_language_default("en", "alpha")  # the person chose alpha
    assert tts.set_missing_defaults() == [] and tts.language_defaults() == {"en": "alpha"}
    tts.set_language_default("en", None)
    assert tts.set_missing_defaults() == ["en"] and tts.language_defaults() == {"en": "beta"}
