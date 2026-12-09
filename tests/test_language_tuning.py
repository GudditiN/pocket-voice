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
    assert seen[-1][0] == seen[-1][1] and seen[-1][2] == "Hindi"
    assert tts.get_tuning("a", "hi")["temp"] == 0.4  # picked automatically for Hindi
    assert tts.get_tuning("a")["temp"] == tts.DEFAULT_TUNING["temp"]  # untouched without a language
    assert tts.language_result("a", "te") is None


def test_tune_languages_needs_the_stored_recording(monkeypatch):
    voice("a")
    monkeypatch.setattr(tts, "voiceprint", lambda name: None)
    with pytest.raises(AppError):
        tts.tune_languages("a")
