from pathlib import Path

import numpy as np
import pytest

import tts
from config import get_settings
from errors import AppError


def make_profile(name):
    d = get_settings().profiles_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "profile.safetensors").write_bytes(b"x")
    (d / "reference.wav").write_bytes(b"x")


def test_slug_sanitises_names():
    assert tts.slug("  My Voice #1! ") == "my-voice-1"
    with pytest.raises(AppError):
        tts.slug("!!!")


def test_list_and_active_profile():
    assert tts.list_profiles() == [] and tts.active_profile() is None
    make_profile("a")
    make_profile("b")
    assert [p["name"] for p in tts.list_profiles()] == ["a", "b"]
    assert tts.active_profile() == "a"  # falls back to the first one
    tts.set_active("b")
    assert tts.active_profile() == "b"
    with pytest.raises(AppError):
        tts.set_active("missing")


def test_deleting_active_profile_falls_back():
    make_profile("a")
    make_profile("b")
    tts.set_active("b")
    tts.delete_profile()  # deletes the active one
    assert tts.active_profile() == "a"


def test_legacy_single_profile_is_migrated():
    s = get_settings()
    s.voice_dir.mkdir(parents=True)
    s.legacy_profile_path.write_bytes(b"x")
    s.legacy_reference_path.write_bytes(b"x")
    assert tts.active_profile() == "default"
    assert tts.profile_exists("default") and not s.legacy_profile_path.exists()


def test_tuning_defaults_clamp_save_reset():
    assert tts.get_tuning() == tts.DEFAULT_TUNING
    saved = tts.save_tuning({"temp": 9, "steps": 2.6, "eos_threshold": -100})
    assert saved == {**tts.DEFAULT_TUNING, "temp": 1.5, "steps": 3, "eos_threshold": -10.0}
    assert tts.get_tuning() == saved
    assert tts.clean_tuning({"temp": "bad"})["temp"] == tts.DEFAULT_TUNING["temp"]
    tts.reset_tuning()
    assert tts.get_tuning() == tts.DEFAULT_TUNING


def test_env_overrides_saved_tuning_per_setting(monkeypatch):
    tts.save_tuning({"temp": 0.9, "steps": 4})
    monkeypatch.setenv("POCKET_TEMP", "0.5")
    monkeypatch.setenv("POCKET_EOS_THRESHOLD", "-3")
    assert tts.get_tuning() == {**tts.DEFAULT_TUNING, "temp": 0.5, "steps": 4, "eos_threshold": -3.0}
    monkeypatch.setenv("POCKET_STEPS", "99")  # clamped to the allowed range
    assert tts.get_tuning()["steps"] == 8


@pytest.mark.parametrize("bad", ["", "  ", "loud", "nan", "inf"])
def test_invalid_env_tuning_is_ignored(monkeypatch, bad):
    tts.save_tuning({"temp": 0.9})
    monkeypatch.setenv("POCKET_TEMP", bad)
    assert tts.get_tuning()["temp"] == 0.9


def test_synthesize_applies_tuning_and_profile(monkeypatch):
    class FakeModel:
        sample_rate = 24000

        def generate_audio(self, state, text):
            self.seen = (state, text, self.temp, self.sampler_decode_steps, self.eos_threshold)
            return np.zeros(24000, dtype=np.float32)

    fake = FakeModel()
    make_profile("a")
    monkeypatch.setattr(tts, "_get_model", lambda: fake)
    monkeypatch.setattr(tts, "_load_state", lambda name: f"state-{name}")
    wav, secs = tts.synthesize("hello", tuning={"temp": 0.7, "steps": 2, "eos_threshold": -3})
    assert secs == pytest.approx(1.0 + tts.RAMP_OUT_S) and wav[:4] == b"RIFF"  # plus the soft ending
    assert fake.seen == ("state-a", "hello", 0.7, 2, -3.0)
    tts.save_tuning({"temp": 0.5})
    tts.synthesize("hi")  # uses the saved tuning when none is given
    assert fake.seen[2:] == (0.5, 1, -4.0)


def test_each_voice_keeps_its_own_choice(monkeypatch):
    make_profile("a")
    make_profile("b")
    monkeypatch.setenv("POCKET_TEMP", "0.9")
    assert tts.get_tuning("a")["temp"] == 0.9 and not tts.is_tuned("a")  # .env is the starting point
    tts.save_tuning({"temp": 0.4, "pitch": 1.5, "clean": 2}, voice="a")
    chosen = tts.get_tuning("a")
    assert (chosen["temp"], chosen["pitch"], chosen["clean"]) == (0.4, 1.5, 2)  # the app's choice beats .env
    assert tts.get_tuning("b")["pitch"] == 0 and tts.get_tuning()["pitch"] == 0
    tts.reset_tuning("a")
    assert tts.get_tuning("a")["temp"] == 0.9
    with pytest.raises(AppError):
        tts.save_tuning({}, voice="missing")


def test_deleting_a_voice_removes_its_choice():
    make_profile("a")
    tts.save_tuning({"speed": 1.2}, voice="a")
    tts.delete_profile("a")
    make_profile("a")
    assert tts.get_tuning("a")["speed"] == 1.0


def test_comparisons_start_from_the_voice_settings():
    make_profile("a")
    tts.save_tuning({"temp": 0.6, "speed": 1.08}, voice="a")
    styles = tts.style_choices("a")
    assert [name for name, _ in styles] == ["Current", "Steady", "Natural", "Expressive"]
    assert styles[0][1]["temp"] == 0.6 and all(t["speed"] == 1.08 for _, t in styles)
    pitches = tts.variation_choices("Pitch", "a")
    assert [t["pitch"] for _, t in pitches] == [-3.0, -1.5, 0.0, 1.5, 3.0] and pitches[0][1]["temp"] == 0.6


def test_speech_uses_the_voice_choice(monkeypatch):
    import numpy as np

    class FakeModel:
        sample_rate = 24000

        def generate_audio(self, state, text):
            return np.zeros(24000, dtype=np.float32)

    make_profile("a")
    monkeypatch.setattr(tts, "_get_model", FakeModel)
    monkeypatch.setattr(tts, "_load_state", lambda name: "state")
    before = tts._filler_path("a", "Okay.")
    tts.save_tuning({"speed": 1.25}, voice="a")
    assert tts.synthesize("hi", profile="a")[1] == pytest.approx(0.8, abs=0.01)
    assert tts._filler_path("a", "Okay.") != before  # waiting phrases are remade with the new sound


def test_rename_moves_the_voice_and_its_settings():
    from config import get_settings

    d = get_settings().profiles_dir / "old"
    d.mkdir(parents=True)
    (d / "profile.safetensors").write_bytes(b"x")
    tts.set_active("old")
    tts.save_tuning({"pitch": 1.0}, voice="old")
    assert tts.rename_profile("old", "My Voice!") == "my-voice"
    assert tts.active_profile() == "my-voice" and tts.get_tuning("my-voice")["pitch"] == 1.0
    assert not (get_settings().profiles_dir / "old").exists()
    other = get_settings().profiles_dir / "other"
    other.mkdir()
    (other / "profile.safetensors").write_bytes(b"x")
    with pytest.raises(AppError, match="already exists"):
        tts.rename_profile("other", "my-voice")
    with pytest.raises(AppError, match="no profile"):
        tts.rename_profile("ghost", "x")


def test_voices_keep_one_state_file_per_model(monkeypatch):
    import models

    d = get_settings().profiles_dir / "me"
    d.mkdir(parents=True)
    (d / "reference.wav").write_bytes(b"x")  # only the recording: states are made from it per model
    assert tts.profile_exists("me") and [p["name"] for p in tts.list_profiles()] == ["me"]
    assert tts._paths("me")[2].name == "profile.safetensors"
    models.set_active_key("multilingual")
    assert tts._paths("me")[2].name == "profile.multilingual.safetensors"
    (d / "profile.multilingual.safetensors").write_bytes(b"x")
    assert tts.list_profiles()[0]["has_reference"]


def test_switching_models_keeps_the_old_one_if_loading_fails(monkeypatch):
    import models

    def broken(key):
        raise AppError("tts", "download failed")

    monkeypatch.setattr(tts, "_load_model", broken)
    with pytest.raises(AppError, match="download failed"):
        tts.switch_model("multilingual")
    assert models.active_key() == "english"
    with pytest.raises(AppError, match="Unknown"):
        tts.switch_model("nope")


def test_switching_models_loads_then_commits(monkeypatch):
    import models

    monkeypatch.setattr(tts, "_load_model", lambda key: f"model-{key}")
    tts._states["me"] = (0, "old state")
    tts.switch_model("multilingual")
    assert models.active_key() == "multilingual" and tts._model == "model-multilingual" and not tts._states
    monkeypatch.setattr(tts, "_model", None)


def test_language_choices_follow_the_model(monkeypatch):
    import models

    assert models.asr_language() == "en" and models.reply_rule() == ""
    models.set_active_key("multilingual")
    assert models.asr_language() is None and "Devanagari" in models.reply_rule()
    models.set_asr_language("hi")
    assert models.asr_language() == "hi"
    models.set_asr_language("auto")
    assert models.asr_language() is None
    models._write("model.txt", "hindi")  # a model that was removed: the app falls back to English
    assert models.active_key() == "english"
    monkeypatch.setenv("POCKET_MODEL", "multilingual")
    models._file("model.txt").unlink()
    assert models.active_key() == "multilingual"


def test_bare_file_names_in_a_model_config_become_hub_links():
    text = ("weights_path: model.safetensors\nweights_path_without_voice_cloning: model.safetensors\n"
            "default_temperature: 0.3\nflow_lm:\n  lookup_table:\n    tokenizer_path: tokenizer.model\n"
            "mimi:\n  weights_path: hf://other/repo/mimi.safetensors\n  note: keep.me\n")
    fixed = tts.point_config_at_repo(text, "me/model")
    assert "weights_path: hf://me/model/model.safetensors" in fixed
    assert "weights_path_without_voice_cloning: hf://me/model/model.safetensors" in fixed
    assert "tokenizer_path: hf://me/model/tokenizer.model" in fixed
    assert "weights_path: hf://other/repo/mimi.safetensors" in fixed and "note: keep.me" in fixed


def test_multilingual_config_is_rewritten_and_english_is_loaded_directly(monkeypatch, tmp_path):
    import sys
    import types

    published = tmp_path / "published.yaml"
    published.write_text("weights_path: model.safetensors\ntokenizer_path: tokenizer.model\n")
    asked = {}

    def fake_download(repo_id, filename):
        asked.update(repo=repo_id, filename=filename)
        return str(published)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=fake_download))
    path = tts._model_config("multilingual")
    assert asked == {"repo": "Thanushttk/pocket-tts-multilingual", "filename": "config.yaml"}
    assert "hf://Thanushttk/pocket-tts-multilingual/model.safetensors" in Path(path).read_text()
    assert tts._model_config("english") is None


def test_long_indic_text_is_cut_into_pieces_within_the_token_budget():
    def count(text):  # a small word list: every word costs 3 tokens
        return 3 * len(text.split())

    hindi = ("भारत के प्रधानमंत्री नरेंद्र मोदी हैं, और वे दिल्ली में रहते हैं। आज मौसम बहुत अच्छा है और हम सब बाहर "
             "घूमने जा रहे हैं क्योंकि छुट्टी का दिन है।")
    pieces = tts.split_for_model(hindi, count, budget=30)
    assert all(count(p) <= 30 for p in pieces) and len(pieces) >= 3
    assert "।" not in " ".join(pieces)  # the danda became a full stop, which the library recognises
    original_words = hindi.replace("।", " ").replace(",", " ").split()
    assert [w.strip(".,") for w in " ".join(pieces).split()] == original_words  # nothing lost or reordered
    assert tts.split_for_model("Hello there. How are you?", count, 30) == ["Hello there.", "How are you?"]


def test_the_multilingual_model_speaks_pieces_and_english_is_untouched(monkeypatch):
    import models

    calls = []

    class Model:
        sample_rate = 24000

        def generate_audio_stream(self, state, text, **kw):
            calls.append((text, kw))
            yield np.ones(100, dtype=np.float32)

    long = " ".join(["शब्द"] * 40) + "।"
    models.set_active_key("multilingual")
    out = list(tts._spoken_chunks(Model(), None, long))
    assert len(calls) > 1 and all(kw == {"max_tokens": 30} for _, kw in calls)
    assert len(out) == 3 * len(calls) - 1  # each piece, its soft ending, and a short pause between pieces
    calls.clear()
    models.set_active_key("english")
    list(tts._spoken_chunks(Model(), None, long))
    assert calls == [(long, {})]
