"""The voice match estimate, on made-up "voices": harmonics shaped by resonances that stand in for a speaker."""
import numpy as np
import pytest

import effects
import similarity
import tts
from audio import float_to_wav
from errors import AppError

RATE = 24000
VOWELS = [(1.0, 1.0), (1.35, 0.8), (0.75, 1.2), (1.1, 1.35), (0.85, 0.75)]  # shifts of the two main resonances


def voice(pitch=120.0, resonances=(600, 1500, 2600), seed=1, seconds=6.0, amp=0.3, noise=0.0005):
    """A speaker is a pitch and three resonances; the seed picks which "words" (vowel order) are said."""
    rng, pieces = np.random.default_rng(seed), []
    for _ in range(int(seconds / 0.3)):
        a, b = VOWELS[rng.integers(len(VOWELS))]
        centres = (resonances[0] * a, resonances[1] * b, resonances[2])
        f0 = pitch * rng.uniform(0.97, 1.03)
        t = np.arange(int(0.25 * RATE)) / RATE
        tone = sum(np.sin(2 * np.pi * f0 * k * t) * sum(1 / (1 + ((f0 * k - c) / 120) ** 2) for c in centres)
                   for k in range(1, int(5000 / f0)))
        pieces += [tone / np.abs(tone).max() * np.hanning(t.size) ** 0.3, np.zeros(int(0.05 * RATE))]
    x = amp * np.concatenate(pieces) + noise * rng.standard_normal(sum(p.size for p in pieces))
    return float_to_wav(x.astype(np.float32), RATE)


def match(a, b):
    return similarity.compare(similarity.profile(a), similarity.profile(b))


def test_the_same_recording_matches_fully():
    result = match(voice(), voice())
    assert result["score"] == 100 and result["verdict"] == "Very close" and abs(result["semitones"]) < 0.05


def test_same_voice_saying_other_words_beats_another_voice():
    mine = voice(seed=1)
    same = match(mine, voice(seed=7))
    other = match(mine, voice(pitch=210, resonances=(800, 2100, 3300), seed=7))
    assert same["score"] >= 75 and other["score"] < 45


def test_pitch_is_measured_and_lowers_the_score():
    mine = voice()
    higher = effects.process_wav(voice(seed=3), {**effects.NEUTRAL, "pitch": 3.0})[0]
    result = match(mine, higher)
    assert result["semitones"] == pytest.approx(3.0, abs=0.6) and result["score"] < match(mine, voice(seed=3))["score"]


def test_volume_does_not_matter():
    assert match(voice(), voice(amp=0.05, noise=0.00008))["score"] >= 90


def test_silence_cannot_be_compared():
    with pytest.raises(AppError):
        similarity.profile(float_to_wav(np.zeros(RATE * 3, dtype=np.float32), RATE))


def test_original_recording_is_available_only_for_real_voices():
    from config import get_settings

    assert tts.reference_wav("missing") is None
    d = get_settings().profiles_dir / "a"
    d.mkdir(parents=True)
    (d / "reference.wav").write_bytes(b"RIFF")
    assert tts.reference_wav("a") == b"RIFF"


def test_own_recording_gives_a_realistic_ceiling():
    assert similarity.own_score(voice(seconds=20.0)) >= 80  # long halves: the made-up words average out
    assert similarity.own_score(voice(seconds=1.2)) is None


def make_voice_files(recording):
    from config import get_settings

    d = get_settings().profiles_dir / "me"
    d.mkdir(parents=True)
    (d / "profile.safetensors").write_bytes(b"x")
    (d / "reference.wav").write_bytes(recording)


def test_closest_settings_are_ranked_first(monkeypatch):
    make_voice_files(voice())
    spoken, progress = [], []

    def fake_speak(text, profile=None, tuning=None):  # only expression 0.4 sounds like the recording
        spoken.append(tuning)
        mine = tuning["temp"] == 0.4
        return voice(seed=len(spoken), **({} if mine else {"pitch": 210, "resonances": (800, 2100, 3300)})), 6.0

    monkeypatch.setattr(tts, "synthesize", fake_speak)
    tts.save_tuning({"pitch": 2, "clean": 3, "speed": 1.08}, voice="me")
    found = tts.closest_settings("hi", "me", on_progress=lambda done, total: progress.append((done, total)))
    assert found[0]["tuning"]["temp"] == 0.4 and found[0]["score"] > found[-1]["score"] + 30
    assert found[0]["low"] <= found[0]["score"] <= found[0]["high"]
    assert len(spoken) == 12 and progress[-1] == (12, 12)
    assert all(t["pitch"] == 0 and t["clean"] == 0 and t["speed"] == 1.08 for t in spoken)


def test_closest_settings_corrects_a_steady_pitch_difference(monkeypatch):
    make_voice_files(voice(pitch=120))
    low = voice(pitch=120 * 2 ** (-2 / 12), resonances=tuple(r * 2 ** (-2 / 12) for r in (600, 1500, 2600)))
    monkeypatch.setattr(tts, "synthesize", lambda text, profile=None, tuning=None: (low, 6.0))
    found = tts.closest_settings("hi", "me", runs=1)
    assert found[0]["tuning"]["pitch"] == 2.0 and found[0]["score"] > found[1]["score"] + 2


def test_closest_settings_needs_the_recording():
    with pytest.raises(AppError, match="recording"):
        tts.closest_settings("hi", "missing")


def test_voiceprint_is_stored_once_and_reloaded(monkeypatch):
    make_voice_files(voice(seconds=20.0))
    calls = []
    real = similarity.profile
    monkeypatch.setattr(similarity, "profile", lambda wav: calls.append(1) or real(wav))
    first = tts.voiceprint("me")  # an older voice: measured the first time
    measured = len(calls)
    second = tts.voiceprint("me")  # then read from the file
    assert len(calls) == measured and set(first) == set(second)
    assert (tts._paths("me")[0] / "voiceprint.json").exists()
    facts = tts.voice_facts("me")
    assert 0 <= facts["quality"] <= 100 and facts["best"] is None
    assert len(second["shape"]) == len(second["band_hz"]) == similarity.BANDS
    assert similarity.compare(first, second)["score"] >= 99  # a reloaded print scores like the original


def test_best_match_is_remembered_with_the_voice():
    make_voice_files(voice(seconds=20.0))
    tts.voice_facts("me")
    tts.record_match("me", 83, {"temp": 0.4, "steps": 3})
    best = tts.voice_facts("me")["best"]
    assert best["score"] == 83 and best["tuning"]["temp"] == 0.4


def test_refine_tries_settings_beside_the_best(monkeypatch):
    make_voice_files(voice())
    spoken = []

    def fake_speak(text, profile=None, tuning=None):
        spoken.append(tuning)
        return voice(seed=len(spoken)), 6.0

    monkeypatch.setattr(tts, "synthesize", fake_speak)
    tts.closest_settings("hi", "me", runs=1, refine=True)
    assert len(spoken) == len(tts.MATCH_TRIALS) + 2


def test_higher_voices_are_scored_more_strictly_for_the_same_difference():
    def fake(pitch):
        return {"mean": np.zeros(20), "spread": np.ones(20), "pitch_hz": pitch}

    other = {"mean": np.full(20, 0.5), "spread": np.ones(20), "pitch_hz": 200.0}
    high = similarity.compare(fake(200.0), other)
    low = similarity.compare(fake(120.0), {**other, "pitch_hz": 120.0})
    assert high["tone"] < low["tone"]
    assert similarity.voice_type(200) == "higher" and similarity.voice_type(120) == "lower"
    assert similarity.voice_type(145) == "middle" and similarity.voice_type(None) == "unknown"
