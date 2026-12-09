"""PocketTTS wrapper: one cached model, named reusable voice profiles, tunable generation, sequential synthesis.

A "voice profile" is reference-audio conditioning (a saved voice state), NOT fine-tuning.
pocket_tts is imported lazily so the rest of the app (and unit tests) work without it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import shutil
import threading
import time
from pathlib import Path

import numpy as np

import effects
import models
import glitch
import similarity
from audio import SILENCE_RMS, float_to_wav, normalize_wav, reduce_noise, to_dbfs, trim_wav, wav_info
from config import get_settings
from errors import AppError
from quality import check as check_quality
from quality import trim_silence

log = logging.getLogger(__name__)

MODEL_NAME = "pocket-tts"
MIN_REF_S = 5.0  # shorter recordings are rejected
USE_REF_S = 20.0  # longer recordings are trimmed to their first USE_REF_S seconds
MAX_INPUT_S = 600.0  # recordings longer than this are rejected outright
MAX_TEXT_CHARS = 800

# Generation settings. Defaults are PocketTTS 4.0's own (temp 0.3, 1 sampler step, eos threshold -4.0).
# They are plain attributes on the model that are read at generation time, so changing them needs no reload.
# pitch (semitones), speed and clean (noise cleanup 0-3) shape the finished audio: see effects.py
DEFAULT_TUNING = {"temp": 0.3, "steps": 1, "eos_threshold": -4.0, **effects.NEUTRAL}
_LIMITS = {"temp": (0.05, 1.5), "steps": (1, 8), "eos_threshold": (-10.0, 5.0), "pitch": (-6.0, 6.0),
           "speed": (0.75, 1.3), "clean": (0, 3)}

_lock = threading.Lock()  # PocketTTS is not assumed thread-safe: one synthesis at a time
_model = None
_model_key = None  # which entry of models.MODELS is loaded
_states: dict[str, tuple[float, object]] = {}  # profile name -> (file mtime, loaded voice state)
_extra: dict[str, object] = {}  # other models loaded on demand (English text with the multilingual model chosen)
_extra_states: dict[tuple[str, str], tuple[float, object]] = {}  # (model key, profile name) -> (mtime, state)
last_timings: dict[str, float] = {}


# ---------------------------------------------------------------- recording validation
def validate_reference(wav_bytes: bytes) -> float:
    """Check a reference recording. Returns duration in seconds or raises AppError('bad_audio')."""
    duration, rms = wav_info(wav_bytes)
    if duration < MIN_REF_S:
        raise AppError("bad_audio", f"Recording is {duration:.1f}s; record at least {MIN_REF_S:.0f}s of clear speech.")
    if duration > MAX_INPUT_S:
        raise AppError("bad_audio", f"Recording is {duration / 60:.0f} min; please use a clip under {MAX_INPUT_S / 60:.0f} min (10-20s is ideal).")
    if rms < SILENCE_RMS:
        raise AppError("bad_audio", f"The recording is silent or too quiet (speech level {to_dbfs(rms):.0f} dBFS; "
                                    f"need above {to_dbfs(SILENCE_RMS):.0f}). Check the mic isn't muted or too far away.")
    return duration


def _explain(prefix: str, e: Exception) -> AppError:
    """Turn a PocketTTS exception into an AppError, with setup steps for the gated voice-cloning weights."""
    text = str(e)
    if "voice cloning" in text.lower() and ("huggingface.co" in text or "hf auth" in text):
        return AppError(
            "tts",
            "Voice cloning needs access to a gated Hugging Face model. (1) Open https://huggingface.co/kyutai/pocket-tts "
            "while logged in and accept the terms. (2) Create a read token at https://huggingface.co/settings/tokens. "
            "(3) Provide it as the HF_TOKEN environment variable or Codespaces secret (or run `uv run hf auth login`), "
            "then restart the app.")
    return AppError("tts", f"{prefix}: {text}")


_FILE_SETTING = re.compile(r"^(\s*(?:weights_path|weights_path_without_voice_cloning|tokenizer_path)\s*:\s*)([^\s#]+)\s*$",
                           re.MULTILINE)


def point_config_at_repo(text: str, repo: str) -> str:
    """Make bare file names in a model config into hf:// links to that repo.

    pocket-tts reads any other path relative to the folder the app runs from, not relative to the config file.
    """
    def fix(m: re.Match) -> str:
        value = m.group(2).strip("'\"")
        return m.group(0) if "://" in value or value in ("null", "~") else f"{m.group(1)}hf://{repo}/{value}"

    return _FILE_SETTING.sub(fix, text)


def _model_config(key: str) -> str | None:
    """The config to load a model from (a local copy with usable file links if the published one needs it)."""
    entry = models.MODELS[key]
    repo = entry.get("relative_files_in")
    if not repo:
        return entry["config"]
    from huggingface_hub import hf_hub_download

    published = Path(hf_hub_download(repo_id=repo, filename="config.yaml"))  # a few KB; the weights come later
    mine = get_settings().data_dir / "models" / f"{key}.yaml"
    mine.parent.mkdir(parents=True, exist_ok=True)
    mine.write_text(point_config_at_repo(published.read_text(), repo))
    return str(mine)


def _load_model(key: str):
    """Load one of the models in models.MODELS. Downloads it on first use (into the Hugging Face cache)."""
    t = time.perf_counter()
    try:
        from pocket_tts import TTSModel

        options = {"quantize": get_settings().quantize}
        config = _model_config(key)
        if config:
            options["config"] = config
        model = TTSModel.load_model(**options)
    except ImportError:
        raise AppError("tts", "pocket-tts is not installed. Run `uv sync`.") from None
    except Exception as e:  # download failures, an unsupported config, out of disk, ...
        raise _explain(f"Could not load the voice model '{models.MODELS[key]['label']}'", e) from e
    last_timings["model_load_s"] = time.perf_counter() - t
    log.info("Voice model %s loaded in %.1fs", key, last_timings["model_load_s"])
    return model


def _token_counter(model):
    """A function that says how many tokens a text is, using the model's own tokenizer (words x 3 if unavailable)."""
    def count(text: str) -> int:
        try:
            return int(model.flow_lm.conditioner.prepare(text).shape[1])
        except Exception:
            return 3 * len(text.split())

    return count


def _pack(units: list[str], count, budget: int) -> list[str]:
    """Join neighbouring units into pieces that stay within the token budget."""
    pieces, current = [], ""
    for unit in units:
        trial = f"{current} {unit}".strip()
        if current and count(trial) > budget:
            pieces.append(current)
            current = unit
        else:
            current = trial
    return pieces + ([current] if current else [])


def split_for_model(text: str, count, budget: int) -> list[str]:
    """Cut text into short pieces a small-vocabulary model speaks completely.

    Hindi's danda (।) becomes a full stop, because pocket-tts only recognises . ! ? as sentence ends. Sentences that
    are too long are cut at commas, then between words, so no piece goes over the token budget.
    """
    text = " ".join(text.replace("।", ".").replace("॥", ".").split())
    pieces = []
    for sentence in re.split(r"(?<=[.!?…])\s+", text):
        if not sentence:
            continue
        if count(sentence) <= budget:
            pieces.append(sentence)
            continue
        clauses = [c for c in re.split(r"(?<=[,;:])\s+", sentence) if c]
        for clause in _pack(clauses, count, budget):
            pieces += [clause] if count(clause) <= budget else _pack(clause.split(), count, budget)
    return pieces


def _spoken_chunks(model, state, text: str, key: str | None = None):
    """The model's audio for a text, piece by piece. Models that need short pieces get them; English is untouched."""
    budget = models.MODELS[key or models.active_key()].get("max_tokens")
    if not budget:
        yield from model.generate_audio_stream(state, text)
        return
    pieces = split_for_model(text, _token_counter(model), budget)
    for n, piece in enumerate(pieces):
        if n:  # a short breath between pieces, so they don't run together
            yield np.zeros(int(model.sample_rate * 0.08), dtype=np.float32)
        yield from model.generate_audio_stream(state, piece, max_tokens=budget)


def _get_model(key: str | None = None):
    """The loaded model: the active one, or (with `key`) another one, loaded the first time it is needed."""
    global _model, _model_key
    if key is not None and key != models.active_key():
        if key not in _extra:
            _extra[key] = _load_model(key)
        return _extra[key]
    if _model is None:
        _model_key = models.active_key()
        _model = _load_model(_model_key)
    return _model


def _model_for(key: str):
    """_get_model for a routed key, keeping the plain call for the active model."""
    return _get_model() if key == models.active_key() else _get_model(key)


def switch_model(key: str) -> None:
    """Make another model the active one. The new model is loaded first: if that fails, nothing changes."""
    global _model, _model_key
    if key not in models.MODELS:
        raise AppError("tts", f"Unknown voice model {key!r}.")
    if _model is not None and _model_key == key and models.active_key() == key:
        return
    fresh = _load_model(key)  # may take minutes the first time (download); the old model keeps working meanwhile
    with _lock:
        if _model is not None and _model_key and _model_key != key:
            _extra[_model_key] = _model  # keep it: English text is still spoken by the English model
        _extra.pop(key, None)
        _model, _model_key = fresh, key
        _states.clear()  # a voice state belongs to the model that made it
        _extra_states.clear()
        models.set_active_key(key)


# ---------------------------------------------------------------- tuning
def clean_tuning(d: dict | None) -> dict:
    """Fill defaults and clamp every value into its allowed range."""
    out = dict(DEFAULT_TUNING)
    for key, (lo, hi) in _LIMITS.items():
        try:
            out[key] = min(max(float((d or {}).get(key, out[key])), lo), hi)
        except (TypeError, ValueError):
            pass
    out["steps"], out["clean"] = int(round(out["steps"])), int(round(out["clean"]))
    return out


# .env can still set the model's own settings, as a starting point for voices not tuned in the app
ENV_TUNING = {"temp": "POCKET_TEMP", "steps": "POCKET_STEPS", "eos_threshold": "POCKET_EOS_THRESHOLD"}


def _tuning_file(voice: str | None):
    return _paths(slug(voice))[0] / "tuning.json" if voice else get_settings().tuning_path


def _read_tuning(path) -> dict:
    try:
        values = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return values if isinstance(values, dict) else {}


def get_tuning(voice: str | None = None, language: str | None = None) -> dict:
    """Settings used for speech. Per setting, the first of these that has it wins:

    what auto-tune found for this voice in this language (expression, quality, end-of-speech only), the voice's own
    choice (made on Voice Setup), .env, the shared saved file, the default.
    """
    values = _read_tuning(get_settings().tuning_path)
    for key, var in ENV_TUNING.items():
        raw = os.environ.get(var, "").strip()
        if not raw:
            continue
        try:
            number = float(raw)
        except ValueError:
            number = float("nan")
        if math.isfinite(number):
            values[key] = number
        else:
            log.warning("Ignoring %s: not a number", var)
    if voice:
        values.update(_read_tuning(_tuning_file(voice)))
        found = language_result(voice, language) if language else None
        if found:
            values.update(found["tuning"])
    return clean_tuning(values)


def save_tuning(d: dict, voice: str | None = None) -> dict:
    """Save settings for one voice, or (without a voice) as the shared starting point."""
    if voice and not profile_exists(slug(voice)):
        raise AppError("no_profile", f"There is no profile named {voice!r}.")
    path = _tuning_file(voice)
    cleaned = clean_tuning(d)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cleaned))
    os.replace(tmp, path)
    return cleaned


def reset_tuning(voice: str | None = None) -> None:
    _tuning_file(voice).unlink(missing_ok=True)


def is_tuned(voice: str) -> bool:
    return _tuning_file(voice).exists()


# speaking styles offered for side-by-side comparison on the Voice Setup page
STYLES = {"Steady": {"temp": 0.2, "steps": 2}, "Natural": {"temp": 0.5, "steps": 2},
          "Expressive": {"temp": 0.8, "steps": 3}}


def style_choices(voice: str | None = None) -> list[tuple[str, dict]]:
    """The settings in use now, followed by the ready-made styles."""
    current = get_tuning(voice)
    return [("Current", current)] + [(name, clean_tuning({**current, **style})) for name, style in STYLES.items()]


def variation_choices(group: str, voice: str | None = None) -> list[tuple[str, dict]]:
    """The settings in use, with one of pitch, speed or noise cleanup varied."""
    key, options = effects.VARIATIONS[group]
    current = get_tuning(voice)
    return [(label, clean_tuning({**current, key: value})) for label, value in options]


# (expression, quality steps) tried when searching for the closest match
MATCH_TRIALS = [(temp, steps) for temp in (0.2, 0.4, 0.7) for steps in (1, 3)]


def closest_settings(text: str, name: str, runs: int = 2, on_progress=lambda done, total: None,
                     refine: bool = False) -> list[dict]:
    """Try several settings and rank them by how well they match the voice's original recording, best first.

    Each setting is spoken `runs` times because every take sounds a little different; the score is the average.
    Speed is left as the user chose it, and noise cleanup is off because it moves away from the recording.
    refine: after the first round, also try settings just beside the best one (a finer search, a little slower).
    """
    target = voiceprint(name)
    if target is None:
        raise AppError("no_profile", "The original recording of this voice isn't stored, so it can't be compared.")
    base = {**get_tuning(name), "pitch": 0.0, "clean": 0}

    def judge(tuning: dict, clips: list[bytes]) -> dict:
        matches = [similarity.compare(target, similarity.profile(clip)) for clip in clips]
        mean = sum(m["score"] for m in matches) / len(matches)
        typical = min(range(len(clips)), key=lambda i: abs(matches[i]["score"] - mean))
        return {"tuning": tuning, "score": round(mean), "low": min(m["score"] for m in matches),
                "high": max(m["score"] for m in matches), "wav": clips[typical], "match": matches[typical],
                "clips": clips, "semitones": [m["semitones"] for m in matches if m["semitones"] is not None]}

    results, done = [], 0
    total = (len(MATCH_TRIALS) + (2 if refine else 0)) * runs

    def trial(temp: float, steps: int) -> None:
        nonlocal done
        tuning = clean_tuning({**base, "temp": temp, "steps": steps})
        clips = []
        for _ in range(runs):
            clips.append(synthesize(text, profile=name, tuning=tuning)[0])
            done += 1
            on_progress(done, total)
        results.append(judge(tuning, clips))

    for temp, steps in MATCH_TRIALS:
        trial(temp, steps)
    if refine:  # one step each side of the best expression, at the best quality
        leader = max(results, key=lambda r: r["score"])["tuning"]
        for temp in (leader["temp"] - 0.1, leader["temp"] + 0.1):
            trial(round(min(max(temp, 0.05), 1.5), 2), leader["steps"])
    results.sort(key=lambda r: -r["score"])
    best = results[0]
    if best["semitones"]:  # if the best one is consistently too high or low, see whether correcting that helps
        shift = -round(float(np.median(best["semitones"])) * 2) / 2
        if shift:
            tuning = clean_tuning({**best["tuning"], "pitch": shift})
            only_pitch = {**effects.NEUTRAL, "pitch": tuning["pitch"]}
            corrected = judge(tuning, [effects.process_wav(clip, only_pitch)[0] for clip in best["clips"]])
            if corrected["score"] > best["score"] + 2:  # a real gain, not chance
                results.insert(0, corrected)
    return results


# ---------------------------------------------------------------- per-language auto-tune
AUTO_KEYS = ("temp", "steps", "eos_threshold", "pitch")  # what auto-tune decides; speed and cleanup stay the user's


def rate_clip(match: int, clean: int) -> int:
    """One 0-100 rating for a spoken sample: how much it sounds like the voice, and how clean it is.

    A clip with clicks or breaks inside words is held at 55 or below, however close it sounds.
    """
    rating = round(0.55 * match + 0.45 * clean)
    return min(rating, 55) if clean < 60 else rating


def rating_label(rating: int) -> str:
    return "Excellent" if rating >= 80 else "Good" if rating >= 65 else "Fair" if rating >= 50 else "Weak"


def _languages_file(name: str):
    return _paths(name)[0] / "languages.json"


def _read_languages(name: str) -> dict:
    try:
        data = json.loads(_languages_file(name).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def language_results(name: str) -> dict[str, dict]:
    """What auto-tune found for a voice with the active model, by language code."""
    found = _read_languages(name).get(models.active_key(), {})
    return found if isinstance(found, dict) else {}


def language_result(name: str, language: str | None) -> dict | None:
    result = language_results(name).get(language or "")
    return result if isinstance(result, dict) and isinstance(result.get("tuning"), dict) else None


def _save_language_result(name: str, language: str, result: dict) -> None:
    data = _read_languages(name)
    data.setdefault(models.active_key(), {})[language] = result
    path = _languages_file(name)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def _score_clip(target: dict, wav: bytes) -> tuple[int, int, list[str], float | None]:
    """(match to the voice, cleanliness, problems found, pitch difference in semitones) for one spoken clip."""
    try:
        match = similarity.compare(target, similarity.profile(wav))
    except AppError:  # too little speech to measure the voice
        match = {"score": 0}
    faults = glitch.analyse_wav(wav)
    return match["score"], faults["score"], faults["issues"], match.get("semitones")


def tune_languages(name: str, languages: list[str] | None = None, on_progress=lambda done, total, label: None) -> dict:
    """Find the best settings for each language the active model speaks, and rate how well the voice does in it.

    Per language, a short sample sentence is spoken with different settings and every take is scored for likeness to
    the original recording and for clicks or breaks. The search has four steps:
      1. expression (temp 0.2/0.4/0.7) x quality steps (1/3): six takes
      2. the expression just below and above the best one
      3. a pitch correction, if the best take is consistently higher or lower than the original voice
      4. two extra takes of the two best settings, so one lucky take cannot win
    The winner is saved and used automatically whenever that language is spoken.
    Returns {language: result}; result = {"tuning", "match", "clean", "rating", "issues", "at"}.
    """
    target = voiceprint(name)
    if target is None:
        raise AppError("no_profile", "The original recording of this voice isn't stored, so it can't be rated.")
    langs = [c for c in (languages or models.current()["languages"]) if c in models.SAMPLES]
    base = {**get_tuning(name), "pitch": 0.0, "clean": 0}
    per_language = len(MATCH_TRIALS) + 2 + 1 + 4
    total, done, out = len(langs) * per_language, 0, {}

    def rating_of(entry) -> float:
        return sum(rate_clip(m, c) for m, c, _, _ in entry[1]) / len(entry[1])

    for index, code in enumerate(langs):
        text, label = models.SAMPLES[code], models.LANGUAGE_NAMES[code].split(" (")[0]

        def take(entry) -> bool:
            nonlocal done
            try:
                wav = synthesize(text, profile=name, tuning=entry[0])[0]
                entry[1].append(_score_clip(target, wav))
            except AppError:
                return False
            finally:
                done += 1
                on_progress(min(done, total), total, label)
            return True

        def trial(**changes) -> list:
            entry = [clean_tuning({**base, **changes}), []]
            return entry if take(entry) else []

        scored = [e for e in (trial(temp=t, steps=st) for t, st in MATCH_TRIALS) if e]
        if scored:
            leader = max(scored, key=rating_of)[0]
            scored += [e for e in (trial(temp=round(min(max(leader["temp"] + d, 0.05), 1.5), 2), steps=leader["steps"])
                                   for d in (-0.1, 0.1)) if e]
            best = max(scored, key=rating_of)
            offsets = [x for _, _, _, x in best[1] if x is not None]
            shift = -round(float(np.median(offsets)) * 2) / 2 if offsets else 0.0
            if shift:  # consistently off: speak at the corrected pitch
                scored += [e for e in [trial(temp=best[0]["temp"], steps=best[0]["steps"], pitch=shift)] if e]
            for entry in sorted(scored, key=rating_of, reverse=True)[:2]:
                for _ in range(2):
                    take(entry)
        done = (index + 1) * per_language  # the steps that were not needed still count as done
        on_progress(min(done, total), total, label)
        if not scored:
            continue
        best = max(scored, key=rating_of)
        match = round(sum(m for m, _, _, _ in best[1]) / len(best[1]))
        clean = round(sum(c for _, c, _, _ in best[1]) / len(best[1]))
        issues = sorted({i for _, _, found, _ in best[1] for i in found})
        result = {"tuning": {k: best[0][k] for k in AUTO_KEYS}, "match": match, "clean": clean,
                  "rating": rate_clip(match, clean), "issues": issues, "at": time.time()}
        _save_language_result(name, code, result)
        out[code] = result
    if out:
        set_missing_defaults()  # a language nobody was chosen for gets its best voice; chosen ones are kept
    return out


def set_missing_defaults() -> list[str]:
    """Give every language that has no default voice its best-rated voice. Never replaces a choice already made.

    Returns the language codes that got a default.
    """
    chosen, names = language_defaults(), [p["name"] for p in list_profiles()]
    added = []
    for code in models.current()["languages"]:
        rated = [(r["rating"], n) for n in names if (r := language_result(n, code))]
        if code not in chosen and rated:
            set_language_default(code, max(rated)[1])
            added.append(code)
    return added


# ---------------------------------------------------------------- default voice per language
def _defaults_file():
    return get_settings().voice_dir / "language_defaults.json"


def language_defaults() -> dict[str, str]:
    """{language code: voice name} set automatically after tuning. Voices that no longer exist are left out."""
    try:
        data = json.loads(_defaults_file().read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {code: name for code, name in data.items() if code in models.LANGUAGE_NAMES and isinstance(name, str)
            and profile_exists(name)}


def set_language_default(language: str, name: str | None) -> None:
    """Make a voice the default for one language (name=None clears it)."""
    if language not in models.LANGUAGE_NAMES:
        raise AppError("bad_input", f"Unknown language {language!r}.")
    if name is not None and not profile_exists(name):
        raise AppError("no_profile", f"There is no profile named {name!r}.")
    data = language_defaults()
    if name is None:
        data.pop(language, None)
    else:
        data[language] = name
    path = _defaults_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def voice_for(text: str, fallback: str | None = None) -> str | None:
    """The voice to speak a text: the default chosen for its language, else `fallback`."""
    return language_defaults().get(models.detect_language(text)) or fallback


# ---------------------------------------------------------------- profiles
def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "-", (name or "").lower().strip()).strip("-")[:32]
    if not s:
        raise AppError("bad_audio", "Give the profile a name using letters or numbers.")
    return s


def _state_name(key: str) -> str:
    return "profile.safetensors" if key == models.DEFAULT else f"profile.{key}.safetensors"


def _paths(name: str, key: str | None = None):
    """(voice folder, recording, saved voice state for a model, the active one by default). Each model keeps its
    own state file."""
    d = get_settings().profiles_dir / name
    return d, d / "reference.wav", d / _state_name(key or models.active_key())


def _has_voice(name: str) -> bool:
    """A voice exists if its recording or any model's saved state does: states are re-made from the recording."""
    d = _paths(name)[0]
    return d.is_dir() and ((d / "reference.wav").exists() or any(d.glob("profile*.safetensors")))


def _migrate_legacy() -> None:
    """Move the single profile of earlier versions into profiles/default/."""
    s = get_settings()
    if s.legacy_profile_path.exists() and not (s.profiles_dir / "default").exists():
        d, ref, prof = _paths("default")
        d.mkdir(parents=True, exist_ok=True)
        os.replace(s.legacy_profile_path, prof)
        if s.legacy_reference_path.exists():
            os.replace(s.legacy_reference_path, ref)
        if not s.active_file.exists():
            s.active_file.write_text("default")


def list_profiles() -> list[dict]:
    _migrate_legacy()
    root = get_settings().profiles_dir
    out = []
    if root.exists():
        for d in sorted(root.iterdir()):
            files = sorted(d.glob("profile*.safetensors")) + [d / "reference.wav"]
            files = [f for f in files if f.exists()]
            if d.is_dir() and files:
                states = [f for f in files if f.suffix == ".safetensors"]
                shown = _paths(d.name)[2] if _paths(d.name)[2].exists() else (states or files)[0]
                out.append({"name": d.name, "created": shown.stat().st_mtime, "kb": shown.stat().st_size / 1024,
                            "has_reference": (d / "reference.wav").exists()})
    return out


def active_profile() -> str | None:
    names = [p["name"] for p in list_profiles()]
    try:
        chosen = get_settings().active_file.read_text().strip()
    except OSError:
        chosen = ""
    return chosen if chosen in names else (names[0] if names else None)


def set_active(name: str) -> None:
    if name not in [p["name"] for p in list_profiles()]:
        raise AppError("no_profile", f"There is no profile named {name!r}.")
    s = get_settings()
    s.voice_dir.mkdir(parents=True, exist_ok=True)
    s.active_file.write_text(name)


def profile_exists(name: str | None = None) -> bool:
    name = name or active_profile()
    return bool(name) and _has_voice(name)


def profile_info(name: str | None = None) -> dict | None:
    name = name or active_profile()
    if not name or not _has_voice(name):
        return None
    mine = next((p for p in list_profiles() if p["name"] == name), None)
    return {"name": name, "created": mine["created"], "profile_kb": mine["kb"], "has_reference": mine["has_reference"]}


def prepare_reference(wav_bytes: bytes, denoise: str = "off") -> tuple[bytes, dict]:
    """The exact audio a voice is built from: validated, trimmed, optionally de-noised, level-boosted."""
    original = validate_reference(wav_bytes)
    spoken = trim_silence(wav_bytes)  # don't spend the few seconds used for the voice on silence
    if wav_info(spoken)[0] >= MIN_REF_S:
        wav_bytes = spoken
    length = wav_info(wav_bytes)[0]
    trimmed = length > USE_REF_S
    if trimmed:  # a clip of 10-20 s is enough; keep the first USE_REF_S seconds
        wav_bytes = trim_wav(wav_bytes, USE_REF_S)
        validate_reference(wav_bytes)  # the kept part must contain speech
    if denoise != "off":
        wav_bytes = reduce_noise(wav_bytes, denoise)
        validate_reference(wav_bytes)  # cleaning must not leave silence
    wav_bytes = normalize_wav(wav_bytes)  # boost a quiet recording before encoding the voice
    return wav_bytes, {"duration_s": min(length, USE_REF_S), "original_s": original, "trimmed": trimmed,
                       "denoise": denoise}


def build_profile(wav_bytes: bytes, name: str = "default", make_active: bool = True,
                  denoise: str | None = None) -> dict:
    """Validate the recording, store it privately, build the voice state and save it as a named profile.

    denoise: off, light, medium or strong (default: the POCKET_DENOISE setting).
    """
    s = get_settings()
    name = slug(name)
    wav_bytes, details = prepare_reference(wav_bytes, s.denoise if denoise is None else denoise)
    if shutil.disk_usage(s.data_dir if s.data_dir.exists() else s.data_dir.parent).free < 200 * 1024**2:
        raise AppError("disk", "Less than 200 MB of free disk space.")
    d, ref, prof = _paths(name)
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(s.voice_dir, 0o700)
    ref_tmp = ref.with_suffix(".tmp.wav")
    prof_tmp = prof.with_suffix(".tmp")
    ref_tmp.write_bytes(wav_bytes)
    os.chmod(ref_tmp, 0o600)
    with _lock:
        model = _get_model()
        try:
            from pocket_tts import export_model_state

            t = time.perf_counter()
            state = model.get_state_for_audio_prompt(str(ref_tmp))
            last_timings["voice_state_s"] = time.perf_counter() - t
            export_model_state(state, str(prof_tmp))
        except AppError:
            ref_tmp.unlink(missing_ok=True)
            raise
        except Exception as e:
            ref_tmp.unlink(missing_ok=True)
            prof_tmp.unlink(missing_ok=True)
            raise _explain("Voice profile creation failed", e) from e
        os.replace(ref_tmp, ref)
        os.replace(prof_tmp, prof)
        for stale in d.glob("profile*.safetensors"):  # states other models made from the previous recording
            if stale != prof:
                stale.unlink(missing_ok=True)
        shutil.rmtree(d / "fillers", ignore_errors=True)  # phrases made with the previous recording
        os.chmod(prof, 0o600)
        _states[name] = (prof.stat().st_mtime, state)
    facts = save_voiceprint(name, wav_bytes)  # replacing a voice replaces its voiceprint too
    if make_active:
        set_active(name)
    return {"name": name, **details, "voice_state_s": last_timings["voice_state_s"],
            "quality": facts and facts["quality"], "ceiling": facts and facts["ceiling"]}


def _encode_from_recording(name: str, key: str | None = None) -> None:
    """Make a model's voice state (the active one's by default) for an existing voice from its recording (once)."""
    _, ref, prof = _paths(name, key)
    tmp = prof.with_suffix(".tmp")
    try:
        from pocket_tts import export_model_state

        state = _model_for(key or models.active_key()).get_state_for_audio_prompt(str(ref))
        export_model_state(state, str(tmp))
        os.replace(tmp, prof)
        os.chmod(prof, 0o600)
    except AppError:
        raise
    except Exception as e:
        tmp.unlink(missing_ok=True)
        label = models.MODELS[key or models.active_key()]["label"]
        raise _explain(f"Could not prepare the voice '{name}' for the {label} model", e) from e


def _load_state(name: str, key: str | None = None):
    """Load a saved voice state from disk (cached; reloaded if the file changes). key: a model other than the
    active one (the voice is encoded for it from its recording the first time)."""
    other = key is not None and key != models.active_key()
    _, ref, prof = _paths(name, key)
    if not prof.exists():
        if not ref.exists():
            raise AppError("no_profile", "No voice profile yet. Create one on the Voice Setup page.")
        _encode_from_recording(name, key)  # a voice made with another model: encode its recording for this one
    mtime = prof.stat().st_mtime
    cache, slot = (_extra_states, (key, name)) if other else (_states, name)
    cached = cache.get(slot)
    if cached is None or cached[0] != mtime:
        model = _model_for(key) if other else _get_model()
        t = time.perf_counter()
        try:
            state = model.get_state_for_audio_prompt(str(prof))
        except Exception as e:
            raise AppError("tts", f"Could not load the saved voice profile (re-create it): {e}") from e
        cache[slot] = (mtime, state)
        last_timings["profile_load_s"] = time.perf_counter() - t
    return cache[slot][1]


def reference_wav(name: str) -> bytes | None:
    """The recording a voice was built from (for listening and comparing on the Voice Setup page)."""
    try:
        return _paths(slug(name))[1].read_bytes()
    except OSError:
        return None


# ---------------------------------------------------------------- voiceprint
# What was measured about the original recording when the voice was built. Every AI version is scored against
# this stored measurement, so the recording is analysed once and the numbers stay with the voice.
def _voiceprint_file(name: str):
    return _paths(slug(name))[0] / "voiceprint.json"


def _read_voiceprint_file(name: str) -> dict:
    try:
        data = json.loads(_voiceprint_file(name).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) and isinstance(data.get("print"), dict) else {}


def _write_voiceprint_file(name: str, data: dict) -> None:
    path = _voiceprint_file(name)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def save_voiceprint(name: str, wav: bytes) -> dict | None:
    """Measure the recording a voice was built from and keep the result. None if it can't be measured."""
    try:
        data = {"print": similarity.to_json(similarity.profile(wav)), "quality": check_quality(wav)["score"],
                "ceiling": similarity.own_score(wav), "measured": time.time(), "best": None}
        _write_voiceprint_file(name, data)
        return data
    except Exception as e:  # a voice must still be created if its measurement fails
        log.warning("Could not store a voiceprint for %s: %s", name, e)
        return None


def voice_facts(name: str) -> dict | None:
    """The stored facts about a voice's recording: print, quality, ceiling, best match so far.

    Voices made before voiceprints existed are measured the first time they are asked for.
    """
    data = _read_voiceprint_file(name)
    if not data:
        recording = reference_wav(name)
        data = save_voiceprint(name, recording) if recording else None
    return data or None


def voiceprint(name: str) -> dict | None:
    facts = voice_facts(name)
    return similarity.from_json(facts["print"]) if facts else None


def record_match(name: str, score: int, tuning: dict) -> None:
    """Remember the best match score reached with the settings the user kept for this voice."""
    data = _read_voiceprint_file(name)
    if data:
        data["best"] = {"score": int(score), "tuning": clean_tuning(tuning), "at": time.time()}
        try:
            _write_voiceprint_file(name, data)
        except OSError as e:
            log.warning("Could not remember the match for %s: %s", name, e)


def rename_profile(old: str, new: str) -> str:
    """Give a voice a new name (its recording, settings and voiceprint move with it). Returns the saved name."""
    old, new = slug(old), slug(new)
    if not profile_exists(old):
        raise AppError("no_profile", f"There is no profile named {old!r}.")
    if new == old:
        return new
    if _paths(new)[0].exists():
        raise AppError("bad_audio", f"A voice called {new!r} already exists. Pick another name.")
    was_active = active_profile() == old
    moved = [code for code, voice in language_defaults().items() if voice == old]
    with _lock:
        os.replace(_paths(old)[0], _paths(new)[0])
        _states.pop(old, None)
        for slot in [k for k in _extra_states if k[1] == old]:
            _extra_states.pop(slot, None)
    for code in moved:
        set_language_default(code, new)
    if was_active:
        set_active(new)
    return new


def delete_profile(name: str | None = None) -> None:
    """Delete a profile's reference recording and saved voice state (the active one by default)."""
    name = name or active_profile()
    if not name:
        return
    d = _paths(name)[0]
    with _lock:
        shutil.rmtree(d, ignore_errors=True)
        _states.pop(name, None)
        for slot in [k for k in _extra_states if k[1] == name]:
            _extra_states.pop(slot, None)


# ---------------------------------------------------------------- synthesis
def synthesize_stream(text: str, profile: str | None = None, tuning: dict | None = None,
                      first_chunk_s: float = 0.4, chunk_s: float = 0.8):
    """Speak text piece by piece. Yields (samples float32, sample_rate) while the model is still generating."""
    text = (text or "").strip()
    if not text:
        raise AppError("tts", "Nothing to speak.")
    name = profile or active_profile()
    if not name:
        raise AppError("no_profile", "No voice profile yet. Create one on the Voice Setup page.")
    t = clean_tuning(tuning) if tuning is not None else get_tuning(name, models.detect_language(text))
    key = models.route(text)  # English text: the official English model; other languages: the multilingual one
    with _lock:
        state = _load_state(name) if key == models.active_key() else _load_state(name, key)
        model = _model_for(key)
        model.temp, model.sampler_decode_steps, model.eos_threshold = t["temp"], t["steps"], t["eos_threshold"]
        rate = int(model.sample_rate)
        shaping = effects.active(t)  # effects need the whole sentence: pieces processed alone would click
        held, size, wanted = [], 0, float("inf") if shaping else first_chunk_s * rate
        try:
            for piece in _spoken_chunks(model, state, text[:MAX_TEXT_CHARS], key):
                samples = np.asarray(piece.detach().cpu().numpy() if hasattr(piece, "detach") else piece,
                                     dtype=np.float32).reshape(-1)
                held.append(samples)
                size += samples.size
                if size >= wanted:
                    yield np.concatenate(held), rate
                    held, size, wanted = [], 0, chunk_s * rate
        except Exception as e:
            raise AppError("tts", f"Speech generation failed: {e}") from e
        if held:
            samples = np.concatenate(held)
            yield (effects.apply(samples, rate, t) if shaping else samples), rate


# ---------------------------------------------------------------- fillers and warm-up
FILLERS = {"think": ["Hmm, let me think.", "Okay, one second.", "Right, so..."],
           "search": ["Let me check that for you.", "One moment, I'm looking it up."]}


def _filler_path(name: str, text: str):
    key = hashlib.sha1(f"{models.active_key()}|{text}|{json.dumps(get_tuning(name), sort_keys=True)}"
                       .encode()).hexdigest()[:16]
    return _paths(name)[0] / "fillers" / f"{key}.wav"


def filler(kind: str, profile: str | None = None) -> bytes | None:
    """A ready-made short phrase in this voice, or None. Never generates (so it never adds delay)."""
    name = profile or active_profile()
    if not name or not models.speaks("en"):  # the stock phrases are English
        return None
    ready = [p for p in (_filler_path(name, t) for t in FILLERS.get(kind, [])) if p.exists()]
    return random.choice(ready).read_bytes() if ready else None


def make_fillers(profile: str | None = None) -> int:
    """Generate any missing filler phrases for a voice. Returns how many were created."""
    name = profile or active_profile()
    if not name or not profile_exists(name) or not models.speaks("en"):
        return 0
    made = 0
    for text in (t for phrases in FILLERS.values() for t in phrases):
        path = _filler_path(name, text)
        if path.exists():
            continue
        wav, _ = synthesize(text, profile=name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(wav)
        os.chmod(path, 0o600)
        made += 1
    return made


def warm_up() -> None:
    """Load the model and the default voice ahead of the first question (run in the background at startup)."""
    try:
        name = active_profile()
        if not name:
            return
        with _lock:
            _load_state(name)
        if get_settings().fillers:
            make_fillers(name)
    except Exception as e:  # the first real request will report any problem to the user
        log.warning("voice warm-up skipped: %s", e)


def synthesize(text: str, profile: str | None = None, tuning: dict | None = None) -> tuple[bytes, float]:
    """Speak text. Returns (wav_bytes, audio_duration_s).

    profile: profile name (default: the active one). tuning: override of the saved generation settings.
    """
    text = (text or "").strip()
    if not text:
        raise AppError("tts", "Nothing to speak.")
    name = profile or active_profile()
    if not name:
        raise AppError("no_profile", "No voice profile yet. Create one on the Voice Setup page.")
    t = clean_tuning(tuning) if tuning is not None else get_tuning(name, models.detect_language(text))
    key = models.route(text)
    with _lock:
        state = _load_state(name) if key == models.active_key() else _load_state(name, key)
        model = _model_for(key)
        model.temp = t["temp"]
        model.sampler_decode_steps = t["steps"]
        model.eos_threshold = t["eos_threshold"]
        try:
            if models.MODELS[key].get("max_tokens"):
                audio = [np.asarray(c.detach().cpu().numpy() if hasattr(c, "detach") else c, dtype=np.float32).reshape(-1)
                         for c in _spoken_chunks(model, state, text[:MAX_TEXT_CHARS], key)]
                audio = np.concatenate(audio)
            else:
                audio = model.generate_audio(state, text[:MAX_TEXT_CHARS])
        except Exception as e:
            raise AppError("tts", f"Speech generation failed: {e}") from e
        samples = np.asarray(audio.detach().cpu().numpy() if hasattr(audio, "detach") else audio, dtype=np.float32).reshape(-1)
        rate = int(model.sample_rate)
    samples = effects.apply(samples, rate, t)
    return float_to_wav(samples, rate), len(samples) / rate
