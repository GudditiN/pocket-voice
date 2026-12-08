"""The voice models the app can use, which one is active, and what language each one speaks.

No heavy imports here, so the speech-recognition and language-model code can ask "what language?" cheaply.
All listed models are free to use (CC-BY-4.0: credit the authors if you share the results).
"""
from __future__ import annotations

import os

from config import get_settings

DEFAULT = "english"

MODELS: dict[str, dict] = {
    "english": {
        "label": "English · official PocketTTS",
        "config": None,  # the library's own default
        "languages": ["en"],
        "asr": "en",
        "size": "the standard model",
        "source": "https://huggingface.co/kyutai/pocket-tts",
        "license": "CC-BY-4.0",
        "note": "The reference model. Best English quality and the safest choice.",
    },
    "multilingual": {
        "label": "Multilingual · English, Hindi, Telugu + 5 more (community)",
        "config": "hf://Thanushttk/pocket-tts-multilingual/config.yaml",
        # its config names the weights and tokenizer by relative path, so the three files are fetched into the
        # Hugging Face cache and the config is read from there (the sample clips are skipped)
        "snapshot": {"repo": "Thanushttk/pocket-tts-multilingual",
                     "files": ["config.yaml", "model.safetensors", "tokenizer.model"]},
        "languages": ["en", "hi", "te", "ta", "mr", "kn", "ml"],
        "asr": None,  # Whisper picks the language, or the user chooses one
        "size": "about 420 MB download, once",
        "source": "https://huggingface.co/Thanushttk/pocket-tts-multilingual",
        "license": "CC-BY-4.0",
        "note": "One model for seven languages, and sentences that mix English with them. An early community "
                "fine-tune: listen before you rely on it.",
    },
    "hindi": {
        "label": "Hindi only · saryps-labs (community, experimental)",
        "config": "hf://saryps-labs/pocket-tts-hindi/config.yaml",
        "languages": ["hi"],
        "asr": "hi",
        "size": "about 220–410 MB download, once",
        "source": "https://huggingface.co/saryps-labs/pocket-tts-hindi",
        "license": "CC-BY-4.0",
        "note": "Smaller and Hindi-only. A v0.1 research release that may need a newer pocket-tts than this app "
                "installs: if it fails to load, your previous model stays active.",
    },
}

LANGUAGE_NAMES = {"en": "English", "hi": "Hindi (हिन्दी)", "te": "Telugu (తెలుగు)", "ta": "Tamil (தமிழ்)",
                  "mr": "Marathi (मराठी)", "kn": "Kannada (ಕನ್ನಡ)", "ml": "Malayalam (മലയാളം)"}

SAMPLES = {
    "en": "Hello! This is an AI-generated voice based on my own recording.",
    "hi": "नमस्ते! यह मेरी अपनी रिकॉर्डिंग पर आधारित एआई आवाज़ है। आज मौसम बहुत अच्छा है।",
    "te": "నమస్కారం! ఇది నా స్వంత రికార్డింగ్ ఆధారంగా తయారైన AI స్వరం.",
    "ta": "வணக்கம்! இது என் சொந்த பதிவை அடிப்படையாகக் கொண்ட AI குரல்.",
    "mr": "नमस्कार! हा माझ्या स्वतःच्या रेकॉर्डिंगवर आधारित एआय आवाज आहे.",
    "kn": "ನಮಸ್ಕಾರ! ಇದು ನನ್ನ ಸ್ವಂತ ರೆಕಾರ್ಡಿಂಗ್ ಆಧಾರಿತ AI ಧ್ವನಿ.",
    "ml": "നമസ്കാരം! ഇത് എന്റെ സ്വന്തം റെക്കോർഡിംഗിൽ നിന്നുള്ള AI ശബ്ദമാണ്.",
    "mixed": "Hello, नमस्ते! आज का plan is simple: a short walk and a cup of chai.",
}

HINDI_PASSAGE = ("सुप्रभात! मैं अपनी आवाज़ रिकॉर्ड कर रहा हूँ ताकि मेरा निजी सहायक मेरी तरह बोल सके। मैं साफ़ और सामान्य "
                 "गति से बोलूँगा, जैसे किसी दोस्त को कुछ समझा रहा हूँ। चाहे मौसम की बात हो, कोई आसान सी रेसिपी हो या मेरा "
                 "कैलेंडर, मैं चाहता हूँ कि जवाब बिल्कुल मेरी आवाज़ जैसा लगे।")

AUTO = "auto"


def _file(name: str):
    return get_settings().voice_dir / name


def _read(name: str) -> str:
    try:
        return _file(name).read_text().strip()
    except OSError:
        return ""


def _write(name: str, value: str) -> None:
    path = _file(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(value)
    os.replace(tmp, path)


def active_key() -> str:
    """The model chosen in the app, else POCKET_MODEL from .env, else the English model."""
    for choice in (_read("model.txt"), os.environ.get("POCKET_MODEL", "").strip().lower()):
        if choice in MODELS:
            return choice
    return DEFAULT


def set_active_key(key: str) -> None:
    if key not in MODELS:
        raise ValueError(f"unknown model {key!r}")
    _write("model.txt", key)
    _file("asr_language.txt").unlink(missing_ok=True)  # the old choice may not exist in the new model


def current() -> dict:
    return {"key": active_key(), **MODELS[active_key()]}


def speaks(language: str) -> bool:
    return language in current()["languages"]


def asr_language() -> str | None:
    """Language code for speech recognition, or None to let Whisper detect it."""
    model = current()
    chosen = _read("asr_language.txt")
    if chosen == AUTO:
        return None
    if chosen in model["languages"]:
        return chosen
    return model["asr"]


def set_asr_language(code: str) -> None:
    _write("asr_language.txt", code if code in current()["languages"] else AUTO)


def reply_rule() -> str:
    """An extra line for the language model, so it answers in a language the voice can speak."""
    languages = current()["languages"]
    if languages == ["en"]:
        return ""
    if languages == ["hi"]:
        return ("Always answer in Hindi, written in Devanagari script. Keep sentences short and simple, and write "
                "numbers and abbreviations the way they are spoken.")
    names = ", ".join(LANGUAGE_NAMES[c].split(" (")[0] for c in languages)
    return (f"Answer in the language the user spoke or wrote, if it is one of: {names}. Use that language's own "
            "script (for example Devanagari for Hindi). Mixing English words into Hindi is fine. Keep sentences "
            "short, and write numbers and abbreviations the way they are spoken.")
