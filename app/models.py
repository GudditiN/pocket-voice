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
        # its config names the weights and tokenizer by bare file name, which pocket-tts looks for in the folder
        # the app runs from. The app makes a copy of the config that points at the Hugging Face repo instead.
        "relative_files_in": "Thanushttk/pocket-tts-multilingual",
        "languages": ["en", "hi", "te", "ta", "mr", "kn", "ml"],
        "asr": None,  # Whisper picks the language, or the user chooses one
        # Its word list is small (4000 pieces), so Indic sentences become many more tokens than English ones, and
        # pocket-tts skips words in chunks over 50 tokens. Text is cut into pieces of at most this many tokens.
        "max_tokens": 30,
        "size": "about 420 MB download, once",
        "source": "https://huggingface.co/Thanushttk/pocket-tts-multilingual",
        "license": "CC-BY-4.0",
        "note": "One model for seven languages, and sentences that mix English with them. An early community "
                "fine-tune: listen before you rely on it.",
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

# One question, asked in every language, to compare how a voice sounds in each of them.
TEST_QUESTION = {
    "en": "Can you briefly explain what Docker is, how it works, and why developers use it?",
    "hi": "क्या आप संक्षेप में बता सकते हैं कि Docker क्या है, यह कैसे काम करता है और डेवलपर्स इसका इस्तेमाल क्यों करते हैं?",
    "te": "Docker అంటే ఏమిటి, అది ఎలా పనిచేస్తుంది, డెవలపర్లు దాన్ని ఎందుకు ఉపయోగిస్తారు అనేది క్లుప్తంగా వివరించగలరా?",
    "ta": "Docker என்றால் என்ன, அது எப்படி செயல்படுகிறது, டெவலப்பர்கள் அதை ஏன் பயன்படுத்துகிறார்கள் என்பதைச் சுருக்கமாக விளக்க முடியுமா?",
    "mr": "Docker म्हणजे काय, ते कसे काम करते आणि डेव्हलपर्स त्याचा वापर का करतात, हे थोडक्यात सांगू शकता का?",
    "kn": "Docker ಎಂದರೇನು, ಅದು ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ ಮತ್ತು ಡೆವಲಪರ್‌ಗಳು ಅದನ್ನು ಏಕೆ ಬಳಸುತ್ತಾರೆ ಎಂಬುದನ್ನು ಸಂಕ್ಷಿಪ್ತವಾಗಿ ವಿವರಿಸಬಹುದೇ?",
    "ml": "Docker എന്താണ്, അത് എങ്ങനെ പ്രവർത്തിക്കുന്നു, ഡെവലപ്പർമാർ അത് എന്തിനാണ് ഉപയോഗിക്കുന്നത് എന്ന് ചുരുക്കത്തിൽ വിശദീകരിക്കാമോ?",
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


def signature() -> tuple:
    """Changes whenever the model or the language choice changes, so open pages know to refresh."""
    return (active_key(), _read("asr_language.txt"))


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
    names = ", ".join(LANGUAGE_NAMES[c].split(" (")[0] for c in languages)
    return (f"Answer in the language the user spoke or wrote, if it is one of: {names}. Use that language's own "
            "script (for example Devanagari for Hindi). Mixing English words into Hindi is fine. Keep sentences "
            "short, and write numbers and abbreviations the way they are spoken.")


# Unicode blocks that tell the languages apart by their script. Marathi shares Devanagari with Hindi.
_SCRIPTS = {"te": (0x0C00, 0x0C7F), "ta": (0x0B80, 0x0BFF), "kn": (0x0C80, 0x0CFF), "ml": (0x0D00, 0x0D7F),
            "hi": (0x0900, 0x097F)}


def detect_language(text: str) -> str:
    """The language a text is mostly written in, by script: Latin is English. Mixed text goes to the larger share.

    Devanagari counts as Marathi only if Marathi is what the user chose for speech recognition.
    """
    counts: dict[str, int] = {}
    for ch in text or "":
        code = ord(ch)
        if ch.isascii():
            if ch.isalpha():
                counts["en"] = counts.get("en", 0) + 1
            continue
        for lang, (lo, hi) in _SCRIPTS.items():
            if lo <= code <= hi:
                counts[lang] = counts.get(lang, 0) + 1
                break
    if not counts:
        return "en"
    best = max(counts, key=counts.get)
    if best == "hi" and _read("asr_language.txt") == "mr":
        return "mr"
    return best


def route(text: str) -> str:
    """Which model should speak a text. With the multilingual model chosen, plain English goes to the official
    English model (the multilingual one is weaker at English); anything with Indian-script letters goes to the
    multilingual one. With the English model chosen, it always speaks.
    """
    chosen = active_key()
    if chosen != "multilingual":
        return chosen
    indic = any(not ch.isascii() and any(lo <= ord(ch) <= hi for lo, hi in _SCRIPTS.values()) for ch in text or "")
    return "multilingual" if indic else "english"
