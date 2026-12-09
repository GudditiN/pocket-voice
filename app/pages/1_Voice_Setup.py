"""Manage voice profiles: create, test, choose the default and delete (reference conditioning, not fine-tuning)."""
import hashlib
import time
from datetime import datetime

import streamlit as st

import effects
import models
import quality
import similarity
import tts
import ui
from audio import background_level, decode_to_wav
from config import get_settings
from errors import AppError

ui.setup_page("Voice Setup", "🎤")
ui.hero("🎤 Voice Studio", "Record once. We measure your voice, build the AI copy, and tune it until it sounds like you.")
st.caption("PocketTTS conditions on a short recording and saves a reusable *voice profile*. This is not model "
           "training. Recordings and profiles stay on this machine, are never served by URL, and are git-ignored.")

ss = st.session_state
if "flash" in ss:
    st.success(ss.pop("flash"))

manage = ui.voice_admin()
with st.expander(f"🌐 Voice model: {models.current()['label']}", expanded=False):
    ui.model_switcher("setup")
profiles = tts.list_profiles()
names = [p["name"] for p in profiles]
active = tts.active_profile()
ui.stepper(["Record takes", "Build the voice", "Tune its sound", "Use it"],
           0 if not profiles else 3 if any(tts.is_tuned(n) for n in names) else 2)

def describe(tuning: dict) -> str:
    return (f"expression {tuning['temp']:.2f} · steps {tuning['steps']} · pitch {tuning['pitch']:+.1f} · "
            f"speed ×{tuning['speed']:.2f} · cleanup {effects.CLEAN_LEVELS[tuning['clean']]}")


def auto_tune(voice: str) -> dict:
    """Tune a voice for every language of the active model, with a progress bar. Returns {language: result}."""
    bar = st.progress(0.0, text="Starting…")
    return tts.tune_languages(
        voice, on_progress=lambda done, total, label: bar.progress(min(done / total, 1.0), text=f"Tuning for {label}…"))


def language_ratings(voice: str, key: str) -> None:
    """How well a voice does in each language, and the button that (re)tunes it for all of them."""
    found = tts.language_results(voice)
    spoken = models.current()["languages"]
    if found:
        rows = [{"Language": models.LANGUAGE_NAMES[c], "Rating": found[c]["rating"] if c in found else None,
                 "Verdict": tts.rating_label(found[c]["rating"]) if c in found else "not tuned yet",
                 "Likeness": found[c]["match"] if c in found else None,
                 "Clean": found[c]["clean"] if c in found else None,
                 "Notes": ", ".join(found[c]["issues"]) or "no clicks or breaks" if c in found else ""}
                for c in spoken]
        st.dataframe(rows, hide_index=True, use_container_width=True, column_config={
            "Rating": st.column_config.ProgressColumn("Rating", min_value=0, max_value=100, format="%d"),
            "Likeness": st.column_config.NumberColumn(help="How close the AI voice sounds to your recording (0-100)."),
            "Clean": st.column_config.NumberColumn(help="100 means no clicks, breaks inside words or distortion.")})
        weak = [models.LANGUAGE_NAMES[c].split(" (")[0] for c in spoken if c in found and found[c]["rating"] < 50]
        if weak:
            st.warning("Weak in: " + ", ".join(weak) + ". Another recording (or a different voice) may do better there.")
        st.caption("The best settings for each language are saved and used automatically whenever that language is spoken.")
    else:
        st.info("Not tuned for this model's languages yet.")
    if manage and st.button("🔁 Tune for all languages" if found else "✨ Tune for all languages", key=f"autotune_{key}"):
        try:
            done = auto_tune(voice)
            ss["flash"] = f"'{voice}' tuned for {len(done)} language{'s' * (len(done) != 1)}."
            st.rerun()
        except AppError as e:
            st.error(f"{e.message}  \n_Category: `{e.category}`_")


# ---------------------------------------------------------------- your voices
st.subheader("Your voices")
if not profiles:
    st.info("No voice profile yet." + (" Add one below." if manage else ""))
else:
    spoken = models.current()["languages"]
    samples = {models.LANGUAGE_NAMES[c]: models.SAMPLES[c] for c in spoken}
    if "en" in spoken and len(spoken) > 1:
        samples["Hindi + English mixed"] = models.SAMPLES["mixed"]
    pick = st.selectbox("Test sentence language", list(samples), key="sample_language") if len(samples) > 1 else None
    sentence = st.text_input("Test sentence", samples[pick] if pick else next(iter(samples.values())),
                             key=f"test_sentence_{pick}")
    for p in profiles:
        name = p["name"]
        facts = tts.voice_facts(name) if p["has_reference"] else None
        best = facts and facts.get("best")
        chips = "".join(f"<span class='pv-chip'>{text}</span>" for text in (
            [f"match {best['score']}/100"] if best else []) + [describe(tts.get_tuning(name))] * tts.is_tuned(name))
        card_col, ring_col, action_col = st.columns([5, 1.3, 2])
        with card_col:
            ui.voice_card(name, f"created {datetime.fromtimestamp(p['created']):%Y-%m-%d %H:%M} · {p['kb']:.0f} KB",
                          name == active, chips)
        with ring_col:
            ui.ring(best["score"] if best else None, "best match", size=84)
        with action_col:
            test = st.button("▶ Test", key=f"test_{name}", use_container_width=True)
            if manage:
                if st.button("⭐ Make default", key=f"default_{name}", disabled=name == active,
                             use_container_width=True):
                    tts.set_active(name)
                    ss["flash"] = f"'{name}' is now the default voice."
                    st.rerun()
                with st.popover("✏️ Rename", use_container_width=True):
                    renamed = st.text_input("New name", name, key=f"rename_to_{name}",
                                            help="Letters, numbers, - and _.")
                    if st.button("Save name", key=f"rename_{name}", type="primary"):
                        try:
                            saved_as = tts.rename_profile(name, renamed)
                            ss["flash"] = f"Renamed '{name}' to '{saved_as}'."
                            if ss.get("compare_voice") == name:
                                ss["tune_next"] = saved_as
                            st.rerun()
                        except AppError as e:
                            st.error(e.message)
                with st.popover("🗑 Delete", use_container_width=True):
                    st.write(f"Delete **{name}** and its recording? This cannot be undone.")
                    if st.button("Yes, delete", key=f"delete_{name}", type="primary"):
                        tts.delete_profile(name)
                        ss["flash"] = f"Deleted '{name}'."
                        st.rerun()
        with st.expander("🌐 Language ratings", expanded=False):
            language_ratings(name, name)
        if test:
            try:
                with st.spinner(f"Speaking in '{name}'…"):
                    t = time.perf_counter()
                    out, secs = tts.synthesize(sentence, profile=name)
                    took = time.perf_counter() - t
                st.audio(out, format="audio/wav", autoplay=True)
                st.caption(f"{secs:.1f}s of audio in {took:.1f}s (real-time factor {took / secs:.2f}; lower is faster).")
            except AppError as e:
                st.error(f"{e.message}  \n_Category: `{e.category}`_")

if not manage:
    st.stop()  # visitors on the shared link can listen, but not change voices

# ---------------------------------------------------------------- add or replace
PASSAGES = {
    "Everyday": "Good morning! I'm recording my own voice for a personal assistant. I'll speak clearly, at a natural "
                "pace, as if I were explaining something to a friend. Whether it's the weather, a quick recipe, or "
                "my calendar, I want the answer to sound just like me.",
    "Varied sounds": "The quick brown fox jumps over the lazy dog. Six big boats sailed through the misty harbor at "
                     "dawn, while seagulls circled above. Please call me when the package arrives, and remind me to "
                     "buy fresh bread, oranges, and a little honey.",
    "Conversational": "Honestly, I think the best way to learn something new is to try it yourself. Start small, "
                      "make a few mistakes, and keep going. By the end of the week, you'll be surprised how much you "
                      "remember, and how much fun it was.",
}

st.subheader("Add or replace a voice")
suggested = "default" if not names else next(f"voice-{i}" for i in range(2, len(names) + 3) if f"voice-{i}" not in names)
raw_name = st.text_input("Voice name", suggested, help="Letters, numbers, - and _. Use an existing name to replace it.")
try:
    new_name = tts.slug(raw_name)
except AppError as e:
    new_name = None
    st.error(e.message)
if new_name in names:
    st.warning(f"A voice called **{new_name}** exists and will be replaced.")
elif new_name and new_name != raw_name:
    st.caption(f"It will be saved as **{new_name}**.")
make_default = st.checkbox("Make this the default voice", value=True)

st.markdown("Use **your own voice** (or a voice you have explicit permission to use), in a quiet room.")
consent = st.checkbox("This is my own voice, or I have explicit permission to use it.")

if models.speaks("hi"):
    PASSAGES = {**PASSAGES, "हिन्दी (Hindi)": models.HINDI_PASSAGE}
choice = st.selectbox("Reading passage", list(PASSAGES))
with st.container(border=True):
    st.caption("🎙️ READ THIS ALOUD")
    st.markdown(f"<p class='pv-read'>{PASSAGES[choice]}</p>", unsafe_allow_html=True)
st.caption(f"Click the mic, wait a second, read the passage at a natural pace (about 15–20 s), then click stop. "
           f"Try each of the three passages and keep each take: the best one is picked for you. Minimum "
           f"{tts.MIN_REF_S:.0f} s. Silence at the ends is cut, and the first {tts.USE_REF_S:.0f} s are used.")

tab_rec, tab_up = st.tabs(["🎤 Record in browser", "⬆️ Upload a file"])
with tab_rec:
    recorded = st.audio_input("Record")
with tab_up:
    uploaded = st.file_uploader("Audio file (WAV, MP3, FLAC or OGG)", type=["wav", "mp3", "flac", "ogg"],
                                help="M4A/AAC isn't supported. Convert it to MP3 or WAV first.")
wav = None
if uploaded:
    try:
        wav = decode_to_wav(uploaded.getvalue())
    except AppError as e:
        st.error(e.message)
elif recorded:
    wav = recorded.getvalue()

MAX_TAKES = 3
takes = ss.setdefault("takes", [])  # recordings kept for comparison: in memory only, gone when the session ends


def show_report(report: dict) -> None:
    dial, text = st.columns([1, 4])
    with dial:
        ui.ring(report["score"], report["verdict"], size=96)
    with text:
        st.caption(f"{report['speech_s']:.0f} s of speech · your voice {report['speech_db']:.0f} dBFS · background "
                   f"{report['noise_db']:.0f} dBFS")
        for tip in report["advice"]:
            st.markdown(f"- {tip}")


if wav:
    st.audio(wav, format="audio/wav")  # preview; replace by uploading/recording again
    try:
        report = quality.check(wav)
        if report["score"] == 0:
            st.error(
                "No sound was captured. The browser is not getting audio from your microphone.\n\n"
                "- Open this app in a normal Chrome / Edge / Safari **tab**, not VS Code's built-in preview or Simple "
                "Browser (those block the microphone).\n"
                "- Click the lock icon in the address bar, allow the microphone, and pick the right input device.\n"
                "- Check the Mac input level in System Settings → Sound → Input.\n"
                "- Or record in another app and use the **Upload** tab (WAV, MP3, FLAC or OGG).")
        else:
            show_report(report)
            digest = hashlib.sha1(wav).hexdigest()
            if digest not in [take["id"] for take in takes]:
                if st.button(f"➕ Keep this take ({len(takes)} of {MAX_TAKES} kept)", disabled=len(takes) >= MAX_TAKES):
                    takes.append({"id": digest, "wav": wav, "report": report})
                    st.rerun()
    except AppError as e:
        st.error(e.message)

if takes:
    st.markdown("**Your takes**")
    best = max(range(len(takes)), key=lambda i: takes[i]["report"]["score"])
    for i, take in enumerate(takes):
        info, player, remove = st.columns([2, 4, 1])
        info.markdown(f"Take {i + 1}: **{take['report']['score']}/100** {take['report']['verdict']}"
                      + ("  ·  ⭐ best" if i == best else ""))
        player.audio(take["wav"], format="audio/wav")
        if remove.button("Remove", key=f"remove_{take['id']}"):
            takes.pop(i)
            st.rerun()
    picked = st.radio("Build the voice from", range(len(takes)), index=best, horizontal=True,
                      format_func=lambda i: f"Take {i + 1}")
    wav = takes[picked]["wav"]
    st.caption("The voice is built from the take selected here. Keep a new recording to compare it.")

LEVELS = ["off", "light", "medium", "strong"]
denoise = st.radio("Reduce background noise", LEVELS, index=LEVELS.index(get_settings().denoise), horizontal=True,
                   help="For steady noise such as a fan, hiss or hum. It cannot remove other voices or TV.")
if wav and denoise != "off":
    try:
        before, _ = tts.prepare_reference(wav, "off")
        after, _ = tts.prepare_reference(wav, denoise)
        left, right = st.columns(2)
        left.caption(f"Original · background {background_level(before):.0f} dBFS")
        left.audio(before, format="audio/wav")
        right.caption(f"Cleaned ({denoise}) · background {background_level(after):.0f} dBFS")
        right.audio(after, format="audio/wav")
        st.caption("Lower background is quieter. Listen to both: if your voice sounds metallic or muffled, "
                   "choose a lighter level.")
    except AppError as e:
        st.error(e.message)

if st.button("Create voice", type="primary", disabled=not (wav and consent and new_name)):
    t = time.perf_counter()
    try:
        with st.spinner("Loading PocketTTS (first run downloads the model) and encoding the voice…"):
            res = tts.build_profile(wav, name=new_name, make_active=make_default, denoise=denoise)
        note = (f" The first {res['duration_s']:.0f}s of speech from the {res['original_s']:.0f}s recording were used."
                if res["trimmed"] else "")
        ss.pop("takes", None)  # the kept recordings are no longer needed
        ss["tune_next"] = res["name"]
        ss.pop("compare", None)
        summary = ""
        try:  # the voice trains itself for every language of the model, no extra click
            rated = auto_tune(res["name"])
            if rated:
                summary = " Rated: " + ", ".join(f"{models.LANGUAGE_NAMES[c].split(' (')[0]} {r['rating']}"
                                                 for c, r in rated.items()) + "."
        except AppError as e:
            summary = f" Automatic language tuning did not finish: {e.message}"
        ss["flash"] = (f"Voice '{res['name']}' saved in {time.perf_counter() - t:.1f}s.{note}{summary} "
                       "Open “Language ratings” on the voice to see each language.")
        st.rerun()
    except AppError as e:
        st.error(f"{e.message}  \n_Category: `{e.category}`_")
if not consent and wav:
    st.caption("Tick the consent box to enable voice creation.")

# ---------------------------------------------------------------- step 3: how the voice sounds
CHECK, STYLE, MIX = "Original vs AI", "Speaking style", "Mix your own"


def speak_variations(group: str, text: str, voice: str, custom: dict | None) -> list[dict]:
    """One audio clip per choice. Pitch, speed and cleanup reuse one take, so only that setting differs."""
    if group == CHECK:
        choices = [("AI voice now", tts.get_tuning(voice))]
    elif group == STYLE:
        choices = tts.style_choices(voice)
    elif group == MIX:
        choices = [("Your mix", tts.clean_tuning(custom))]
    else:
        choices = tts.variation_choices(group, voice)
        base, _ = tts.synthesize(text, profile=voice, tuning={**tts.get_tuning(voice), **effects.NEUTRAL})
    items = []
    for label, tuning in choices:
        if group in effects.VARIATIONS:
            out, secs = effects.process_wav(base, tuning)
        else:
            out, secs = tts.synthesize(text, profile=voice, tuning=tuning)
        items.append({"label": label, "tuning": tuning, "wav": out, "secs": secs})
    add_matches(items, voice)
    return items


def add_matches(items: list[dict], voice: str) -> None:
    """Score each clip against the voiceprint stored when the voice was built."""
    stored = tts.voiceprint(voice)
    if stored is None:
        return
    try:
        for item in items:
            item["print"] = similarity.profile(item["wav"])
            item["match"] = similarity.compare(stored, item["print"])
    except AppError as e:
        st.warning(f"Match score not available: {e.message}")


def keep(item: dict, voice: str, score: int | None) -> None:
    tts.save_tuning(item["tuning"], voice=voice)
    if score is not None:
        tts.record_match(voice, score, item["tuning"])
    for key in ("closest", "compare"):
        ss.pop(key, None)
    ss["flash"] = f"Saved for '{voice}': {describe(item['tuning'])}."
    st.rerun()


def tile(item: dict, closest: bool, key: str, voice: str, usable: bool = True) -> None:
    """One AI version: dial, player, tone and pitch bars, and a button to keep it."""
    match = item.get("match")
    st.markdown(f"<div class='pv-tile{' best' if closest else ''}'><h5>{'⭐ ' if closest else ''}"
                f"{item.get('label', 'AI version')}</h5></div>", unsafe_allow_html=True)
    if match:
        ui.ring(match["score"], match["verdict"], size=100)
        ui.meter("Tone", match["tone"])
        ui.meter("Pitch", match["pitch"], "" if match["semitones"] is None else f" ({match['semitones']:+.1f} st)")
    st.audio(item["wav"], format="audio/wav")
    st.caption(describe(item["tuning"]))
    if usable and st.button("✅ Use this", key=key, use_container_width=True):
        keep(item, voice, match["score"] if match else None)


@st.cache_data(show_spinner=False, max_entries=16)
def own_ceiling(wav: bytes) -> int | None:
    try:
        return similarity.own_score(wav)
    except AppError:
        return None


def find_closest(voice: str, text: str) -> None:
    """Button that searches the settings for the version nearest to the original recording."""
    trials = len(tts.MATCH_TRIALS) + 2
    if st.button("✨ Auto-tune this voice", type="primary", use_container_width=True,
                 help=f"Speaks the sentence {trials * 2} times with different settings and ranks them. "
                      "It can take a few minutes."):
        ss.pop("closest", None)
        bar = st.progress(0.0, text="Trying settings…")
        try:
            found = tts.closest_settings(
                text, voice, refine=True,
                on_progress=lambda done, total: bar.progress(done / total, text=f"Take {done} of {total}…"))
            ss["closest"] = {"voice": voice, "items": found[:3]}
        except AppError as e:
            st.error(f"{e.message}  \n_Category: `{e.category}`_")
        bar.empty()
    found = ss.get("closest")
    if found and found["voice"] == voice:
        st.markdown("#### Closest versions")
        st.caption("Each is the average of two takes. The first is the one nearest your recording.")
        stored = tts.voiceprint(voice)
        for i, (column, item) in enumerate(zip(st.columns(len(found["items"])), found["items"])):
            item = {**item, "label": f"Option {i + 1} · takes {item['low']}–{item['high']}"}
            with column:
                tile(item, i == 0, f"closest_{i}", voice)
        if stored is not None:
            ui.spectrum_chart(stored, [(f"Option {i + 1}", similarity.profile(item["wav"]))
                                       for i, item in enumerate(found["items"])])
            st.caption("The black line is your recording. The closer a dotted line follows it, the more alike the "
                       "tone of the voices.")
    with st.expander("How to get an even closer match"):
        st.markdown(
            "The recording matters most, because the voice copies it, noise and all.\n\n"
            "1. Record in a quiet, soft room (curtains and furniture reduce echo), a hand's width from the mic.\n"
            "2. Speak 15–20 s in your everyday tone, the way you want the assistant to talk.\n"
            "3. Keep three takes and aim for a recording score of 85 or more.\n"
            "4. Leave **Reduce background noise** off unless you can hear noise: cleaning also changes your voice.\n"
            "5. Create it under a new name, run **Auto-tune**, and keep the better voice.\n"
            "6. Keep pitch at 0 and cleanup off unless your ears prefer otherwise.")


if profiles:
    st.divider()
    st.subheader("🎛️ Tune how a voice sounds")
    st.caption("Your recording was measured once when the voice was built. Every AI version below is scored "
               "against that stored voiceprint. Each voice keeps its own choice.")
    if "tune_next" in ss:  # a voice that was just created
        ss["compare_voice"] = ss.pop("tune_next")
    if ss.get("compare_voice") not in names:
        ss["compare_voice"] = active
    voice_col, line_col = st.columns([1, 3])
    target = voice_col.selectbox("Voice", names, key="compare_voice")
    sentence_default = ("Honestly, I think this sounds a lot like me. The weather looks great today, so let's take a "
                        "short walk." if models.speaks("en") else models.SAMPLES[models.current()["languages"][0]])
    line = line_col.text_input("Sentence", sentence_default, key=f"compare_line_{models.active_key()}")
    original = tts.reference_wav(target)
    facts = tts.voice_facts(target) if original else None
    saved = tts.get_tuning(target)
    if original and facts:
        st.markdown("#### Your voiceprint")
        audio_col, q_col, c_col, b_col, p_col = st.columns([3, 1, 1, 1, 1])
        audio_col.caption("Original recording")
        audio_col.audio(original, format="audio/wav")
        with q_col:
            ui.ring(facts["quality"], "recording", size=90)
        with c_col:
            ui.ring(facts["ceiling"], "best possible", size=90)
        with b_col:
            ui.ring(facts["best"]["score"] if facts.get("best") else None, "your match", size=90)
        pitch = facts["print"].get("pitch_hz")
        kind = similarity.voice_type(pitch)
        p_col.metric("Voice pitch", f"{pitch:.0f} Hz" if pitch else "n/a",
                     {"higher": "higher voice", "middle": "mid-range voice", "lower": "lower voice"}.get(kind),
                     delta_color="off")
        if kind == "higher":
            st.caption("Higher voice detected: matches are scored on a stricter scale, because higher voices sound "
                       "more alike to this measure. Pitch can be corrected by up to ±6 semitones.")
        st.caption("**Best possible** is how one half of your recording scores against the other half, so an AI "
                   "version near it is about as close as this score can tell.")
    else:
        st.caption("The original recording of this voice isn't stored, so no match score is shown.")
    now_col, reset_col = st.columns([5, 1])
    now_col.caption(f"**{target}** now: {describe(saved)}")
    if reset_col.button("↺ Reset", disabled=not tts.is_tuned(target)):
        tts.reset_tuning(target)
        ss.pop("compare", None)
        ss["flash"] = f"'{target}' is back to the default sound."
        st.rerun()
    if original:
        find_closest(target, line)

    st.markdown("#### Play with it")
    groups = [CHECK, STYLE, *effects.VARIATIONS, MIX]
    group = st.segmented_control("What to compare", groups, default=CHECK, key="compare_group",
                                 label_visibility="collapsed") or CHECK
    hints = {CHECK: "Hear the voice as it is saved now and see how close it is.",
             STYLE: "Steady is calm, Expressive is livelier.",
             MIX: "Move the sliders, then preview your own mix."}
    st.caption(hints.get(group, "Hear the same sentence with one setting changed."))
    custom = None
    if group == MIX:
        left, right = st.columns(2)
        custom = {
            **saved,
            "temp": left.slider("Expression", 0.05, 1.5, float(saved["temp"]), 0.05),
            "steps": left.slider("Quality steps (higher is slower)", 1, 8, saved["steps"]),
            "pitch": right.slider("Pitch (lower ← → higher)", -6.0, 6.0, float(saved["pitch"]), 0.5),
            "speed": right.slider("Speed", 0.75, 1.3, float(saved["speed"]), 0.01),
            "clean": effects.CLEAN_LEVELS.index(right.select_slider(
                "Noise cleanup", options=effects.CLEAN_LEVELS, value=effects.CLEAN_LEVELS[saved["clean"]])),
        }
    if st.button("🎚️ Preview" if group == MIX else "🔍 Check match" if group == CHECK else "🎚️ Compare",
                 type="primary"):
        ss.pop("compare", None)
        try:
            with st.spinner("Speaking the sentence…"):
                ss["compare"] = {"voice": target, "group": group,
                                 "items": speak_variations(group, line, target, custom)}
        except AppError as e:
            st.error(f"{e.message}  \n_Category: `{e.category}`_")
    shown = ss.get("compare")
    if shown and shown["group"] == group and shown["voice"] == target:
        top = max((item["match"]["score"] for item in shown["items"] if "match" in item), default=None)
        for i, (column, item) in enumerate(zip(st.columns(len(shown["items"])), shown["items"])):
            with column:
                tile(item, len(shown["items"]) > 1 and item.get("match", {}).get("score") == top, f"use_{i}", target,
                     usable=item["label"] not in ("Current", "AI voice now"))
        stored = tts.voiceprint(target)
        printed = [(item["label"], item["print"]) for item in shown["items"] if "print" in item]
        if stored is not None and printed:
            ui.spectrum_chart(stored, printed[:4])
    st.caption("The match score is an estimate from tone and pitch. It ignores words, speed and how natural the "
               "speech is, so use it to rank versions and trust your ears for the final choice.")
    st.caption("Pitch changes of more than 1.5 sound less like you. With pitch, speed or cleanup on, each sentence "
               "is finished before it plays, so replies start a little later.")
