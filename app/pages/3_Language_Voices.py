"""Language voices: choose which voice speaks each language, and tune any voice that is not tuned yet."""
import streamlit as st

import models
import tts
import ui
from errors import AppError

ui.setup_page("Language Voices", "🌐")
ui.hero("🌐 Language voices", "Choose who speaks each language. Voices tune themselves for every language.")

ss = st.session_state
if "flash" in ss:
    st.success(ss.pop("flash"))

manage = ui.voice_admin()
spoken = models.current()["languages"]
names = [p["name"] for p in tts.list_profiles()]

if not names:
    ui.empty_state("🎤", "No voices yet", "Create a voice on the Voice Setup page. It is tuned for every language "
                                        "automatically.")
    st.stop()

results = {name: tts.language_results(name) for name in names}
defaults = tts.language_defaults()


def short(code: str) -> str:
    return models.LANGUAGE_NAMES[code].split(" (")[0]


def missing(name: str) -> list[str]:
    """Languages of the active model that this voice has not been tuned for yet."""
    return [c for c in spoken if c not in results[name]]


def run_tuning(jobs: list[tuple[str, list[str] | None]]) -> None:
    """Tune each (voice, languages) with one progress bar, keep going if a voice can't be tuned, then refresh."""
    bar = st.progress(0.0, text="Starting…")
    problems, finished = [], 0
    for i, (name, langs) in enumerate(jobs):
        try:
            tts.tune_languages(name, langs, on_progress=lambda d, t, label, i=i, name=name: bar.progress(
                min((i + d / t) / len(jobs), 1.0), text=f"{name}: tuning for {label}…"))
            finished += 1
        except AppError as e:
            problems.append(f"{name}: {e.message}")
    if problems:
        st.error("  \n".join(problems))
    if finished:
        ss["flash"] = f"Tuned {finished} voice{'s' * (finished != 1)}." + (f" {len(problems)} could not be tuned." * bool(problems))
        if not problems:
            st.rerun()


# ---------------------------------------------------------------- who speaks which language
st.subheader("Who speaks which language")
st.caption("Each language starts with the voice that tuned best for it. Pick a different voice for any language; your "
           "choice is never replaced. It speaks that language when **Best voice for each language** is on in the "
           "Assistant. Switch that off to always use the voice you pick there.")
for code in spoken:
    tuned = [n for n in names if code in results[n]]
    current = defaults.get(code)
    label, pick_col = st.columns([2, 3], vertical_alignment="center")
    label.markdown(f"**{models.LANGUAGE_NAMES[code]}**")
    if not tuned:
        pick_col.caption("No voice tuned for this language yet.")
        continue
    if not manage:
        pick_col.caption(current or "Uses the Assistant's voice")
        continue
    options = ["(Assistant's voice)", *tuned]
    pick = pick_col.selectbox(short(code), options, key=f"default_{code}", label_visibility="collapsed",
                              index=options.index(current) if current in options else 0)
    if pick != (current if current in options else options[0]):
        tts.set_language_default(code, None if pick == options[0] else pick)
        ss["flash"] = (f"{short(code)} now uses {pick}." if pick != options[0]
                       else f"{short(code)} uses the Assistant's voice.")
        st.rerun()

# ---------------------------------------------------------------- tune voices from here
needs = [n for n in names if missing(n)]
st.subheader("Tune voices")
st.caption("A voice is tuned for every language automatically when you create it. A voice made earlier, or one not "
           "tuned for this model's languages yet, can be tuned here. It takes a few minutes per voice.")
if manage and len(needs) > 1 and st.button(f"✨ Tune all {len(needs)} voices that need it", type="primary"):
    run_tuning([(n, missing(n)) for n in needs])
for n in names:
    todo = missing(n)
    row_name, row_state, row_action = st.columns([2, 4, 2], vertical_alignment="center")
    row_name.markdown(f"**{n}**")
    if len(todo) == len(spoken):
        row_state.caption("⚠️ Not tuned yet")
    elif todo:
        row_state.caption(f"⚠️ Missing: {', '.join(short(c) for c in todo)}")
    else:
        row_state.caption(f"✅ Tuned for all {len(spoken)} languages")
    if manage and row_action.button("✨ Tune" if todo else "🔁 Re-tune all", key=f"tune_{n}", use_container_width=True,
                                    type="primary" if todo else "secondary"):
        run_tuning([(n, todo or None)])
