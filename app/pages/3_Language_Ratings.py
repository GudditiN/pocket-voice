"""Language ratings: how well each voice (person) speaks each language, and which voice is the default for it."""
import streamlit as st

import models
import tts
import ui
from errors import AppError

ui.setup_page("Language Ratings", "🌐")
ui.hero("🌐 Language ratings", "See how well each voice speaks each language, and choose who speaks which language.")

ss = st.session_state
if "flash" in ss:
    st.success(ss.pop("flash"))

manage = ui.voice_admin()
spoken = models.current()["languages"]
names = [p["name"] for p in tts.list_profiles()]
st.caption(f"Ratings are for the **{models.current()['label']}** model. Each is 0-100: how much the AI voice sounds like "
           "the original recording, and how clean it is (no clicks or breaks). The README explains how it is measured.")

if not names:
    ui.empty_state("🎤", "No voices yet", "Create a voice on the Voice Setup page. It is rated for every language "
                                        "automatically.")
    st.stop()

results = {name: tts.language_results(name) for name in names}
defaults = tts.language_defaults()


def rating(name: str, code: str):
    found = results[name].get(code)
    return found["rating"] if found else None


def short(code: str) -> str:
    return models.LANGUAGE_NAMES[code].split(" (")[0]


def best_voice(code: str):
    rated = [(rating(n, code), n) for n in names if rating(n, code) is not None]
    return max(rated)[1] if rated else None


# ---------------------------------------------------------------- the grid
st.subheader("Everyone, every language")
grid = [{"Voice": f"{n}{' ⭐' if n == tts.active_profile() else ''}", **{short(c): rating(n, c) for c in spoken}}
        for n in names]
st.dataframe(grid, hide_index=True, use_container_width=True, column_config={
    short(c): st.column_config.ProgressColumn(short(c), min_value=0, max_value=100, format="%d") for c in spoken})

# ---------------------------------------------------------------- tune voices from here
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


needs = [n for n in names if missing(n)]
st.subheader("Tune voices")
st.caption("A voice is tuned for every language automatically when you create it. A voice made earlier, or one that "
           "has not been tuned for this model's languages yet, can be tuned here. It takes a few minutes per voice.")
if manage and len(needs) > 1 and st.button(f"✨ Tune all {len(needs)} voices that need it", type="primary"):
    run_tuning([(n, missing(n)) for n in needs])
for n in names:
    done, todo = len(results[n]), missing(n)
    mean = round(sum(r["rating"] for r in results[n].values()) / done) if done else None
    row_name, row_state, row_action = st.columns([2, 4, 2], vertical_alignment="center")
    row_name.markdown(f"**{n}**")
    if not done:
        row_state.caption("⚠️ Not tuned for any language yet")
    elif todo:
        row_state.caption(f"⚠️ Tuned for {done} of {len(spoken)} languages · average {mean} · "
                          f"missing: {', '.join(short(c) for c in todo)}")
    else:
        row_state.caption(f"✅ Tuned for all {len(spoken)} languages · average {mean}")
    if manage and row_action.button("✨ Tune" if todo else "🔁 Re-tune all", key=f"tune_{n}", use_container_width=True,
                                    type="primary" if todo else "secondary"):
        run_tuning([(n, todo or None)])

# ---------------------------------------------------------------- who speaks which language
st.subheader("Who speaks which language")
st.caption("The voice you choose here speaks that language whenever **Best voice for each language** is on in the "
           "Assistant. Languages without a choice use the voice picked on the Assistant page.")

if manage and any(best_voice(c) for c in spoken):
    if st.button("⚡ Use the best-rated voice for every language"):
        for c in spoken:
            if best_voice(c):
                tts.set_language_default(c, best_voice(c))
        ss["flash"] = "Each language now uses its best-rated voice."
        st.rerun()

for code in spoken:
    rated = sorted((n for n in names if rating(n, code) is not None), key=lambda n: -rating(n, code))
    current = defaults.get(code)
    with st.container(border=True):
        left, mid, right = st.columns([2, 3, 2], vertical_alignment="center")
        left.markdown(f"**{models.LANGUAGE_NAMES[code]}**")
        if current:
            score = rating(current, code)
            left.caption(f"Now: {current}" + (f" · {score} ({tts.rating_label(score)})" if score is not None else ""))
        else:
            left.caption("No default · uses the Assistant's voice")
        if not rated:
            mid.caption("No voice rated for this language yet.")
            continue
        best = rated[0]
        mid.caption(f"Best: **{best}** · {rating(best, code)} ({tts.rating_label(rating(best, code))})")
        if rating(best, code) < 50:
            mid.warning("Every voice is weak here. Try a new recording.")
        if not manage:
            continue
        pick = right.selectbox("Default voice", ["(none)", *rated], key=f"default_{code}", label_visibility="collapsed",
                               index=(rated.index(current) + 1) if current in rated else 0,
                               format_func=lambda n, code=code: n if n == "(none)" else f"{n} · {rating(n, code)}")
        if pick != (current if current in rated else "(none)"):
            tts.set_language_default(code, None if pick == "(none)" else pick)
            ss["flash"] = (f"{short(code)} now uses {pick}." if pick != "(none)"
                           else f"{short(code)} no longer has a default voice.")
            st.rerun()

# ---------------------------------------------------------------- listen
st.subheader("Listen")
c1, c2, c3 = st.columns([2, 2, 3], vertical_alignment="bottom")
who = c1.selectbox("Voice", names, key="listen_voice")
lang = c2.selectbox("Language", spoken, format_func=short, key="listen_language")
if c3.button("▶ Speak the sample", key="listen_go"):
    try:
        with st.spinner("Speaking…"):
            out, _ = tts.synthesize(models.SAMPLES[lang], profile=who)
        st.audio(out, format="audio/wav", autoplay=True)
        found = results[who].get(lang)
        if found:
            st.caption(f"Rated {found['rating']} ({tts.rating_label(found['rating'])}) · likeness {found['match']} · "
                       f"clean {found['clean']}" + (f" · found: {', '.join(found['issues'])}" if found["issues"] else ""))
    except AppError as e:
        st.error(f"{e.message}  \n_Category: `{e.category}`_")
