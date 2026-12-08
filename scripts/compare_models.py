"""Compare the voice models on your own voice: load time, speed, memory and how close each sounds to your recording.

Run this in Codespaces (it downloads each model the first time, a few hundred MB each):

    uv run python scripts/compare_models.py --voice default
    uv run python scripts/compare_models.py --voice default --models english multilingual --out compare-out

It writes one WAV per model and language into --out so you can listen. The match score is the app's estimate
(tone and pitch against your recording); it was calibrated on English, so for Hindi use it as a rough guide and trust
your ears. Nothing is uploaded.
"""
import argparse
import pathlib
import resource
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "app"))

import models  # noqa: E402
import similarity  # noqa: E402
import tts  # noqa: E402
from errors import AppError  # noqa: E402


def peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", default=None, help="voice profile name (default: the active voice)")
    ap.add_argument("--models", nargs="*", default=list(models.MODELS), choices=list(models.MODELS))
    ap.add_argument("--out", default="compare-out")
    args = ap.parse_args()
    voice = args.voice or tts.active_profile()
    if not voice or not tts.profile_exists(voice):
        sys.exit("No voice found. Create one on the Voice Setup page first.")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    original = tts.voiceprint(voice)
    original_key = models.active_key()
    rows = []
    try:
        for key in args.models:
            info = models.MODELS[key]
            print(f"\n== {info['label']}")
            try:
                t = time.perf_counter()
                tts.switch_model(key)
                load_s = time.perf_counter() - t
                with tts._lock:  # encoding the recording for this model counts as part of getting ready
                    t = time.perf_counter()
                    tts._load_state(voice)
                    ready_s = time.perf_counter() - t
            except AppError as e:
                print(f"   skipped: {e.message}")
                rows.append((key, "failed to load", "", "", "", ""))
                continue
            for lang in info["languages"][:2] + (["mixed"] if "hi" in info["languages"] and "en" in info["languages"] else []):
                text = models.SAMPLES[lang]
                t = time.perf_counter()
                wav, secs = tts.synthesize(text, profile=voice)
                took = time.perf_counter() - t
                path = out / f"{key}-{lang}.wav"
                path.write_bytes(wav)
                try:
                    match = similarity.compare(original, similarity.profile(wav))["score"] if original else "n/a"
                except AppError:
                    match = "n/a"
                rows.append((key, lang, f"{load_s:.1f}s + {ready_s:.1f}s", f"{took / secs:.2f}", f"{peak_mb():.0f} MB", match))
                print(f"   {lang:6s} {secs:4.1f}s audio, RTF {took / secs:.2f}, match {match} -> {path}")
    finally:
        try:
            tts.switch_model(original_key)  # leave the app on the model it was using
        except AppError:
            pass
    print("\n| model | language | load + prepare | RTF (lower is faster) | peak memory | match |\n|---|---|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")


if __name__ == "__main__":
    main()
