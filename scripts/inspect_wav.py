"""Print a text report about the noise and faults in a WAV file, to paste into a chat or bug report.

    uv run python scripts/inspect_wav.py generated.wav [original_recording.wav]

Only numbers about the sound are printed. No audio leaves the machine.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from audio import _mono_samples  # noqa: E402


def db(x: float) -> float:
    return 20 * np.log10(max(float(x), 1e-6))


def report(path: str) -> None:
    x, rate = _mono_samples(Path(path).read_bytes())
    x = x.astype(np.float64)
    seconds = x.size / rate
    size = int(rate * 0.02)
    frames = x[: x.size // size * size].reshape(-1, size)
    rms = np.sqrt((frames**2).mean(axis=1))
    speech, floor = np.percentile(rms, 90), np.percentile(rms, 10)
    voiced = rms > max(floor * 3, speech * 0.1)

    print(f"== {Path(path).name}")
    print(f"length {seconds:.2f}s | sample rate {rate} Hz | samples {x.size}")
    print(f"peak {db(np.abs(x).max()):.1f} dBFS | average level {db(np.sqrt((x**2).mean())):.1f} dBFS | "
          f"DC offset {x.mean():+.5f}")
    print(f"speech level {db(speech):.1f} dBFS | noise floor (quietest 10% of 20 ms frames) {db(floor):.1f} dBFS | "
          f"signal-to-noise {db(speech) - db(floor):.1f} dB  (above 30 dB is clean, below 20 dB is noisy)")
    print(f"clipped samples {100 * np.mean(np.abs(x) >= 0.999):.3f}%")

    # clicks: a sample far off the smooth line through its neighbours
    bend = np.abs(x[2:] - 2 * x[1:-1] + x[:-2])
    limit = max(0.12, 10 * np.percentile(bend, 99.5))
    hits = np.flatnonzero(bend > limit)
    spots = hits[np.diff(hits, prepend=-10**9) > size]
    print(f"clicks {spots.size}" + (f" at {', '.join(f'{p / rate:.2f}s' for p in spots[:12])}" if spots.size else ""))

    # dead gaps shorter than a natural pause, between speech: a break inside a word
    dead, gaps, i = rms < 0.0015, [], 0
    while i < rms.size:
        if dead[i]:
            j = i
            while j < rms.size and dead[j]:
                j += 1
            if 0 < i and j < rms.size and voiced[max(0, i - 3):i].any() and voiced[j:j + 3].any() and (j - i) * 0.02 <= 0.12:
                gaps.append(i * 0.02)
            i = j
        else:
            i += 1
    print(f"breaks inside speech {len(gaps)}" + (f" at {', '.join(f'{g:.2f}s' for g in gaps[:12])}" if gaps else ""))

    # where the noise lives: share of energy per band, measured in the quiet frames only
    quiet = frames[~voiced] if (~voiced).any() else frames
    power = (np.abs(np.fft.rfft(quiet * np.hanning(size), axis=1)) ** 2).mean(axis=0)
    freqs = np.fft.rfftfreq(size, 1 / rate)
    total = power.sum() or 1.0
    bands = [("rumble <80 Hz", 0, 80), ("hum 80-300 Hz", 80, 300), ("low 300-1k", 300, 1000), ("mid 1-4k", 1000, 4000),
             ("hiss 4-8k", 4000, 8000), ("air >8k", 8000, rate / 2 + 1)]
    print("noise in the quiet parts, share of energy: " + " | ".join(
        f"{name} {100 * power[(freqs >= lo) & (freqs < hi)].sum() / total:.0f}%" for name, lo, hi in bands))
    mains = [f for f in (50, 60, 100, 120) if power[np.argmin(np.abs(freqs - f))] > 8 * np.median(power)]
    print(f"mains hum peaks at {mains} Hz" if mains else "no mains hum peaks")

    # noise level over time, to see whether it comes and goes (for example at sentence joins)
    step = max(1, int(round(0.5 / 0.02)))
    line = " ".join(f"{db(rms[k:k + step].min()):.0f}" for k in range(0, rms.size, step))
    print(f"quietest level in every half second (dBFS): {line}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for file in sys.argv[1:]:
        report(file)
        print()
