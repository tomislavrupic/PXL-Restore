"""Reproduce the two-microphone venue comparison with a synthetic interview.

Run with Python, NumPy, SciPy and the speech fixtures from boom_lav.py.
The processor receives two mixtures plus a music-only interval. The known
sources are used separately for simulation, scoring and dialogue-level matching.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.io import wavfile

if __package__:
    from . import boom_lav as dsp
else:
    import boom_lav as dsp


HERE = Path(__file__).resolve().parent
FS = dsp.fs
EVAL = slice(44 * FS, 48 * FS)
TRIALS = 8
# Feed, late reflection scale, decay time (seconds).
CONDITIONS = (
    ("single", 0.12, 0.40),
    ("dual_mono", 0.44, 0.96),
    ("stereo", 0.44, 0.96),
    ("single", 0.44, 0.96),
    ("stereo", 0.12, 0.40),
    ("dual_mono", 0.12, 0.40),
)


def make_song(seconds):
    """Synthesize the original 117 BPM test groove with independent stereo parts."""
    rng = np.random.default_rng(907)
    song = np.zeros((2, round(FS * seconds)))

    def add(onset, signal, pan=0):
        start = int(onset * FS)
        if start >= song.shape[1]:
            return
        n = min(len(signal), song.shape[1] - start)
        gains = np.array([[np.sqrt(1 - pan)], [np.sqrt(1 + pan)]])
        song[:, start:start + n] += gains * signal[:n]

    def times(duration):
        return np.arange(int(duration * FS)) / FS

    def pitch(key):
        return 440 * 2 ** ((key - 69) / 12)

    tau = np.pi * 2
    roots = [38, 34, 41, 33, 38, 43, 34, 36]
    parts = [
        [57, 60, 64, 65], [57, 60, 62, 65], [55, 60, 64, 69], [55, 58, 61, 64],
        [57, 62, 64, 65], [53, 57, 58, 62], [53, 57, 60, 62], [55, 58, 62, 65],
    ]
    notes = [76, 74, 69, 72, 76, 77, 69, 67, 65, 69, 74, 77, 81, 76, 74, 72]
    beat = 60 / 117
    for bar in range(int(seconds / (4 * beat)) + 1):
        start = bar * 4 * beat
        chord = parts[bar % 8]

        for j in [0, 1.5, 2, 3.25]:
            t = times(0.41)
            kick = np.sin(tau * (49 * t + 2.6 * (1 - np.exp(-53 * t)))) * np.exp(-13 * t)
            kick += 0.18 * rng.normal(size=len(t)) * np.exp(-230 * t)
            add(start + j * beat, 1.07 * kick)

        for j in [1, 3]:
            t = times(0.33)
            snare = dsp.bp(rng.normal(size=len(t)), 950, 6950) * np.exp(-18 * t)
            snare += 0.46 * np.sin(tau * 193 * t) * np.exp(-32 * t)
            add(start + (j + 0.013) * beat, 0.36 * snare)

        for j in range(8):
            t = times(0.162)
            hat = dsp.bp(rng.normal(size=len(t)), 4500, 7600) * np.exp((-25 if j % 2 else -59) * t)
            add(start + beat * (j / 2 + 0.011 * (j % 2)), 0.24 * hat, -0.65 if j % 2 else 0.65)

        bass = [(0, 0.72, 0), (0.75, 0.42, 12), (1.5, 0.4, 7),
                (2, 0.77, 0), (2.9, 0.26, 7), (3.5, 0.45, 12)]
        for j, duration, offset in bass:
            f = pitch(roots[bar % 8] + offset)
            t = times(beat * duration)
            env = (1 - np.exp(-245 * t)) * np.exp(-3.7 * t) * np.clip((t[-1] - t) * 29, 0, 1)
            y = sum(np.sin(tau * f * h * t) / h * np.exp(-2 * (h - 1) * t) for h in range(1, 8))
            add(start + j * beat, 0.49 * env * y)

        for j in [0.48, 1.93, 2.52, 3.54]:
            t = times(0.58)
            env = (1 - np.exp(-180 * t)) * np.exp(-8 * t)
            keys = sum(
                np.sin(tau * pitch(k) * t + 1.15 * np.exp(-13 * t) * np.sin(tau * pitch(k) * 2 * t))
                for k in chord
            )
            add(start + j * beat, 0.177 * env * keys, -0.88)

        for j, k in enumerate([0, 2, 3, 5, 6, 7]):
            f = pitch(notes[(6 * bar + j) % 16])
            t = times(0.41)
            phase = tau * t * f
            lead = np.sin(phase + 0.04 * np.sin(29 * t) + 0.65 * np.sin(2 * phase) * np.exp(-11 * t))
            lead += 0.22 * np.sin(phase * 1.996)
            add(start + k * 0.5 * beat, 0.26 * lead * (1 - np.exp(-255 * t)) * np.exp(-7 * t), 0.92)

    for i, channel in enumerate(song):
        song[i] = np.tanh(1.05 * channel)
    return song / dsp.rms(song)


def pa_impulse(delay, scale, decay, rng, tilt):
    """Fixed PA-to-microphone path with five discrete reflections and a diffuse tail."""
    t = np.arange(int(FS * 0.45)) / FS
    h = dsp.bp(rng.normal(size=len(t)), 100, 6200) * np.exp(-6.91 * t / decay)
    h[:delay + 160] = 0
    h = h / np.linalg.norm(h) * scale
    h[delay] = 1 - tilt
    h[delay + 1] = tilt
    for _ in range(5):
        h[delay + rng.integers(30, 750)] += scale * rng.uniform(-0.45, 0.45)
    return h


def speech(s):
    """Voice contribution at each microphone, including the original room response."""
    return np.array([
        dsp.filt(s, dsp.be) + dsp.filt(s, dsp.br),
        dsp.filt(s, dsp.le) + dsp.filt(s, dsp.lr),
    ])


def trial(seed, feed, scale, decay, song, calibration, voice, active):
    """Fit on disjoint intervals, then evaluate the same frozen filter on each source."""
    def measure(x):
        return dsp.rms(x[active])

    def ratio_db(x, y):
        return dsp.db(measure(x) / measure(y))

    rng = np.random.default_rng(seed)
    offsets = (rng.integers(10, 31), rng.integers(-23, 3))
    # Generate both paths even for one PA to keep the noise realizations paired.
    taps = [
        [
            pa_impulse(64 + i * 90 + offset * ch, scale, decay, rng, 0.08 + 0.14 * ch)
            for ch in range(2)
        ]
        for i, offset in enumerate(offsets)
    ]
    if feed == "single":
        feeds = [song.mean(axis=0)]
    elif feed == "dual_mono":
        feeds = [song.mean(axis=0)] * 2
    else:
        feeds = song
    pa = np.stack([
        sum(dsp.filt(line, taps[i][ch]) for i, line in enumerate(feeds)) * gain
        for ch, gain in enumerate((1, 0.38))
    ])
    # Set 0 dB speech-to-music ratio on the boom during active speech.
    pa *= measure(voice[0]) / measure(pa[0, EVAL])
    noise = np.stack([
        dsp.unit(dsp.bp(rng.normal(size=song.shape[1]), 140, 5200)) * a
        for a in [0.044, 0.03]
    ])
    background = pa + noise
    coeff = dsp.learn(
        calibration + background[:, FS:FS + calibration.shape[1]],
        background[:, 34 * FS:43 * FS],
    )

    def process(x):
        # Remove the estimated ambience only. Retain the estimated late voice tail.
        return x[0] - dsp.apply(x, coeff)[1]

    music, hiss = pa[:, EVAL], noise[:, EVAL]
    processed_voice, processed_music = process(voice), process(music)
    boom = voice[0] + music[0] + hiss[0]
    mix = process(voice + music + hiss)
    np.testing.assert_allclose(mix, processed_voice + processed_music + process(hiss),
                               rtol=0, atol=1e-10)

    b = ratio_db(voice[0], music[0])
    l = ratio_db(voice[1], music[1])
    out = ratio_db(processed_voice, processed_music)
    gain = measure(voice[0]) / measure(processed_voice)
    gain_lav = measure(voice[0]) / measure(voice[1])
    speech_sdr = ratio_db(voice[0], processed_voice * gain - voice[0])
    row = {
        "feed": feed,
        "reflection_scale": scale,
        "decay_seconds": decay,
        "seed": seed,
        "boom_speech_to_music_db": b,
        "lav_speech_to_music_db": l,
        "output_speech_to_music_db": out,
        "improvement_over_better_mic_db": out - max(l, b),
        "voice_sdr_vs_boom_after_level_match_db": speech_sdr,
        "output_dialogue_match_gain_db": dsp.db(gain),
    }
    clips = np.stack([boom, gain_lav * (voice[1] + music[1] + hiss[1]), mix * gain])
    return row, clips


def write_comparison(path, examples):
    """Alternate boom, lav and processed for each setup. Use one global peak scale."""
    clips = np.concatenate(examples)
    t = np.arange(4 * FS) / FS
    fade = np.sin(np.clip(np.minimum(t / 0.04, (3.86 - t) / 0.10), 0, 1) * np.pi / 2) ** 2
    clips *= fade
    if not np.all(np.isfinite(clips)) or np.max(abs(clips)) == 0:
        raise ValueError("Invalid comparison signal")
    clips *= 0.84 / np.max(abs(clips))
    out = np.rint(clips.ravel() * 32767).astype("<i2")
    wavfile.write(path, FS, out)
    rate, y = wavfile.read(path)
    if rate != FS or len(y) != 24 * FS or not np.array_equal(out, y):
        raise ValueError("Comparison WAV did not round-trip")


def main():
    dsp.ensure_fixtures()
    calibration = speech(dsp.read(HERE / "fixtures" / "learn.wav"))
    sample = dsp.read(HERE / "fixtures" / "sample.wav")
    if FS + calibration.shape[1] > 34 * FS:
        raise ValueError("Calibration would overlap the music-only interval")
    voice = speech(np.pad(sample, (4800, 4 * FS - len(sample) - 4800)))
    # Gate on clean boom voice in non-overlapping 20 ms frames, for scoring only.
    active = np.repeat(np.sqrt(np.mean(voice[0].reshape(-1, 320) ** 2, axis=1)) > 0.065, 320)
    song = make_song(50)
    output = HERE / "output"
    output.mkdir(exist_ok=True)
    examples, rows = [], []
    for feed, scale, decay in CONDITIONS:
        improvements = []
        for i in range(TRIALS):
            row, clips = trial(740 + i, feed, scale, decay, song, calibration, voice, active)
            rows.append(row)
            improvements.append(row["improvement_over_better_mic_db"])
            if i == 0 and ((feed, scale) == ("single", 0.12) or (feed, scale) == ("stereo", 0.44)):
                examples.append(clips)
        print(f"{feed:10s}  decay {decay:.2f} s  median improvement {np.median(improvements):.1f} dB")

    with (output / "venue.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_comparison(output / "PXL-Venue-Test.wav", examples)


if __name__ == "__main__":
    main()
