# PXL Restore · Boom and lav experiments

Can a close lavalier help keep the character of a boom while reducing a fan or a nearby PA? These offline experiments use two synchronous microphone signals and a fixed filter. The synthetic sources let us measure what leaks through and how much the dialogue changes.

## Listen first

**[Download the standalone mixer](https://raw.githubusercontent.com/tomislavrupic/PXL-Restore/main/bench/mixer.html)** or open [mixer.html](mixer.html) from a local checkout. Save the raw HTML and open it in a browser with Web Audio. It contains two synthetic takes and runs offline. No install or network requests.

Press **Play** and switch between **Boom** and **Mix**. **Removed** plays the difference at the current settings. Solo **Ambience**, switch to **+6.4 cm** and listen for syllables from the speaker. Solos play at their original level. The three faders control voice with early reflections, predicted background and estimated late reverb. The bottom of each fader mutes it.

| WAV | 0–4 s | 4–8 s | 8–12 s | 12–16 s | 16–20 s | 20–24 s |
| --- | --- | --- | --- | --- | --- | --- |
| [Boom and lav](audio/PXL-Boom-Lav-AB.wav) | Boom | Mix | Ambience | Ambience after path change | — | — |
| [Venue](audio/PXL-Venue-Test.wav) | Boom | Lav | Processed | Boom | Lav | Processed |

The venue reel starts with one PA and light reflections. At 12 seconds it switches to stereo speakers with stronger reflections. All three versions within each group share the same dialogue RMS. The WAVs are the original 16 kHz, 16-bit mono listening comparisons. The [speech fixtures](fixtures/) are original text spoken by FFmpeg Flite's SLT voice. The fan, room responses and instrumental backing were synthesized for these tests.

## Results

In the [fan test](results/boom.json), the background component in the voice stem fell **20.34 dB** relative to the raw boom. The listening mix keeps some ambience at −15 dB and some late reverb at −6 dB. Delaying just the boom's direct and early speech by three samples added **8.14 dB** of speech leakage to the ambience stem. Voice signal-to-distortion ratio fell from 18.72 to 8.46 dB. This isolates a timing error corresponding to 6.43 cm at 343 m/s. A real head turn also changes level, direction and reflections.

The [venue trials](results/venue.csv) measure the change in speech-to-music ratio during speech against the better raw microphone, which was the lav in every trial. Each cell is the median of eight paired room simulations. Music starts at the same RMS as speech on the boom. The lav starts with about a 9–10 dB advantage.

| PA feed | Light reflections, 0.40 s decay | Strong reflections, 0.96 s decay |
| --- | ---: | ---: |
| One loudspeaker | +16.0 dB | +8.0 dB |
| Same mono feed through two speakers | +8.0 dB | +2.5 dB |
| Stereo pair | +8.1 dB | +2.9 dB |

Two speakers playing the same mono feed were already difficult in this simulation. The results depend on the chosen room responses, geometry, one voice and one synthesized piece of music. They cannot predict suppression on an actual interview. Check the voice distortion column alongside the reduction, and listen for missing consonants.

## Reproduce

From the repository root, using Python 3.12 and the included speech fixtures, run the following commands. FFmpeg with Flite is needed only to regenerate missing voice inputs.

```sh
python3.12 -m venv bench/.venv
source bench/.venv/bin/activate
python -m pip install -r bench/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -B bench/test_bench.py -v
python -B bench/boom_lav.py
python -B bench/venue.py
python -B bench/build_mixer.py
cmp bench/audio/PXL-Boom-Lav-AB.wav bench/output/PXL-Boom-Lav-AB.wav
cmp bench/audio/PXL-Venue-Test.wav bench/output/PXL-Venue-Test.wav
```

The two experiment scripts write to the ignored `bench/output/` directory. The mixer refresh script replaces the embedded PCM in `mixer.html`. The two reference WAVs were matched byte for byte with Python 3.12, NumPy 2.3.5 and SciPy 1.17.0 on Linux. Different speech synthesis versions and floating-point libraries may change samples.

## Try a synchronized interview excerpt locally

Use a short mono pair with matching start, length and sample rate, or a polyphonic WAV with separate microphone channels. Supply the actual time ranges in seconds for one person speaking and for the same background without dialogue. Keep mic positions and gains stable. Start with about 20–30 seconds of speech and several seconds of background. A short fit can identify the delay but still colour the voice.

```sh
# Separate mono files with the first 5 seconds free of dialogue
python bench/preview.py bench/local/boom.wav bench/local/lav.wav \
    --background 0 5 --speech 6 30 --out bench/local/test-01

# Alternate input with boom on channel 3 and lav on channel 5, counted from 1
python bench/preview.py bench/local/take.wav --channels 3 5 \
    --background 0 5 --speech 6 30 --out bench/local/test-02
```

The output is seven aligned mono float32 WAVs at **16 kHz for audition only**. All files share one safety trim. The microphone references are `boom` and `lav`. The three estimates `voice + ambience + late` sum to the boom. The default `mix + removed` also sums to the boom. Recombination checks arithmetic and timing. It cannot certify isolated stems. Compare voice quality against the cleaner microphone at matched dialogue level.

The preview refuses to overwrite an existing output directory. It does not preserve BWF timecode, compensate independent clock drift or track a moving speaker. Keep full-resolution originals and production outputs private.

## How the filter works

1. Estimate the two-channel background covariance from a speech-free interval. Fit the relative acoustic response from lav to boom on a separate speech mixture.
2. Subtract the filtered lav from the boom to suppress the shared voice in a reference signal. Use the background statistics to estimate which part of that reference predicts noise at the boom.
3. Derive a late response from the estimated impulse, with a transition roughly 29–37 ms after the peak. Apply it to the noise-corrected lav. The rest of the boom becomes voice plus early reflections.
4. Freeze these filters for the held-out phrase. Use isolated synthetic sources only for generating mixtures, measuring leakage, scoring, and matching comparison levels. The venue experiment subtracts only the predicted background and keeps the late speech tail.

The implementation is a two-channel, offline transfer-function cancellation experiment. Its late estimate uses a windowed impulse response. Adaptive speaker tracking, per-speaker separation, extra microphone selection and learned dereverberation remain research ideas.

Further reading includes [dual-mic leakage suppression](https://www.mdpi.com/2076-3417/11/6/2816) and [joint dereverberation and denoising](https://www.isca-archive.org/interspeech_2019/nakatani19_interspeech.html).
