# Spatial audio experiments

These are standalone adaptations of the V01–V04 research algorithms. They take arrays in memory. All calibration data and pitch guides come from the caller. The examples use generated test signals and require only NumPy and SciPy.

Run from the repository root with Python 3.

```sh
python3 -m pip install numpy scipy
python3 -B research/spatial/test_spatial.py -v
```

## Input contract

Supply synchronized 48 kHz floating-point audio with one microphone per row and samples along the last axis. Scale PCM to approximately ±1 before processing. Use short blocks with handles and a stable speaker position. Inspect polarity, clipping, channel availability and gain before choosing a reference. None of these functions manages timecode, output headroom or file I/O.

## Compare the microphones

- **V01** — Pass a dominant speech segment to `pair.delay`. Positive lag means the auxiliary mic trails the reference. A negative signed peak suggests a polarity check. `aligned_sum` takes the measured delay and a signed auxiliary gain. Ambiguous peaks and changing geometry require a fresh measurement.
- **V01** — For `pair.compare`, put the close mic first and the quieter auxiliary second. Use separate two-channel excerpts for speech, noise training and noise validation. Leave the scored excerpt untouched. The adaptive pass blocks predicted speech on the auxiliary, fits a four-frame normalized LMS predictor, and backs off in bins where validation fails. The alternative uses a diagonally loaded MVDR beamformer. Both return mono candidates. Compare each difference against the reference before adding any monitor gain.
- **V02** — `pair.rumble` estimates shared low-frequency energy from two lavs and an optional third boom. It subtracts a resampled correction from the first lav. Compare against a plain high-pass filter. Check the lowest notes of the speaking voice.
- **V03** — `partials.estimate` accepts two flanking target cells, aligned donor triples and a sample-rate pitch curve derived independently from a donor. It returns complex harmonic coefficients for interpolation and donor-assisted prediction. Evaluate on stable voiced cells only. The donor transfer becomes less influential when the flanks disagree. Pitch detection and audio resynthesis are separate steps.
- **V04** — `room.room` takes the boom first, then both lavs, a list of half-open pause intervals in samples and an optional mono speech guide. It suppresses coherent speech in the boom using local complex projection and limits the residual against the measured background. Solo the residual and check for words. `room.stereo` decorrelates this residual through all-pass filters. Width changes the side signal while the mono sum stays constant.

The synthetic tests check the implementation on controlled inputs. Real movement, competing voices and irregular reflections can invalidate calibration. Fade back to the reference when words leak into the removed signal.
