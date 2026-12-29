# Boom-guided dialogue experiments

Run these commands from this directory. Use Python 3.12 with NumPy, SciPy and SoundFile.

```bash
python3 -m pip install -r ../../requirements.txt
python3 -m unittest -v test_boom
python3 restore.py input.wav mix.wav --channels 1 2 3 --layers layers
```

Supply a synchronized 48 kHz polyWAV. Select channels in **boom, lav A, lav B** order or use two positions for lavs alone. Use one-based file indices or unique labels. Run `python ../../start.py input.wav --list-tracks` to inspect the map. Omitting `--channels` keeps the legacy order for two- or three-channel files. See the [MixPre guide](../../docs/mixpre.md). A two-channel input means **two separate lavs** and produces V06 only. Use signed PCM or normalized floating point. Each recording must contain at least 250 ms. Match mic gains and correct wireless offset or drift before processing. Start with a short excerpt. The script keeps the source and several working arrays in memory.

The main output is the last available pass. Use fresh output names. Each optional layer is a complete alternative stereo mix for A/B listening. Play one at a time.

| Mix | How it works |
| --- | --- |
| V06 | Follow the foreground lav across frequency bands. Preserve a quiet difference signal from the two lavs where direct sound is weak. |
| V07 | Compare boom and lav coherence against a moving noise floor. Correct the centre of V06 while protecting brief consonants. |
| H08 | Estimate the dominant pitch from whitened autocorrelation. Reduce energy between partials on confident voiced frames. |
| V08 | Add a smooth, per-lav timbre adjustment guided by the boom. Retain the centre phase and cap the tonal gain at ±4 dB per bin. |

Calibration uses weighted cross-correlation with a ±620-sample search and polarity compensation on selected 100 ms frames. It fits a separate spectral curve per lav. Fewer than four qualifying frames leaves that curve flat. Local coherent detail can still contribute. The boom guides the estimate and stays out of the direct mix. Digital boom mutes fade the later corrections back to V06.

Use `--stage 6` or `--stage 7` to stop early. Use `--premix base.wav` to supply a frame-aligned stereo V06 substitute. The script checks length only for alignment. The default V06 uses smoothed levels. Install scikit-learn and pass `--predict` for the experimental paired-lav regressor fitted to this recording.

All outputs share one peak trim if necessary. They preserve frame count and the BWF sample clock when available. When available, derived iXML retains timecode rate and DF/NDF. Output names replace original labels and production notes are omitted. The centre corrections leave the quantized stereo difference unchanged. Check sync, mono and changes of speaker before editing.

These are generalized versions of the experiments. Automatic calibration and detection of boom mutes replace the original hand-selected regions. A dominant singer can fool the pitch tracker. Overlapping speech and hard-panned recordings can confuse lav selection. The tests cover signal integrity on synthetic inputs. Audition real recordings separately.
