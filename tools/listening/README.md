# Offline listening tools

Build a private HTML player with Python 3.10+, NumPy and SciPy. Run from this directory. Each input must be an aligned 48 kHz stereo WAV in 16- or 24-bit integer PCM. Use a new output path outside the repository. Each generated page contains your audio.

```sh
python3 build.py listen "$HOME/comparison.html" --scene reference.wav first.wav second.wav
python3 build.py faders "$HOME/mixer.html" --scene dialogue.wav ambience.wav early.wav late.wav
```

Open the output in a local browser. Each scene uses 12 seconds, starting at frame zero. Add `--start-frame 48000` to skip one second on every input. Repeat `--scene` up to three times in total. Keep the input order for reference. The page omits filenames and WAV metadata.

- **Listen** matches gated loudness across each trio, with a target of −20 LUFS or lower for sample headroom. It shuffles the tracks on load. Pick a version or tie, then reveal each input's position in the original order. Reloading resets choices.
- **Faders** expects dialogue, stereo ambience, modeled early reflections and modeled late reverberation, in that order. Natural plays the first two. Depth plays all four. Distance changes the relative gains and Width scales the stereo difference. The builder keeps the relative balance while reserving headroom for the controls.

These are looped PCM16 monitoring copies with short edge fades. Use the original high-resolution files for editing.
