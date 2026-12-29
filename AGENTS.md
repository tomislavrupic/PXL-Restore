# PXL Restore · Codex handoff

The goal is intelligible documentary dialogue with the speaker's natural tone. Preserve the boom's character when it is usable. Use the lavs for detail and continuity through boom dropouts. Treat any reduction of venue music under speech as an experiment.

## First session on the Mac

1. Read [the MixPre workflow](docs/mixpre.md) and [listening notes](docs/research.md). Check `git status` before editing. Work from the current checkout and keep existing local changes.
2. Use Python 3.12 and the root requirements. Run `sh tests/run.sh`. The two optional model tests need separate local fixtures. Browser tests are in `tests/browser_smoke.py`.
3. Inspect the chosen recording with `python start.py "$TAKE" --list-tracks`. Use the one-based **file positions**. Recorder input numbers can be sparse and mic labels can repeat. The two three-channel field recordings checked during development put recorder inputs 3, 5, 6 in file slots 1, 2, 3. The lav labels are identical. Inspect each new take before assigning roles.
4. For a changing speaker or a partially muted boom, begin with `--trio 1 2 3` if those roles match. For an inactive boom, try `--lavs 2 3`. Use the calibrated `--pair` path on a stable passage with an active boom and one speaker. Listen to the boom, both lavs and the removed signal before deciding which pass helps.

## Code map

- `start.py` opens the local mixer and dispatches the selected render. `mixpre.py` handles file order, BWF sample clock and iXML speed. `session.py` serves aligned packets on loopback.
- `bench/boom_lav.py` contains the fixed transfer estimator. Its default 16 kHz rate keeps the original synthetic trials reproducible. `bench/preview.py` explicitly uses 48 kHz. Keep all input, filtering and export at native rate for real takes.
- `research/boom/restore.py` runs the two-lav automix and optional boom-guided layers. It still holds multiple arrays for a full take. The separate pair renderer uses guarded blocks.
- `dist/index.html` sets fader and monitor weights. `dist/engine09.js` decodes the five input lanes. Keep the pair layout separate from the legacy V09 packets. Solo, reference and mono monitoring must stay out of exports.

## What has been checked

At the 48 kHz handoff on Linux, 44 automated checks passed and two optional model checks were skipped. The browser smoke test covered demo, WAV and pair playback and export in Chromium. A full real-world pair render preserved the original boom and lav samples, the BWF clock and the frame count across all eight files. Peak error when recombining the three float stems was below 3 × 10⁻⁸. A separate 12-second two-lav pass and short trio renders also passed technical checks. The full trio render, macOS playback and subjective music reduction remain unverified.

## Acceptance checks

Use a fresh ignored `local/` directory. Keep production WAVs, renders, metadata dumps, guides and interview-derived players out of Git. Preserve originals. Use synthetic fixtures for public tests. Compare output duration, BWF start sample and timecode rate/flag, including region offsets. Check a signal above 8 kHz, null the three estimates against the boom, then null mix plus removed against that same reference. A null confirms routing and timing only.

Next Mac check: run a 30-second excerpt, import the 24-bit BWF into Resolve or Logic at source timecode and compare at matched dialogue level. Listen around a head turn and a change of speaker. Flag audible words in the removed track, comb filtering or an abrupt room change. A useful next experiment is slow delay tracking with a confidence gate and a fixed-filter comparison. Preserve the current path for an A/B test. The browser playback device, field listening, and NLE placement still need a Mac check.
