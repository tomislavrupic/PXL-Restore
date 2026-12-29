# PXL Restore

**Local dialogue restoration for documentary sound.** Follow the active lav, use the boom to guide vocal timbre, and adjust how much of the location stays around the speaker. Audition a change in mono, solo the difference and export a time-aligned stereo WAV.

This is the V09 research prototype from Pixel Records. The [standalone listening bench](bench/README.md) includes synthetic scenes, an offline mixer and 48 venue trials. The V09 mixer below works with your own local recordings.

## Run the mixer

Use Python 3.12. Run these commands in Terminal on macOS or Linux.

```bash
git clone https://github.com/tomislavrupic/PXL-Restore.git
cd PXL-Restore
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python start.py
```

With no input, the mixer opens a 12-second calibration signal. Try **Room**, switch to **Mono**, then use **Solo difference**. Choose **Base** for the original balance. Click **Export full mix** and then **Save WAV**. Keep the terminal open until the download finishes. Stop the local server with Ctrl-C.

For an existing mono or stereo 48 kHz RIFF WAV, run `python start.py "/path/to/mix.wav"`. On a Mac, drag the WAV into Terminal after typing `python start.py ` to insert its path. This mode estimates low-level ambience from the centre of an existing mix. The Boom control needs the layers described below.

## MixPre polyWAV at 48 kHz

[MixPre setup, calibration and exports](docs/mixpre.md) · [Mac Codex handoff](AGENTS.md)

Inspect each take first. Select one-based **file positions** or unique track names. The examples below assume boom in file slot 1 and two lavs in slots 2 and 3. Choose one render command and a fresh output directory.

```bash
TAKE="/path/to/take.WAV"
python start.py "$TAKE" --list-tracks

# Boom and two lavs, with lav continuity during boom mutes
python start.py "$TAKE" --trio 1 2 3 --out local/first

# Only the two lavs
python start.py "$TAKE" --lavs 2 3 --out local/second

# One stationary speaker, using actual background and speech intervals in seconds
python start.py "$TAKE" --pair 1 3 --background 0 5 --speech 6 30 --region 5 35 --out local/third
```

The pair mode uses native 48 kHz analysis and separate faders for voice, ambience and late reverb. Reopen with `python start.py --stems local/third`. The trio renders comparison layers for the V09 controls below. Reopen with `python start.py --layers local/first/layers`. Rendered audio and source recordings stay local. A trusted original V09 session ZIP also opens with `python start.py "/path/to/session.zip"`.

## Listen before printing

| Control | What to check |
| --- | --- |
| Dialogue and Ambience | Lower the bed gently. Listen for thinning at the ends of words and background pumping. |
| Early and Late | These modeled returns start muted by level. Use their mute buttons to keep them silent when changing Distance. |
| Boom | With layers loaded, compare the harmonic pass against the boom-guided tone adjustment. |
| Distance and Width | Change direct sound and room balance independently of the stereo difference. Check the fold-down. |
| Music Bleed | Load an [offline correction guide](offline-engine/README.md) for the exact print. Listen to the removed signal for recognizable speech. Singing can remain. |

Monitor solos, reference checks, loops and Mono stay out of the export. Export captures one set of controls and mutes for the entire take. The output is stereo 48 kHz PCM24 BWF. A single gain trim limits the sample peak to −1 dBFS if necessary. The source frame count and BWF sample clock are retained. New BWFs keep the source timecode rate and flag when available and use fresh track labels without copying production notes. Keep the original ISOs and verify sync and channel mapping in your editor.

## Development

| Directory | Contents |
| --- | --- |
| [bench](bench/) | Reproducible synthetic boom/lav comparisons and venue tests |
| [research/spatial](research/spatial/) | V01–V04 alignment, adaptive filtering, MVDR, donor partials and derived stereo |
| [tools/listening](tools/listening/) | V05 blind comparison and four-fader player builders |
| [research/boom](research/boom/) | V06–V08 lav selection, harmonic filtering and timbre calibration |
| [dist](dist/) and [session.py](session.py) | V09 browser mixer, audio worker, packet decoder and local source adapter |
| [offline-engine](offline-engine/) | Optional V09 music detection and correction, resumable window cache |
| [tools/preflight](tools/preflight/) | Benchmark and listening logs with blank CSV templates |

Run `sh tests/run.sh` for the Python checks. Two optional checks use private reference fixtures. For the browser test, install Playwright, run `python -m playwright install chromium`, then `python tests/browser_smoke.py`. Set `PXL_ARCHIVE` to a trusted V09 ZIP to include a local legacy playback check.

See the [experiment notes](docs/research.md) for listening decisions, failed approaches and practical test criteria. The public algorithms generalize earlier experiments. Automatic calibration can behave differently from a hand-tuned interview. The derived stereo image is an editing choice. It cannot establish the true left and right directions from a single boom.

## Third-party components

The main mixer and the multitrack pass run without any neural weights. The optional DeFormer-M adapter retains the [CC BY-NC 4.0 notice](offline-engine/DEFORMER-LICENSE.txt) and attribution to Meta. Keep that experiment to noncommercial evaluation unless you have separate permission. Model weights and interview material are excluded from this repository.
