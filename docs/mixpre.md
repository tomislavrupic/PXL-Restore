# 48 kHz MixPre workflow

The Python renderer reads a single interleaved polyWAV directly. It accepts PCM24 and floating-point recordings. File position and recorder number can differ. This is especially important when the recorder omits the stereo bus or an unarmed input.

## Set up on macOS

From the repository root in Terminal, run the following. Drag the recording from Finder into Terminal after typing `TAKE=` to set its path.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
TAKE="/path/to/take.WAV"
python start.py "$TAKE" --list-tracks
```

The scan shows each one-based file position, the recorder channel from iXML where available, peak dBFS, time spent below the digital-mute threshold and the track label. The scan counts quiet 250 ms blocks with a peak at or below −120 dBFS. It cannot tell who is speaking. Check the role of each input by ear. A label must be unique to be selectable by name. A stereo mix bus is rarely a useful substitute for an isolated microphone.

## Pick one path

The examples assume file positions **1 boom, 2 lav A, 3 lav B**. Change those numbers to match the scan. Use a new output directory for each pass. The server stays on the loopback interface. Stop it with Ctrl-C after saving.

### A conversation with two lavs and a boom

```bash
python start.py "$TAKE" --trio 1 2 3 --out local/first
# Later, reopen the same layers without rendering again
python start.py --layers local/first/layers
```

The two lavs supply the V06 base. V07, H08 and V08 add boom-guided changes when the boom is active. The script writes `mix.wav` and comparison layers as stereo 48 kHz PCM24 BWF. Full takes can use several GB of RAM. A completely inactive boom leaves all requested passes at the two-lav base.

### Two lavs with a silent or missing boom

```bash
python start.py "$TAKE" --lavs 2 3 --out local/lavs
# Reopen the stereo print
python start.py local/lavs/mix.wav
```

This runs V06 alone. The WAV mixer estimates quiet ambience from the print. It does not expose a measured room tail.

### One speaker, one working boom and one lav

```bash
python start.py "$TAKE" --pair 1 3 --background 0 5 --speech 6 30 \
    --region 5 35 --out local/pair
# Reopen the rendered stems
python start.py --stems local/pair
```

Choose the ranges from your take. The numbers are seconds from the start of the file. The end is exclusive. Use several seconds of background with no dialogue and 20–30 seconds of clear speech from one position. Select disjoint intervals with stable gain. Calibration can be outside the output region. Omit `--region` to process the entire file. This filter stays fixed, so changes in speaker and mic position can cause leakage. It has no automatic lav handover. Use the trio path for boom gaps.

**Restore** uses 0 dB voice, −15 dB ambience and −6 dB late reverb. **Light** retains more room. **Dry** isolates the voice estimate. **Flat** recombines all three estimates to the boom. Compare **Boom ref**, **Lav ref** and **Solo difference**. The browser prints a dual-mono PCM24 stereo BWF from the faders. The reference buttons and solos affect monitoring only.

The pair directory contains aligned mono BWFs at 48 kHz. `mix-24.wav` is the default mono PCM24 print. Seven float32 files carry `boom`, `lav`, `voice` (including early reflections), `ambience`, `late`, `mix` and `removed`. One shared safety trim applies only if a peak exceeds 0.95. The eight files need about 89 MB per minute. For a headless pair render, use `python bench/preview.py "$TAKE" --channels 1 3 --background 0 5 --speech 6 30 --out local/headless`. A second positional WAV supplies a separate synced lav. Inputs must share frame count and clock.

## Verify the edit

- All native paths run at 48 kHz. The pair estimator uses a 49,152-sample speech FFT, 3,072-sample background FFT and 24,576 samples of filter context per side. The processing blocks have no added output latency.
- The BWF sample reference follows the source. A region starting at 5 seconds adds 240,000 samples. iXML carries timecode rate and DF/NDF where available. Fresh identifiers and output labels replace input track metadata. Production notes are omitted.
- The pair files satisfy `voice + ambience + late ≈ boom` and `mix + removed ≈ boom` within floating-point precision. Compare the print to the original at matched voice level and listen for lost syllables.
- Input support depends on libsndfile. Output is standard RIFF with a 4 GiB limit per file. There is no automatic spanning, drift repair or hardware timecode control. Keep the original polyWAV for conform.
- The synthetic listening demo remains 16 kHz. Its measurements do not predict removal on a field recording.
