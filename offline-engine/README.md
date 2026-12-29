# Optional Music Bleed guide

This research path estimates a centre-channel correction for a 48 kHz stereo WAV. The mixer can load the result as a local .pxl9 guide. The original stereo difference is preserved before any output trim. The model runs offline in Python. Model files and the upstream repository are separate.

## Dependencies

Use Python 3.12 and Git. Run these commands **from this directory** in the project virtual environment. Check the upstream terms before installation. The setup downloads third-party dependencies and weights.


```bash
git clone https://github.com/facebookresearch/DeFormer.git DeFormer
git -C DeFormer checkout 479901744958475bca09d0c1e52ae088752fb056
python -m pip install ./DeFormer scipy ai-edge-litert
curl -fL 'https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite' -o yamnet.tflite
curl -fL 'https://huggingface.co/facebook/DeFormer/resolve/main/deformer_m.pt' -o deformer_m.pt
python -m unittest -v test_v09 test_screen
```

The program checks both model files against the hashes in v09.py and screen_music.py. Use a fresh output directory for each completed pass. For the example below, put your own stereo PCM24 WAV outside the repository.

```bash
python v09.py "$HOME/Downloads/mix.wav" --out ../local/guide \
  --screen yamnet.tflite --checkpoint deformer_m.pt --threads 8
cd ..
python start.py "$HOME/Downloads/mix.wav"
```

Open **Detection & local guide** and load local/guide/Music-Bleed.pxl9. The file contains a 16-byte PXL9 header and a signed 16-bit centre correction per frame. The mixer checks length, rate and an FNV-1a checksum of the first second of interleaved stereo PCM24. A later edit can escape this check. Always use the exact same source. The V09-preview.wav file is for listening only and carries no BWF clock.

YAMNet scores music every 240 ms using a 975 ms window. A single score above 0.75 or two adjacent scores above 0.40 enable a region. A 360 ms fade softens boundaries. Omitting --screen runs the slow model on every window. Interrupt and resume with the same arguments to use the cached results. Keep that folder private.

## How the offline gate works

The renderer estimates the centre of ten instrument families, excluding the vocal and SFX slots. It compares their summed RMS to the source centre. A linear ramp from −32 to −20 dB controls a maximum 85% blend toward the vocal centre. The four-second gate caps a second smoothed estimate based on 10 ms power blocks. An absolute floor and a check for agreement between instruments and the removed signal help reject false detections. Short music under a loud sentence can slip through. A singer at a venue may be assigned to vocals along with the interviewee.

Four-second windows overlap by two seconds, with a final window aligned to the end. Normalized Hann weights combine the changes. The same quantized correction goes to both channels, preserving their difference. Preview and guide use exactly the same signed correction. Final quantization can differ by one PCM24 step for sources with higher precision. Input must have finite samples within PCM24 headroom and fit a standard RIFF WAV.

The guide starts with 16 bytes, little-endian `<4sIII`. Fields are ASCII PXL9, 48000, source frame count, and FNV-1a of the first 48,000 stereo PCM24 frames. Next comes one signed int16 per frame, divided by 32768 to recover the mono correction.

## Attribution

DeFormer and its weights are released by Meta / [facebookresearch](https://github.com/facebookresearch/DeFormer) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See DEFORMER-LICENSE.txt. The low-memory adapter splits independent tensor rows and runs the decoder one slot at a time. This package is intended for noncommercial research only. Confirm permission before using the model in paid production. [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) is an AudioSet classifier from Google.

## Local test fixtures

The default unit tests use generated audio. To repeat the optional four-second comparisons, set PXL_LAB to a local directory containing CaseA and CaseB pairs. Each case needs its baseline (-A.wav), overlay (-Added.wav), and matching model estimates (.npz and Test.npz). Each NPZ contains src, vocals and the instrument estimates as stereo sample arrays. Set PXL_YAMNET to the verified detector file to include the classifier check. These inputs are local test data and must stay outside the repository.
