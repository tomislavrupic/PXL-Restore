# What survives the edit?

A quieter pause can hide a damaged word. Start with the clearest microphone for each speaker and keep a copy of the signal the processor removes. If you can follow the interview in that difference, reject the setting.

## Results from earlier experiments

These are development observations from two interviews. Neither recording has a clean dialogue reference. The figures below describe individual tests and cannot predict music rejection under speech.

### Two lavs near a PA

After matching speech levels, we measured the change in total background RMS over three fixed pauses. Positive values mean quieter pauses.

| Method | Median reduction | Listening decision |
| --- | ---: | --- |
| Voice-aligned sum | −5.88 dB | Louder spill. Reject. |
| 100 Hz high-pass filter | 4.15 dB | Keep as a simple control. |
| Bass-limited adaptive subtraction | 6.48 dB | Useful for bass. The singer remains. |
| Full-band MVDR beamformer | 7.37 dB | Clear words in the difference. Reject. |

The bass treatment reduced the 250 Hz–4 kHz band by just 0.09 dB in the pauses. Most of the gain came from outside that band.

### Two lavs and a boom

Adding the boom changed median pause reduction by +0.08 dB in one passage and −0.37 dB in another. Both full-band spatial passes removed intelligible speech. Later tests used the boom to estimate voice colour separately for each lav. Strong live correction also brought boom noise into vowels.

In 134 selected 40 ms windows of pitched speech, a second lav reduced aggregate prediction error for six harmonics by 4.10 dB against interpolation. Adding the boom yielded 4.11 dB. This measured short, deliberately masked components. It says nothing about recovering missing words.

## Protocol for a new recording

1. **Reserve a minute before tuning.** Mark three pauses, soft speech over music, competing vocals, movement, a word ending and a speaker change. Use separate material for calibration.
2. **Check the channels.** Map each speaker, polarity, latency and dropouts. Measure delay at several positions. Correct recorder drift separately from changes in acoustic distance.
3. **Change one variable.** Compare the best mic, an aligned sum, adaptive subtraction and beamforming. Freeze adaptive updates during speech. Fall back to the close mic if the reference carries words.
4. **Listen blind.** Match a common phrase within 0.5 dB. Keep each trim fixed through the pauses. Compare on headphones and in mono. Reject missing consonants, hollow vowels, pumping or clipped tails.
5. **Verify the print.** Check the start sample and length. Before monitor gain, add the removed signal back to the processed dialogue and compare with its reference. A null verifies routing. Assess voice quality by ear.

For spatial trials, vary width separately from the direct-to-reverberant balance. Label modeled early reflections and late tails clearly and give each its own mute control. A derived stereo bed cannot establish original left-right positions from one boom.

## V09 music-bleed control

The offline guide applies an equal correction to both channels. A controlled test added a known instrumental bed to two four-second excerpts. We measured the whole centre-channel error against each original clip before and after the smoothed correction. Error fell by 9.18 dB and 11.95 dB. The same renderer with cached estimates left both unaltered controls unchanged. These values include dialogue damage as well as residual interference. They describe added material only. The optional classifier was bypassed in this comparison.

For a new field test, choose a passage with singing under an answer, a short interruption and a quiet pause. Keep one untreated reference and record the precise comparison interval. If a guide suppresses instruments but leaves a competing singer, record those outcomes separately.
