"""Public regression checks using synthetic audio and temporary files only."""

import base64
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile

if __package__:
    from . import boom_lav as dsp, preview
else:
    import boom_lav as dsp
    import preview

ROOT = Path(__file__).resolve().parent


class Bench(unittest.TestCase):
    def test_mobile_demo_matches_embedded_stems(self):
        page = (ROOT / "mixer.html").read_text(encoding="utf-8")
        block = page.split('<script id="pcm" type="application/octet-stream">')[1].split("</script>")[0]
        payload = base64.b64decode("".join(block.split()), validate=True)
        reference = json.loads((ROOT / "results/boom.json").read_text())
        self.assertEqual(hashlib.sha256(payload).hexdigest(), reference["sha256"]["stems.pcm"])
        stems = np.frombuffer(payload, dtype="<i2").reshape(2, 3, 58400)
        rate, samples = wavfile.read(ROOT / "audio/PXL-Boom-Lav-AB.wav")
        self.assertEqual(rate, dsp.fs)
        np.testing.assert_array_equal(dsp._comparison(stems), samples)

    def test_frozen_filter_with_later_lav(self):
        rng = np.random.default_rng(59)
        # Short calibration can identify the lag while still colouring the voice.
        # Test both cases on the same held-out signal.
        def pair(n):
            x = rng.normal(size=n)
            bg = rng.normal(size=n)
            return np.array([x, dsp.delay(x, 47)]), np.array([bg, .25 * bg])

        speech, noise = pair(64000)
        more, more_bg = pair(192000)
        held_out, _ = pair(64000)
        errors = []
        for v, bg in [(speech, noise), (np.hstack([speech, more]), np.hstack([noise, more_bg]))]:
            coeff = dsp.learn(v + bg, bg)
            self.assertEqual(np.argmax(abs(coeff[1])) - len(coeff[1]) // 2, -47)
            y = dsp.apply(held_out, coeff)
            errors.append(dsp.rms(y[0] - held_out[0]))
            np.testing.assert_allclose(y.sum(axis=0), held_out[0], atol=1e-10)
            np.testing.assert_array_equal(dsp.apply(np.zeros_like(held_out), coeff), 0.)
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[1], 0.1)

    def test_preview_48k_and_no_overwrite(self):
        rng = np.random.default_rng(78)
        source = rng.normal(size=48000 * 4)
        source[:48000] = 0
        bg = rng.normal(size=len(source))
        b, l = dsp.delay(source, 48) + bg, source + .4 * dsp.delay(bg, 12)
        signal = (np.stack([l, b], axis=1) * 3700).astype("<i2")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            wavfile.write(p / "poly.wav", 48000, signal)
            wavfile.write(p / "b.wav", 48000, signal[:, 1])
            wavfile.write(p / "l.wav", 48000, signal[:, 0])
            args = (p / "poly.wav", None, (2, 1), (1, 4), (0, 1), p / "test")
            preview.render(*args)
            preview.render(p / "b.wav", p / "l.wav", (1, 1), (1, 4), (0, 1), p / "pair")
            with self.assertRaises(FileExistsError):
                preview.render(*args)
            with self.assertRaises(ValueError):
                preview.render(*args[:3], (0, 3), (0, 1), p / "invalid")
            tracks = {}
            for name in ("boom", "lav", "voice", "ambience", "late", "mix", "removed"):
                rate, x = wavfile.read(p / "test" / (name + ".wav"))
                self.assertEqual((rate, len(x)), (48000, 192000))
                self.assertTrue(np.isfinite(x).all())
                self.assertLessEqual(np.max(abs(x)), .951)
                np.testing.assert_array_equal(x, wavfile.read(p / "pair" / (name + ".wav"))[1])
                tracks[name] = x
            np.testing.assert_allclose(tracks["boom"], tracks["mix"] + tracks["removed"], atol=2e-7)
            np.testing.assert_allclose(tracks["boom"], tracks["voice"] + tracks["ambience"]
                                       + tracks["late"], atol=2e-7)

    def test_venue_results(self):
        with (ROOT / "results/venue.csv").open(newline="") as src:
            rows = list(csv.DictReader(src))
        self.assertEqual(len(rows), 48)
        expected = {"single": (16.0, 8.0), "dual_mono": (8.0, 2.5), "stereo": (8.1, 2.9)}
        for feed, medians in expected.items():
            for scale, target in zip((.12, .44), medians):
                group = [r for r in rows if r["feed"] == feed and float(r["reflection_scale"]) == scale]
                self.assertEqual({int(r["seed"]) for r in group}, set(range(740, 748)))
                values = [float(r["output_speech_to_music_db"]) -
                          max(float(r[m + "_speech_to_music_db"]) for m in ("lav", "boom"))
                          for r in group]
                self.assertEqual(round(float(np.median(values)), 1), target)
                np.testing.assert_allclose(values, [float(r["improvement_over_better_mic_db"])
                                                    for r in group], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
