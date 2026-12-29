"""Run without model weights. Set PXL_LAB to the unpacked V09-Lab folder for real cases."""
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import soundfile as sf
from v09 import RATE, HOP, WINDOW, HEAD, render, fingerprint, starts, laboratory, fit_pcm, correction


class GuideTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.wav = self.root / "source.wav"
        self.out = self.root / "out"

    def tearDown(self):
        self.temp.cleanup()

    def check_audio(self, source, out):
        x, rate = sf.read(source)
        y, yr = sf.read(out / "V09-preview.wav")
        data = (out / "Music-Bleed.pxl9").read_bytes()
        self.assertEqual(HEAD.unpack_from(data), (b"PXL9", rate, len(x), fingerprint(x)))
        self.assertEqual(yr, RATE)
        self.assertEqual(len(data), 16 + 2 * len(x))
        self.assertEqual(len(x), len(y))
        q = np.frombuffer(data, dtype="<i2", offset=16)
        np.testing.assert_array_equal(y, x + q[:, None] / 32768.)
        np.testing.assert_array_equal(y[:, 0] - y[:, 1], x[:, 0] - x[:, 1])
        self.assertEqual(int(q[0]), 0)
        self.assertEqual(int(q[-1]), 0)
        return x, y

    def test_overlap_resume(self):
        n = WINDOW + HOP + 937
        t = np.arange(n) / RATE
        x = .16 * np.sin(2 * np.pi * 132 * t)
        side = .08 * np.sin(2 * np.pi * 1140 * t)
        sf.write(self.wav, np.column_stack((x+side, x-side)), RATE, subtype="PCM_24")
        def fake(s):
            m = s.mean(axis=1)
            return np.stack((m*.5, m*.5), 1)
        calls = []
        def abort(s):
            calls.append(0)
            if len(calls) == 2:
                raise RuntimeError("interruption")
            return fake(s)
        with self.assertRaises(RuntimeError):
            render(self.wav, self.out, abort, "mock")
        self.assertFalse((self.out / "Music-Bleed.pxl9").exists())
        r = render(self.wav, self.out, fake, "mock")
        self.assertEqual(r["cached_windows"], 1)
        self.assertEqual(r["windows"], 3)
        x,y = self.check_audio(self.wav, self.out)
        np.testing.assert_allclose(y[960:-960].mean(1), x[960:-960].mean(1)*.575, atol=1.54e-5)
        with self.assertRaises(FileExistsError):
            render(self.wav, self.out, fake, "mock")

    def test_bypass_and_padding(self):
        for n in (1, 10020, WINDOW, WINDOW+2*HOP):
            x = np.full((n, 2), 0.1)
            sf.write(self.wav, x, RATE, subtype="PCM_24")
            def fake(s):
                return np.stack((s.mean(1), np.zeros(WINDOW)),1).astype("float32")
            out = self.out / str(n)
            r = render(self.wav, out, fake, "silence")
            self.assertEqual(0, r["modified_frames"])
            x,y = self.check_audio(self.wav, out)
            np.testing.assert_array_equal(y, x)

    def test_safe_delta(self):
        x = np.array([[-1., .01], [.01, 1.-2**-23]])
        q, n = fit_pcm(x, np.array([-.8, .8]))
        self.assertEqual(n, 2)
        np.testing.assert_array_equal(q, [0,0])

    def test_noise_and_disagreement(self):
        for level in (.00001, .1):
            x = np.full((WINDOW,2), level)
            pred = np.stack((x[:,0]*.5, x[:,0]*(.4 if level<.01 else -.4)),1)
            delta, gain = correction(x, pred)
            self.assertFalse(np.any(gain))
            self.assertFalse(np.any(delta))

    def test_long_take_layout(self):
        self.assertEqual(len(list(starts(31137777))), 324)
        self.assertEqual(list(starts(31137777))[-1] + WINDOW, 31137777)

    @unittest.skipUnless(os.getenv("PXL_LAB"), "Point PXL_LAB to extracted V09-Lab to test real data")
    def test_lab(self):
        lab = Path(os.environ["PXL_LAB"])
        for name in ("CaseA", "CaseB"):
            baseline = lab / (name+"-A.wav")
            for tag,source in (("",baseline),("Test",lab/(name+"-Added.wav"))):
                test = name + tag
                out = self.out / test
                r = render(source, out, laboratory(lab/(test+".npz")), test)
                x,y = self.check_audio(source, out)
                self.assertEqual(r["limited_frames"], 0)
                if tag:
                    b = sf.read(baseline)[0].mean(1)
                    err = lambda v: np.std(v.mean(1)-b)
                    reduction = 20 * np.log10(err(x)/err(y))
                    print(test, "whole 4 s error reduction", round(reduction, 3), "dB")
                    self.assertGreater(reduction, 3)
                else:
                    print(name, "max gate", round(r["max_gain"],4), "modified", r["modified_frames"])
                    self.assertEqual(r["modified_frames"], 0)


if __name__ == "__main__":
    unittest.main()
