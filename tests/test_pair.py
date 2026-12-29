"""End-to-end tests for the 48 kHz boom and lav path with generated inputs."""
from pathlib import Path
import tempfile
from contextlib import redirect_stdout
from io import StringIO
import unittest

import numpy as np
import soundfile as sf

from bench import preview
from mixpre import read_metadata, header
from session import Session


def scene(root, frames=4 * 48000 + 17):
    path = root / 'source.wav'
    rng = np.random.default_rng(42)
    noise = rng.normal(0, .04, frames)
    direct = rng.normal(0, .09, frames)
    direct[:48000] = 0.
    pair = np.stack([np.roll(direct, 57) + noise, direct + .32 * noise], axis=1)
    pair[60000, 0] = 1.21
    data = pair.astype('<f4')
    path.write_bytes(header(frames, 2**31 + 741, '25/1', 'NDF', 2, 32, ['Boom', 'Close'])
                     + data.tobytes())
    return path


class PairTest(unittest.TestCase):
    def test_native_trim_clock_and_packet(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = scene(root)
            output = root / 'stems'
            with self.assertWarns(UserWarning):
                trim = preview.render(source, None, ['boom', '2'], [1, 4], [0, 1],
                                      output, [.75, 4 + 17/48000])
            self.assertLess(trim, 1)
            ref, rate = sf.read(source, start=36000)
            self.assertEqual(rate, 48000)
            n = len(ref)
            for path in output.glob('*.wav'):
                m = read_metadata(path)
                self.assertEqual((m.rate, m.frames, m.channels, m.origin, m.fps, m.flag),
                                 (48000, n, 1, 2**31 + 741 + 36000, '25/1', 'NDF'))
                self.assertEqual(m.bits, 24 if path.stem == 'mix-24' else 32)
                self.assertEqual(path.stat().st_size % 2, 0)
            s = Session(stems=output)
            self.assertTrue(s.info['pair'])
            self.assertEqual(s.info['N'], n)
            voice, lav, ambience, tail, boom = np.frombuffer(s.packet(0), '<f4').reshape(5, -1)
            np.testing.assert_allclose(boom, ref[:, 0] * trim, atol=1e-7)
            np.testing.assert_allclose(lav, ref[:, 1] * trim, atol=1e-7)
            np.testing.assert_allclose(voice + ambience + tail, boom, atol=2e-7)
            mix = sf.read(output / 'mix.wav')[0]
            print24 = sf.read(output / 'mix-24.wav')[0]
            np.testing.assert_allclose(print24, mix, atol=0.51/8388608)
            np.testing.assert_allclose(voice + 10**(-15/20)*ambience + 10**(-6/20)*tail, mix, atol=2e-7)
            np.testing.assert_allclose(mix + sf.read(output / "removed.wav")[0], boom, atol=2e-7)
            (output / "voice.wav").write_bytes((output / "lav.wav").read_bytes())
            with self.assertRaises(ValueError):
                Session(stems=output).packet(0)

    def test_reject_silent_reference_and_wrong_rate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = scene(root)
            out = root / "failed"
            pair, rate = sf.read(source)
            pair[:, 0] *= 1e-7
            sf.write(source, pair, rate, subtype="FLOAT")
            text = StringIO()
            with redirect_stdout(text):
                preview.describe(source)
            self.assertEqual(text.getvalue().count("[effectively silent]"), 1)
            for hz in (rate, 44100):
                sf.write(source, pair, hz, subtype="FLOAT")
                with self.assertRaisesRegex(ValueError, "effectively silent|48 kHz"):
                    preview.render(source, None, None, [1, 4], [0, 1], out)
                self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
