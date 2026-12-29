"""Signal checks. All test audio is generated in memory or a temporary folder."""
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch
from scipy.io import wavfile
from scipy.fft import rfft
import numpy as np
import restore
import calibrate
import partials


class Checks(unittest.TestCase):
    def test_alignment_and_pitch(self):
        noise = np.random.default_rng(42).normal(size=(3,4800))
        lag, score = calibrate.delays(rfft(-np.roll(noise,53,axis=1)),rfft(noise))
        np.testing.assert_array_equal(lag, [53,53,53])
        self.assertTrue((score > 4.7).all())
        t = np.arange(48000) / 48000
        voiced = sum(np.sin(2*np.pi*k*150*t)/k for k in range(1,10))
        pitch, conf = partials.pitch(abs(partials.ft(voiced))**2)
        self.assertLess(abs(np.median(pitch)-150), 2)
        self.assertGreater(np.median(conf), .5)

    def test_two_lavs(self):
        base, changes = restore.render(np.zeros((16011,2),'f'))
        self.assertEqual(list(changes), ['V06'])
        self.assertFalse(base.any())

    def test_handoff(self):
        rng = np.random.default_rng(31)
        lavs = rng.normal(0,.05,(96041,2)).astype('f')
        lavs[:48000,1] *= .03
        lavs[48000:,0] *= .03
        boom = -np.roll(lavs.sum(1), 81)
        boom[30000:60000] = 0
        raw = np.column_stack((boom,lavs))
        curves, counts = calibrate.profiles(raw)
        self.assertTrue(min(counts) >= 4)
        self.assertTrue(np.isfinite(curves).all())
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            path = Path(temp)
            source, out = path/'input.wav', path/'mix.wav'
            wavfile.write(source,48000,raw)
            with patch.object(sys,'argv',['restore',str(source),str(out),'--layers',str(path)]):
                restore.main()
            self.assertEqual(out.read_bytes(),(path/'V08.wav').read_bytes())
            layers = [wavfile.read(path/(n+'.wav'))[1] for n in ('V06','V07','H08','V08')]
            ref = layers[0]
            self.assertEqual(ref.shape, (len(raw),2))
            for x in layers[1:]:
                np.testing.assert_array_equal(x[31000:59000],ref[31000:59000])
                np.testing.assert_array_equal(x[:,0]-x[:,1],ref[:,0]-ref[:,1])
            clock = path/'clock.wav'
            restore.write24(clock, lavs, np.zeros(len(lavs)), 2**23, 1234567)
            self.assertEqual(restore.time_reference(clock), 1234567)
            self.assertEqual(restore.load(clock).shape, lavs.shape)


if __name__ == '__main__':
    unittest.main()
