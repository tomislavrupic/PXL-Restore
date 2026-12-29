"""Small deterministic tests. No fixtures, downloads or media files required."""
import unittest
import numpy as np
from scipy import signal
from scipy.ndimage import map_coordinates

from pair import RATE, delay, aligned_sum, compare, rumble
from partials import estimate
from room import room, stereo


class SpatialTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.t = np.arange(RATE)/RATE

    def test_signed_delay(self):
        x = self.rng.normal(size=RATE)
        lag = 67.375
        y = map_coordinates(x, [np.arange(RATE)-lag], order=3)
        peak, score = delay([x, -y])
        self.assertAlmostEqual(peak, lag, delta=.1)
        self.assertLess(score, 0)
        self.assertAlmostEqual(delay([y, x])[0], -lag, delta=.1)
        np.testing.assert_allclose(aligned_sum([x, -x], 0, -1), x, atol=1e-12)

    def test_subtraction_and_target_preservation(self):
        def noise():
            z = self.rng.normal(size=RATE)
            b = signal.butter(4, [90, 230], btype="bandpass", fs=RATE, output="sos")
            v = signal.sosfilt(b, z)
            return np.stack((v, v))

        speech = self.rng.normal(size=RATE)
        target = np.stack((speech, .35*speech))
        train, valid, test = noise(), noise(), noise()
        dry = compare(target, target, train, valid)
        wet = compare(test, target, train, valid)
        for key in ("adaptive", "mvdr"):
            self.assertLess(np.std(dry[key]-speech), .001)
            self.assertLess(np.std(wet[key]), .8*np.std(test[0]))

    def test_low_band(self):
        z = .15*np.sin(2*np.pi*60*self.t)
        out = rumble([z, z, z])
        self.assertLess(np.std(out), .6*np.std(z))

    def test_held_out_estimate(self):
        width = 1920
        pitch = np.full(3*width, 150.)
        phase = np.exp(2j*np.pi*np.cumsum(pitch)/RATE)
        cells = phase.real.reshape(3, width)
        donor = cells*np.array([[1], [1.4], [1]])
        base, repaired = estimate(cells[[0, 2]], donor[None], pitch)
        self.assertLess(abs(repaired[0]-1.4), abs(base[0]-1.4))
        _, bypass = estimate(cells[[0, 2]], np.zeros_like(donor[None]), pitch)
        np.testing.assert_allclose(base, bypass)

    def test_mono(self):
        x = self.rng.normal(scale=.02, size=(3, RATE))
        speech = self.rng.normal(scale=.15, size=RATE)
        speech[:RATE//4] = 0
        x += np.array([[.5], [1], [.2]])*speech
        bed = room(x, [(0, RATE//4)], speech)
        wide = stereo(speech, bed, width=1.5)
        mono = stereo(speech, bed, width=0)
        self.assertTrue(np.isfinite(wide).all())
        self.assertGreater(np.std(wide[0]-wide[1]), 1e-6)
        np.testing.assert_allclose(wide.mean(0), mono[0], atol=1e-12)
        with self.assertRaises(ValueError):
            room(x, [])


if __name__ == "__main__":
    unittest.main()
