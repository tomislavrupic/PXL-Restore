"""Full-band and block-boundary regressions for the fixed 48 kHz filter."""

import unittest
import numpy as np

if __package__:
    from . import boom_lav as dsp
else:
    import boom_lav as dsp


class NativeRateTests(unittest.TestCase):
    rate = 48_000

    @staticmethod
    def scene(source, lag):
        if lag > 0:
            return np.stack((dsp.delay(source, lag), source))
        return np.stack((source, dsp.delay(source, -lag)))

    def test_native_signed_delays_and_high_frequency_separation(self):
        rng = np.random.default_rng(815)
        x = rng.normal(size=3 * self.rate)
        background = rng.normal(size=len(x)) * .05
        noise = np.stack((background, .25 * background))
        t = np.arange(self.rate) / self.rate
        # Both the wanted and unwanted probe are above the old 8 kHz limit.
        target = np.sin(2 * np.pi * 14000 * t)
        leak = np.sin(2 * np.pi * 17750 * t)
        bleed = np.stack((leak, .25 * leak))
        for lag in (-137, 83):
            with self.subTest(lag=lag):
                coeff = dsp.learn(self.scene(x, lag) + noise, noise, rate=self.rate)
                self.assertEqual(len(coeff[0]), 49152)
                self.assertEqual(np.argmax(abs(coeff[1])) - len(coeff[1]) // 2, lag)
                wanted = self.scene(target, lag)
                estimate = dsp.apply(wanted + bleed, coeff)
                np.testing.assert_allclose(estimate.sum(axis=0), wanted[0] + leak,
                                           rtol=0, atol=1e-10)
                # Compare the time-domain waveform including its phase, not only RMS.
                central = slice(4096, -4096)
                residual = estimate[0, central] - wanted[0, central]
                self.assertLess(dsp.rms(residual) / dsp.rms(target[central]), .1)

    def test_guarded_blocks_match_one_pass(self):
        rng = np.random.default_rng(928)
        x = rng.normal(size=(2, 135_079))
        # Exercise energy at both extremes of the noncausal kernel.
        filters = rng.normal(size=(4, 49152)) * .001
        filters[:, 0] = .25
        filters[:, -1] = -.12
        guard = filters.shape[1] // 2
        expected = dsp.apply(x, filters)
        parts = []
        block = 64_000
        for start in range(0, x.shape[1], block):
            stop = min(x.shape[1], start + block)
            left = max(0, start - guard)
            section = dsp.apply(x[:, left:stop + guard], filters)
            parts.append(section[:, start - left:stop - left])
        np.testing.assert_allclose(np.concatenate(parts, axis=1), expected, atol=1e-10, rtol=0)

    def test_rate_and_calibration_validation(self):
        arr = np.ones((2, 49152))
        with self.assertRaises(ValueError):
            dsp.learn(arr, arr, rate=44100)
        with self.assertRaises(ValueError):
            dsp.learn(arr[:, :-1], arr, rate=self.rate)
        with self.assertRaises(ValueError):
            dsp.learn(arr, arr[:, :3071], rate=self.rate)
        arr[0, -1] = np.nan
        with self.assertRaises(ValueError):
            dsp.learn(arr, arr, rate=self.rate)


if __name__ == "__main__":
    unittest.main()
