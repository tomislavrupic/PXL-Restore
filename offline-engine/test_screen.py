"""Tests for Music Bleed region detection, including optional model fixtures."""
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
from screen_music import HOP, FRAME, PAD, detect, envelope
from v09 import render, laboratory


class ScreenTests(unittest.TestCase):
    def test_isolated_and_adjacent(self):
        n = 50*HOP
        self.assertEqual(detect([.1,.4,.401,.1,.75],n),[])
        self.assertEqual(detect([.1,.51,.5,.1],n),[[HOP,2*HOP+FRAME]])
        self.assertEqual(detect([.751],n),[[0,FRAME]])
        self.assertEqual(detect([.9],1000),[[0,1000]])

    def test_edges(self):
        spans = [[2*PAD,4*PAD],[6*PAD,7*PAD]]
        self.assertIsNone(envelope(spans, 0, PAD))
        self.assertIsNone(envelope(spans, 8*PAD, 9*PAD))
        a = envelope(spans, 0, 9*PAD)
        np.testing.assert_array_equal(a[:PAD],0)
        np.testing.assert_array_equal(a[2*PAD:4*PAD],1)
        self.assertAlmostEqual(a[PAD+PAD//2],.5)
        np.testing.assert_array_equal(a[3*PAD:5*PAD],envelope(spans,3*PAD,2*PAD))

    @unittest.skipUnless(os.getenv('PXL_LAB') and os.getenv('PXL_YAMNET'),
                         'Supply PXL_LAB and PXL_YAMNET to test screen and model fixtures')
    def test_screened(self):
        lab = Path(os.environ["PXL_LAB"])
        with tempfile.TemporaryDirectory() as d:
            for case in ("CaseA","CaseB"):
                for file,tag in (("-A.wav",""),("-Added.wav","Test")):
                    name = case+tag
                    r = render(lab/(case+file), Path(d)/name, laboratory(lab/(name+".npz")),name,os.environ["PXL_YAMNET"])
                    self.assertEqual(r["skipped_windows"],int(not tag))
                    self.assertEqual(bool(r["modified_frames"]),bool(tag))
                    self.assertEqual(r["limited_frames"],0)
                    print(name, "peak", r["screening"]["peak"],"changed",r["modified_frames"])

if __name__ == "__main__":
    unittest.main()
