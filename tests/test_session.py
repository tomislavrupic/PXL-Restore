"""Clock, privacy and WAV transport smoke tests on generated data."""
import base64
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np
import soundfile as sf
from session import RATE, BLOCK, OVERLAP, clock, header, Session, fingerprint


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_clock(self):
        n = 123456
        path = self.root / "source.wav"
        path.write_bytes(base64.b64decode(header(n, 1234567, "25/1")) + bytes(6*n))
        session = Session(path)
        out = self.root / "roundtrip.wav"
        out.write_bytes(base64.b64decode(session.info["header"]) + bytes(6*n))
        self.assertEqual(clock(out), (1234567, "25/1", "NDF"))
        self.assertNotIn(path.name, str(session.info))
        self.assertEqual(out.stat().st_size, int.from_bytes(out.read_bytes()[4:8], "little")+8)
        with wave.open(str(out)) as f:
            self.assertEqual(f.getparams()[:4], (2,3,RATE,n))

    def test_boundary_and_guide(self):
        x = np.random.default_rng(99).uniform(-.1,.1,(BLOCK+4231,2))
        path = self.root / "input.wav"
        sf.write(path, x, RATE, subtype="PCM_24")
        ref, _ = sf.read(path)
        s = Session(path)
        self.assertEqual(s.info["hash"], fingerprint(ref))
        packets = []
        for i in [0,1]:
            left, diff, h, b, room = np.frombuffer(s.packet(i), "<f4").reshape(5,-1)
            self.assertFalse(h.any() or b.any())
            lo = OVERLAP if i else 0
            packets.append(np.column_stack((left,left+diff))[lo:])
        np.testing.assert_array_equal(np.concatenate(packets), ref)
        with self.assertRaises(IndexError):
            s.packet(2)

    def test_layers(self):
        for name, gain in zip(("V07","H08","V08"), (.1,.2,.3)):
            sf.write(self.root / f"{name}.wav", np.full((RATE,2),gain), RATE, subtype="PCM_24")
        source = Session(layers=self.root)
        lanes = np.frombuffer(source.packet(0), "<f4").reshape(5,-1)
        np.testing.assert_allclose(lanes[2:4,0],[-.1,-.2],atol=2e-7)

    def test_reject_ambiguous_audio(self):
        p = self.root / "input.wav"
        for channels, freq in [(3,48000),(2,44100)]:
            sf.write(p, np.zeros((5000,channels)), freq)
            with self.assertRaises(ValueError):
                Session(p)

    def test_demo(self):
        s = Session()
        self.assertTrue(s.info["demo"])
        self.assertEqual(len(s.packet(0)), 12*RATE*5*4)
        self.assertFalse(s.info["packed"])


if __name__ == "__main__":
    unittest.main()
