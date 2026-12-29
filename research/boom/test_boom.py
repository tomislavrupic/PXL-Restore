"""Signal checks. All test audio is generated in memory or a temporary folder."""
from pathlib import Path
import struct
import tempfile
import unittest
import sys
from unittest.mock import patch
from scipy.io import wavfile
from scipy.fft import rfft
import soundfile as sf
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

    def test_poly_track_mapping_and_clock(self):
        # Non-consecutive hardware inputs and two identical track names.
        names = ["Left", "Right", "LAV", "Spare", "Boom", "LAV"]
        tracks = "".join(
            f"<TRACK><CHANNEL_INDEX>{i + 2}</CHANNEL_INDEX>"
            f"<INTERLEAVE_INDEX>{i}</INTERLEAVE_INDEX><NAME>{name}</NAME></TRACK>"
            for i, name in enumerate(names, 1)
        )
        xml = ("<BWFXML><SPEED><TIMECODE_RATE>30000/1001</TIMECODE_RATE>"
               "<TIMECODE_FLAG>DF</TIMECODE_FLAG></SPEED><NOTE>private note</NOTE>"
               f"<TRACK_LIST><TRACK_COUNT>6</TRACK_COUNT>{tracks}</TRACK_LIST></BWFXML>").encode()
        origin = 2**31 + 978
        bext = bytes(338) + struct.pack("<Q", origin) + bytes(256)
        fmt = struct.pack("<HHIIHH", 1, 6, 48000, 48000*18, 18, 24)
        raw = np.random.default_rng(42).integers(-100000,100000,(48013,6),dtype="<i4")
        pcm = raw.view("u1").reshape(-1,4)[:,:3].tobytes()

        def chunk(tag, data):
            return tag + struct.pack("<I", len(data)) + data + bytes(len(data) % 2)

        body = b"WAVE" + chunk(b"fmt ",fmt) + chunk(b"bext",bext) + chunk(b"iXML",xml) + chunk(b"data",pcm)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            source, out = path/'poly.WAV', path/'mix.wav'
            source.write_bytes(b"RIFF"+struct.pack("<I",len(body))+body)
            for bad in (None, ["5"], ["Boom", "LAV", "6"], ["Boom", "5", "6"], ["3", "7"]):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    restore.load(source, bad)
            choice = ["Boom", "6", "3"]
            np.testing.assert_array_equal(restore.load(source, choice), raw[:, [4,5,2]] / 2**23)
            np.testing.assert_array_equal(restore.load(source, ["6","3"]), raw[:, [5,2]] / 2**23)
            with patch.object(sys, "argv", ["restore", str(source), str(out), "--channels",
                                             *choice, "--layers", str(path)]):
                restore.main()
            for item in [out, *(path / f"{n}.wav" for n in ("V06","V07","H08","V08"))]:
                meta = restore.mixpre.read_metadata(item)
                self.assertEqual((meta.rate, meta.frames, meta.channels, meta.bits), (48000, len(raw), 2, 24))
                self.assertEqual((meta.origin, meta.fps, meta.flag), (origin, "30000/1001", "DF"))
                self.assertNotIn(b"private note", item.read_bytes())

    def test_inactive_boom(self):
        raw = np.zeros((48000, 3), dtype="float32")
        raw[:, 0] = 1.0 / 8388608
        premix = np.random.default_rng(42).normal(0, .1, (len(raw), 2)).astype("float32")
        base, changes = restore.render(raw, stage=8, premix=premix)
        np.testing.assert_array_equal(base, premix)
        self.assertEqual(list(changes), ["V06", "V07", "H08", "V08"])
        for delta in changes.values():
            self.assertFalse(delta.any())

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
            # Derived files get independent BWF identifiers. The PCM must still match.
            layers = [sf.read(path/(n+'.wav'), dtype='int32')[0] for n in ('V06','V07','H08','V08')]
            np.testing.assert_array_equal(sf.read(out, dtype='int32')[0], layers[-1])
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
