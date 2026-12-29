"""Generate anonymous recording headers to check file order, clocks and export."""
from pathlib import Path
import struct
import tempfile
import unittest

import soundfile as sf

from mixpre import header, read_metadata, resolve


def chunk(tag, data):
    return tag + struct.pack("<I", len(data)) + data + bytes(len(data) % 2)


def wave(xml=b"", description=None, clock=0, rf64=False):
    fmt = chunk(b"fmt ", struct.pack("<HHIIHH", 1, 3, 48000, 432000, 9, 24))
    bext = b"" if description is None else chunk(
        b"bext", description.ljust(338, b"\0") + struct.pack("<Q", clock) + bytes(256))
    data = b"data" + struct.pack("<I", 0xffffffff if rf64 else 90) + bytes(90)
    body = chunk(b"JUNK", b"123") + bext + fmt + data + chunk(b"iXML", xml)
    if rf64:
        ds64 = chunk(b"ds64", struct.pack("<QQQI", len(body) + 40, 90, 10, 0))
        return b"RF64" + bytes([255]) * 4 + b"WAVE" + ds64 + body
    return b"RIFF" + struct.pack("<I", len(body) + 4) + b"WAVE" + body


class TestMixPre(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.wav = Path(temp.name) / "test.wav"

    def test_interleave_controls_track_order_and_bext_wins(self):
        xml = b"""<BWFXML><SPEED><TIMECODE_RATE>30000/1001</TIMECODE_RATE>
        <TIMECODE_FLAG>DF</TIMECODE_FLAG>
        <TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_LO>999</TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_LO>
        </SPEED><TRACK_LIST>
        <TRACK><INTERLEAVE_INDEX>2</INTERLEAVE_INDEX><CHANNEL_INDEX>6</CHANNEL_INDEX><NAME>Lav</NAME></TRACK>
        <TRACK><INTERLEAVE_INDEX>3</INTERLEAVE_INDEX><CHANNEL_INDEX>8</CHANNEL_INDEX></TRACK>
        <TRACK><INTERLEAVE_INDEX>1</INTERLEAVE_INDEX><CHANNEL_INDEX>5</CHANNEL_INDEX><NAME>Boom</NAME></TRACK>
        </TRACK_LIST></BWFXML>"""
        self.wav.write_bytes(wave(xml, b"sTRK8=Lav\r\nsTRK5=other", 0))
        m = read_metadata(self.wav)
        self.assertEqual((m.rate, m.frames, m.channels, m.bits), (48000, 10, 3, 24))
        self.assertEqual((m.origin, m.fps, m.flag), (0, "30000/1001", "DF"))
        self.assertEqual(m.inputs, [5, 6, 8])
        self.assertEqual(m.names, ["Boom", "Lav", "Lav"])
        self.assertEqual(resolve(m.names, "boom"), 1)
        self.assertEqual(resolve(m.names, "2"), 2)
        self.assertEqual(resolve(m.names, 3), 3)
        for key in ["lav", "Bo", "", 0, 4, 8]:
            with self.assertRaises(ValueError):
                resolve(m.names, key)

    def test_ixml_only_and_rf64(self):
        xml = b"""<BWFXML><SPEED>
        <TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_HI>0000000001</TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_HI>
        <TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_LO>0000000012</TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_LO>
        <TIMESTAMP_SAMPLE_RATE>96000</TIMESTAMP_SAMPLE_RATE>
        </SPEED><TRACK_LIST><TRACK><NAME>X</NAME></TRACK><TRACK><NAME>Y</NAME></TRACK>
        </TRACK_LIST></BWFXML>"""
        self.wav.write_bytes(wave(xml, rf64=True))
        m = read_metadata(self.wav)
        self.assertEqual(m.names, ["X", "Y", ""])
        self.assertEqual(m.origin, 2**31 + 6)
        self.assertEqual(m.frames, 10)

    def test_legacy_description(self):
        desc = b"sSPEED=023.976-ND\r\nsTRK2=Mix\r\nsTRK7=Y\r\nsTRK4=X\r\n"
        self.wav.write_bytes(wave(description=desc, clock=1234))
        m = read_metadata(self.wav)
        self.assertEqual((m.origin, m.fps, m.flag), (1234, "24000/1001", "NDF"))
        self.assertEqual(m.names, ["Mix", "X", "Y"])
        self.assertEqual(m.inputs, [2, 4, 7])

    def test_derived_bwf_roundtrip(self):
        for channels, bits in [(1, 32), (2, 24)]:
            labels = ["Voice & Room", "Right"][:channels]
            args = (31, 2**32 + 789, "25/1", "NDF", channels, bits, labels)
            raw = header(*args)
            self.assertNotEqual(raw, header(*args))
            self.wav.write_bytes(raw + bytes(31 * channels * (bits // 8)))
            self.assertEqual(struct.unpack_from("<I", raw, 4)[0] + 8, self.wav.stat().st_size)
            m = read_metadata(self.wav)
            self.assertEqual((m.origin, m.fps, m.flag), (2**32 + 789, "25/1", "NDF"))
            self.assertEqual(m.names, labels)
            info = sf.info(self.wav)
            self.assertEqual((info.frames, info.channels, info.samplerate), (31, channels, 48000))
            self.assertEqual(info.subtype, "FLOAT" if bits == 32 else "PCM_24")
            if bits == 32:
                self.assertIn(chunk(b"fact", struct.pack("<I", 31)), raw)

    def test_bad_sizes_and_metadata(self):
        self.wav.write_bytes(wave()[:-2])
        with self.assertRaises(ValueError):
            read_metadata(self.wav)
        self.wav.write_bytes(wave(b"<BWFXML>"))
        with self.assertWarns(UserWarning):
            self.assertEqual(read_metadata(self.wav).names, ["", "", ""])
        for n in (0, -1, 2**32):
            with self.assertRaises(ValueError):
                header(n)


if __name__ == "__main__":
    unittest.main()
