"""Small RIFF/BWF metadata adapter for MixPre polyWAV and derived 48 kHz files.

Track selection always refers to the physical interleave in the file. The
recorder's input number is descriptive and can differ from this position.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
import re
import secrets
import struct
import warnings
import xml.etree.ElementTree as ET


@dataclass
class Metadata:
    rate: int
    channels: int
    bits: int
    frames: int
    names: list[str]
    inputs: list[int | None]
    origin: int
    fps: str | None
    flag: str


def resolve(names, selection):
    """Return one-based file position for an index or unique track label."""
    key = str(selection).strip()
    if key.isascii() and key.isdigit():
        index = int(key)
        if 1 <= index <= len(names):
            return index
        raise ValueError(f"Channel {index} is outside 1–{len(names)}")
    hits = [i for i, label in enumerate(names, 1)
            if key and label.strip().casefold() == key.casefold()]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise ValueError(f"Ambiguous track {key!r}. Choose a file channel from {hits}")
    raise ValueError(f"Unknown track {key!r}. Choose a file channel from 1–{len(names)}")


def _chunks(f):
    """Yield (tag, payload size) with the handle positioned at the payload."""
    length = f.seek(0, 2)
    f.seek(0)
    head = f.read(12)
    if head[:4] not in (b"RIFF", b"RF64", b"BW64") or head[8:] != b"WAVE":
        raise ValueError("Expected a RIFF or RF64 WAVE file")
    large = head[:4] != b"RIFF"
    limit = length if large else 8 + struct.unpack_from("<I", head, 4)[0]
    if limit > length:
        raise ValueError("Truncated RIFF recording")
    data64 = None
    while f.tell() + 8 <= limit:
        tag, size = struct.unpack("<4sI", f.read(8))
        begin = f.tell()
        if large and tag == b"ds64":
            if size < 28 or begin + size > length:
                raise ValueError("Invalid RF64 ds64 chunk")
            riff64, data64 = struct.unpack("<QQ", f.read(16))
            limit = riff64 + 8
            if limit > length:
                raise ValueError("Truncated RF64 recording")
            f.seek(begin)
        elif large and tag == b"data" and size == 0xffffffff:
            if data64 is None:
                raise ValueError("RF64 data missing its ds64 size")
            size = data64
        if begin + size > limit:
            raise ValueError(f"Truncated or unsupported {tag!r} chunk")
        yield tag, size
        f.seek(begin + size + size % 2)


def _xml(payload):
    # A missing or malformed optional chunk should not prevent numeric selection.
    if not payload:
        return ET.Element("BWFXML")
    try:
        text = payload.decode("utf-8-sig").strip(" \t\r\n\0")
        if "<!DOCTYPE" in text or "<!ENTITY" in text:
            raise ValueError("Unsupported XML declarations")
        root = ET.fromstring(text)
        for node in root.iter():
            node.tag = node.tag.split("}")[-1].upper()
        return root
    except (ValueError, ET.ParseError):
        warnings.warn("Ignoring malformed iXML. Confirm channel numbers and clock.")
        return ET.Element("BWFXML")


def _number(text, maximum=0xffffffff):
    text = (text or "").strip()
    if re.fullmatch(r"[0-9]{1,10}", text) and int(text) <= maximum:
        return int(text)
    return None


def _tracks(root, description, count):
    # Sound Devices sTRK numbers describe recorder inputs, often non-contiguous.
    fallback = {int(i): n.strip() for i, n in re.findall(
        r"(?:^|[\r\n])sTRK([0-9]{1,5})=([^\r\n]*)", description, re.I)}
    tracks = root.findall("./TRACK_LIST/TRACK")
    names = [""] * count
    inputs = [None] * count
    if not tracks:
        if len(fallback) == count:
            inputs = sorted(fallback)
        else:
            inputs = [i if i in fallback else None for i in range(1, count + 1)]
        return [fallback.get(i, "") for i in inputs], inputs
    seen = set()
    for order, track in enumerate(tracks, 1):
        field = (track.findtext("INTERLEAVE_INDEX") or "").strip()
        index = _number(field, count) if field else order
        if not index or index > count or index in seen:
            warnings.warn("Inconsistent iXML interleave. Select channels numerically.")
            return [""] * count, [None] * count
        seen.add(index)
        port = _number(track.findtext("CHANNEL_INDEX")) or None
        inputs[index - 1] = port
        names[index - 1] = (track.findtext("NAME") or "").strip() or fallback.get(port, "")
    return names, inputs


def _speed(root, description):
    fps = (root.findtext("./SPEED/TIMECODE_RATE") or "").strip()
    flag = (root.findtext("./SPEED/TIMECODE_FLAG") or "").strip().upper()
    if re.fullmatch(r"[0-9]{1,6}/[0-9]{1,6}", fps) and all(map(int, fps.split("/"))):
        return fps, "DF" if flag == "DF" else "NDF"
    speed = re.search(r"(?:^|[\r\n])sSPEED=(\d{1,3}(?:\.\d{1,4})?)-(ND|DF|D)\b", description)
    if speed and float(speed[1]) > 0:
        value = Fraction(speed[1])
        rate = {23.976: "24000/1001", 29.97: "30000/1001", 59.94: "60000/1001"}
        return rate.get(float(value), f"{value.numerator}/{value.denominator}"), (
            "NDF" if speed[2] == "ND" else "DF")
    return None, "NDF"


def read_metadata(path):
    """Read RIFF or RF64 metadata without decoding samples. BEXT owns the clock."""
    fmt = size = origin = None
    description, xml = "", b""
    with Path(path).open("rb") as f:
        for tag, n in _chunks(f):
            if tag == b"fmt " and n >= 16:
                fmt = struct.unpack("<HHIIHH", f.read(16))
            elif tag == b"data":
                if size is not None:
                    raise ValueError("Multiple WAV data chunks are unsupported")
                size = n
            elif tag == b"bext" and n >= 346:
                data = f.read(346)
                origin = struct.unpack_from("<Q", data, 338)[0]
                description = data[:256].split(b"\0")[0].decode("utf-8", "replace")
            elif tag == b"iXML":
                if n <= 2**20:
                    xml = f.read(n)
                else:
                    warnings.warn("Ignoring oversized iXML. Confirm channel numbers and clock.")
    if not fmt or not size:
        raise ValueError("Expected a WAV format and nonempty data")
    code, channels, rate, _, align, bits = fmt
    if (code not in (1, 3, 0xfffe) or not channels or not rate or not bits
            or align != channels * ((bits + 7) // 8) or size % align):
        raise ValueError("Invalid or compressed WAVE layout")
    root = _xml(xml)
    names, inputs = _tracks(root, description, channels)
    fps, flag = _speed(root, description)
    if origin is None:
        key = "./SPEED/TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_"
        hi, lo = _number(root.findtext(key + "HI")), _number(root.findtext(key + "LO"))
        timestamp_rate = _number(root.findtext("./SPEED/TIMESTAMP_SAMPLE_RATE")) or rate
        timestamp = ((hi or 0) << 32) + (lo or 0)
        origin = round(Fraction(timestamp * rate, timestamp_rate))
    return Metadata(rate, channels, bits, size // align, names, inputs, origin, fps, flag)


def _chunk(tag, data):
    return tag + struct.pack("<I", len(data)) + data + bytes(len(data) % 2)


def header(frames, origin=0, fps=None, flag="NDF", channels=2, bits=24, labels=None):
    """Return fresh BWF bytes through the data size field. Supply only output labels.

    Output is 48 kHz RIFF, PCM24 or IEEE float32. Float data requires a fact chunk.
    The caller appends the interleaved audio and an alignment byte for odd data sizes.
    """
    if channels not in (1, 2) or bits not in (24, 32):
        raise ValueError("Choose mono/stereo PCM24 or float32")
    if not 0 <= origin < 2**64 or frames < 1:
        raise ValueError("Invalid BWF timestamp or duration")
    if fps is not None and (not re.fullmatch(r"[0-9]{1,6}/[0-9]{1,6}", fps)
                            or not all(map(int, fps.split("/")))):
        raise ValueError("Expected timecode rate as a positive fraction")
    if flag not in ("DF", "NDF"):
        raise ValueError("Expected DF or NDF timecode")
    align = channels * (bits // 8)
    size = frames * align
    if size > 0xffffffff:
        raise ValueError("Output exceeds RIFF limits. Process a smaller excerpt.")
    uid = "PXL-" + secrets.token_hex(13)
    now = datetime.now(timezone.utc)
    bext = (b"PXL Restore".ljust(256, b"\0") + b"Pixel Records".ljust(32, b"\0")
            + uid.encode().ljust(32, b"\0") + now.strftime("%Y-%m-%d%H:%M:%S").encode()
            + struct.pack("<QH", origin, 1) + bytes(254))
    root = ET.Element("BWFXML")
    ET.SubElement(root, "IXML_VERSION").text = "1.5"
    ET.SubElement(root, "FILE_UID").text = uid
    speed = ET.SubElement(root, "SPEED")
    if fps:
        ET.SubElement(speed, "TIMECODE_RATE").text = fps
        ET.SubElement(speed, "TIMECODE_FLAG").text = flag
    for name, value in (("FILE_SAMPLE_RATE", 48000), ("AUDIO_BIT_DEPTH", bits),
                        ("TIMESTAMP_SAMPLE_RATE", 48000),
                        ("TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_HI", origin >> 32),
                        ("TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_LO", origin & 0xffffffff)):
        ET.SubElement(speed, name).text = str(value)
    if labels is not None:
        if isinstance(labels, str) or len(labels) != channels:
            raise ValueError("Supply one output label per channel")
        tracks = ET.SubElement(root, "TRACK_LIST")
        ET.SubElement(tracks, "TRACK_COUNT").text = str(channels)
        for index, name in enumerate(labels, 1):
            track = ET.SubElement(tracks, "TRACK")
            ET.SubElement(track, "CHANNEL_INDEX").text = str(index)
            ET.SubElement(track, "INTERLEAVE_INDEX").text = str(index)
            ET.SubElement(track, "NAME").text = name
    fmt = struct.pack("<HHIIHH", 1 if bits == 24 else 3, channels, 48000, 48000 * align, align, bits)
    if bits == 32:
        fmt += bytes(2)
    body = (b"WAVE" + _chunk(b"bext", bext) + _chunk(b"iXML", ET.tostring(root, encoding="utf-8"))
            + _chunk(b"fmt ", fmt))
    if bits == 32:
        body += _chunk(b"fact", struct.pack("<I", frames))
    body += b"data" + struct.pack("<I", size)
    length = len(body) + size + (size % 2)
    if length > 0xffffffff:
        raise ValueError("Output exceeds RIFF limits. Process a smaller excerpt.")
    return b"RIFF" + struct.pack("<I", length) + body
