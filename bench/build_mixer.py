"""Refresh the standalone mixer's embedded synthetic stems after running boom_lav.py."""

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HTML = ROOT / "mixer.html"
PCM = ROOT / "output" / "stems.pcm"


def main():
    data = PCM.read_bytes()
    if len(data) != 2 * 3 * 58400 * 2:
        raise ValueError(f"{PCM} must contain 2 takes × 3 stems × 58,400 int16 samples")
    page = HTML.read_text(encoding="utf-8")
    marker = '<script id="pcm" type="application/octet-stream">'
    if page.count(marker) != 1:
        raise ValueError("Expected one embedded PCM block in mixer.html")
    prefix, block = page.split(marker)
    _, suffix = block.split("</script>", 1)
    encoded = base64.b64encode(data).decode("ascii")
    payload = "\n".join(encoded[i:i + 120] for i in range(0, len(encoded), 120))
    updated = prefix + marker + "\n" + payload + "\n</script>" + suffix
    if updated != page:
        HTML.write_text(updated, encoding="utf-8")
    print(f"{HTML.name} · {len(data):,} bytes of embedded PCM")


if __name__ == "__main__":
    main()
