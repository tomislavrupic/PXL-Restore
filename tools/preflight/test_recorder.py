"""Synthetic arithmetic and rejection checks. No recordings, timings or model calls."""
import tempfile
import unittest
from pathlib import Path
import recorder as r


class SyntheticChecks(unittest.TestCase):
    def setUp(self):
        def row(name, *values):
            self.assertEqual(len(values), len(r.HEADERS[name]))
            return dict(zip(r.HEADERS[name], map(str, values)))
        self.d = {k: {} for k in r.HEADERS}
        for mic in ("a", "b"):
            self.d["assets"][mic] = row("assets", mic, "x", "iso", 0, 48000*3600, 48000, 1, mic*64, "fake", "yes", "no")
        self.d["setups"]["s"] = row("setups", "s", "fake", 10, 4, "fake", "rev", "dfn3", "rev", "a"*64, "fake", "fake", "fake")
        for key, t in zip("xyz", (900, 1800, 3600)):
            self.d["runs"][key] = row("runs", key, "s", "a|b", "warm", 2, t, t*2, 1, "", "", "", 1, "", "", "", "", "", "fake")
            self.d["qc"][key] = row("qc", key, "test", "fake", "fake", "fake", 0, 0, 0, "yes", "yes", "yes", "yes", 0, "pass", "")
        self.d["batches"]["B"] = row("batches", "B", "fake", "x|y|z", 8, 16, 6, 1, "")

    def test_empty_templates(self):
        templates = Path(__file__).resolve().parent / "templates"
        tables = {name: r.read(templates, name) for name in r.HEADERS}
        self.assertTrue(all(not rows for rows in tables.values()))
        self.assertEqual(r.calculate(tables), {name: [] for name in r.OUTPUTS})

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"inputs"
            r.write(path, r.HEADERS, {k: [list(v.values()) for v in group.values()] for k, group in self.d.items()})
            actual = r.calculate({k: r.read(path, k) for k in r.HEADERS})
            self.assertEqual(actual["run_metrics"][1], ["y", 1, 2, 2, .5, 2, 1, 2, "pass"])
            self.assertEqual(actual["batch_estimates"][0], ["B", 2, 1, 4, 8, 5, 9, 1, 8, 1.6])
            r.write(Path(tmp)/"out", r.OUTPUTS, actual)
            with self.assertRaises(FileExistsError):
                r.write(Path(tmp)/"out", r.OUTPUTS, actual)

    def test_print(self):
        del self.d["assets"]["b"]
        self.d["assets"]["a"].update(kind="print", channels="2")
        for run in self.d["runs"].values():
            run["asset_ids"] = "a"
        self.d["batches"]["B"]["peak_iso_h"] = ""
        self.assertEqual(r.calculate(self.d)["run_metrics"][0][1:4], [1, None, 2])

    def test_renamed_duplicate(self):
        self.d["batches"].clear()
        self.d["assets"]["b"].update(take_id="renamed", source_sha256="A"*64)
        with self.assertRaisesRegex(ValueError, "overlapping source"):
            r.calculate(self.d)

    def test_overlap_across_takes(self):
        self.d["batches"].clear()
        hour = 48000*3600
        self.d["assets"]["b"].update(take_id="other", source_sha256="a"*64)
        for start, length in [(hour//2, hour), (hour-1, hour), (1, 5)]:
            self.d["assets"]["b"].update(start_frame=str(start), frames=str(length))
            for order in ["a|b", "b|a"]:
                with self.subTest(start=start, length=length, order=order):
                    self.d["runs"]["x"]["asset_ids"] = order
                    with self.assertRaisesRegex(ValueError, "overlapping source"):
                        r.calculate(self.d)

    def test_adjacent_excerpts(self):
        self.d["batches"].clear()
        self.d["assets"]["b"].update(take_id="next", source_sha256="a"*64,
                                       start_frame=str(48000*3600))
        self.assertEqual(r.calculate(self.d)["run_metrics"][0][1:4], [2, 2, 2])

    def test_multiple_prints_per_take(self):
        self.d["batches"].clear()
        for asset in self.d["assets"].values():
            asset.update(kind="print", channels="2")
        with self.assertRaisesRegex(ValueError, "one stereo print"):
            r.calculate(self.d)

    def test_reject(self):
        for table, key, field, value in [
            ("assets", "b", "local_allowed", "pending"), ("assets", "b", "frames", "2"),
            ("setups", "s", "weights_sha256", ""), ("runs", "x", "windows_processed", "0"),
            ("runs", "x", "cache", "replay"), ("runs", "x", "inference_s", "0"),
            ("runs", "x", "workers", "3"), ("runs", "x", "wall_s", "nan"),
            ("qc", "x", "measured_lag_frames", "1"), ("qc", "z", "words_intact", "no"),
            ("qc", "y", "decision", "fail"), ("batches", "B", "peak_iso_h", "20"),
            ("batches", "B", "benchmark_run_ids", "x|x|z"),
        ]:
            with self.subTest(field=field):
                tmp = self.d[table][key]
                old, tmp[field] = tmp[field], value
                with self.assertRaises(ValueError):
                    r.calculate(self.d)
                tmp[field] = old


if __name__ == "__main__":
    unittest.main()
