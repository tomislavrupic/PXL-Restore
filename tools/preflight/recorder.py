#!/usr/bin/env python3
"""PXL Restore local benchmark calculator. Python 3.9+, standard library only."""
import argparse
import csv
import math
import re
import statistics
import sys
from pathlib import Path

HEADERS = {
    "assets": "asset_id take_id kind start_frame frames sample_rate channels source_sha256 rights_ref local_allowed external_allowed",
    "setups": "setup_id machine cpu_cores ram_gib os_build pxl_revision pipeline engine_revision weights_sha256 runtime_manifest_ref settings_ref licence_ref",
    "runs": "run_id setup_id asset_ids cache workers wall_s cpu_total_s peak_rss_mib setup_s read_s screening_s inference_s write_s windows_processed windows_skipped difficult_unique_s inference_input_s evidence_ref",
    "qc": "run_id reviewer_id blind_key_ref output_ref matching_ref length_delta_frames start_delta_frames measured_lag_frames words_intact ambience_intact no_artifacts bwf_ok review_min decision notes",
    "batches": "batch_id demand_ref benchmark_run_ids peak_timeline_h peak_iso_h deadline_h other_critical_h manual_baseline_h",
}
OUTPUTS = {
    "run_metrics": "run_id timeline_h iso_h input_channel_h wall_rtf timeline_h_per_wall_h cpu_core_h avg_cpu_cores qc",
    "batch_estimates": "batch_id median_rate_h_per_h slowest_rate_h_per_h median_compute_h slow_compute_h median_total_h slow_total_h median_slack_h median_cpu_core_h required_rate_h_per_h",
}
for table in (HEADERS, OUTPUTS):
    for name in table:
        table[name] = table[name].split()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def number(row, field, minimum=0, integer=False, signed=False):
    x = (int if integer else float)(row[field])
    require(math.isfinite(x) and (signed or x >= minimum), f"invalid {field}")
    return x


def pick(row, field, options):
    require(row[field] in options.split(), f"{field} must be one of {options}")
    return row[field]


def keys(row, field):
    parts = row[field].split("|")
    require(all(parts) and len(parts) == len(set(parts)), f"empty or repeated identifier in {field}")
    return parts


def read(folder, name):
    out = {}
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == HEADERS[name], f"unexpected header in {name}.csv")
        for raw in reader:
            require(None not in raw and None not in raw.values(), f"bad column count in {name}:{reader.line_num}")
            row = {k: v.strip() for k, v in raw.items()}
            key = row[HEADERS[name][0]]
            require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", key) and key not in out,
                    f"missing, repeated or unsafe identifier in {name}:{reader.line_num}")
            optional = {"notes", "weights_sha256", "peak_iso_h", "manual_baseline_h",
                        "setup_s", "read_s", "screening_s", "inference_s", "write_s",
                        "windows_processed", "windows_skipped", "difficult_unique_s", "inference_input_s"}
            for field, value in row.items():
                require(value or field in optional, f"{name}/{key} needs {field}")
            out[key] = row
    return out


def duration(items):
    # Validate original-source ranges within this job, independently of clip names.
    groups, ranges = {}, {}
    for row in items:
        take, kind = row["take_id"], row["kind"]
        start, length = int(row["start_frame"]), int(row["frames"])
        ranges.setdefault(row["source_sha256"].lower(), []).append(
            (start, start + length, row["asset_id"]))
        require(kind != "print" or take not in groups, "only one stereo print per take per job")
        flags = (start, length, kind)
        require(groups.setdefault(take, flags) == flags, "ISOs must use identical ranges per take")
    for spans in ranges.values():
        spans.sort()
        for earlier, later in zip(spans, spans[1:]):
            require(earlier[1] <= later[0],
                    f"overlapping source intervals for {earlier[2]} and {later[2]}")
    require(len({x[2] for x in groups.values()}) == 1, "do not mix prints and ISO jobs")
    hours = 48000 * 3600
    timeline = sum(x[1] for x in groups.values()) / hours
    channels = sum(int(a["channels"]) * int(a["frames"]) for a in items) / hours
    iso = channels if items[0]["kind"] == "iso" else None
    return timeline, iso, channels


def calculate(data):
    assets, setups, runs, qc, batches = [data[k] for k in HEADERS]
    results = {"run_metrics": [], "batch_estimates": []}
    rates = {}
    where = "input"
    try:
        for where, a in assets.items():
            kind = pick(a, "kind", "iso print")
            number(a, "start_frame", integer=True)
            number(a, "frames", 1, integer=True)
            require(int(a["sample_rate"]) == 48000, "expected 48 kHz")
            require(int(a["channels"]) == (1 if kind == "iso" else 2), "expected mono ISO or stereo print")
            require(re.fullmatch("[a-fA-F0-9]{64}", a["source_sha256"]), "invalid source hash")
            for field in ("local_allowed", "external_allowed"):
                pick(a, field, "yes no pending")
        for where, s in setups.items():
            number(s, "cpu_cores", 1, integer=True)
            number(s, "ram_gib", 1)
            pick(s, "pipeline", "dry pxl_dsp dfn3 pxl_dfn3 other")
            if s["pipeline"] in ("dfn3", "pxl_dfn3") or s["weights_sha256"]:
                require(re.fullmatch("[a-fA-F0-9]{64}", s["weights_sha256"]), "weight hash required or invalid")
        for where, q in qc.items():
            require(where in runs, "QC refers to absent run")
            status = pick(q, "decision", "pass fail")
            number(q, "review_min")
            deltas = [number(q, k, integer=True, signed=True) for k in
                      ("length_delta_frames", "start_delta_frames", "measured_lag_frames")]
            flags = [pick(q, k, "yes no") for k in ("words_intact", "ambience_intact", "no_artifacts", "bwf_ok")]
            require(status != "pass" or (not any(deltas) and "no" not in flags), "QC pass contradicts checks")
        for where, run in runs.items():
            s = setups[run["setup_id"]]
            items = [assets[k] for k in keys(run, "asset_ids")]
            require(all(a["local_allowed"] == "yes" for a in items), "local rights not confirmed")
            timeline, iso, channels = duration(items)
            cache = pick(run, "cache", "cold warm replay")
            workers = number(run, "workers", 1, integer=True)
            wall = number(run, "wall_s")
            cpu = number(run, "cpu_total_s")
            require(wall > 0 and cpu > 0 and number(run, "peak_rss_mib") > 0, "wall, CPU and peak RSS must be positive")
            for k in ("setup_s", "read_s", "screening_s", "inference_s", "write_s"):
                if run[k]:
                    number(run, k)
            for k in ("windows_processed", "windows_skipped"):
                if run[k]:
                    number(run, k, integer=True)
            if run["difficult_unique_s"]:
                require(number(run, "difficult_unique_s") <= timeline * 3600 + 1e-6,
                        "unique difficult duration exceeds timeline")
            if run["inference_input_s"]:
                number(run, "inference_input_s")
            rate = timeline * 3600 / wall
            status = qc.get(where, {}).get("decision", "pending")
            results["run_metrics"].append([where, timeline, iso, channels, 1 / rate, rate, cpu / 3600, cpu / wall, status])
            # Only comparable, reviewed full-path runs may inform workload projections.
            valid = status == "pass" and cache == "warm" and s["pipeline"] != "dry"
            if s["pipeline"] in ("dfn3", "pxl_dfn3"):
                valid = valid and bool(run["inference_s"]) and float(run["inference_s"]) > 0
            if run["windows_processed"]:
                valid = valid and int(run["windows_processed"]) > 0
            if s["pipeline"] == "pxl_dfn3":
                valid = valid and bool(run["difficult_unique_s"]) and float(run["difficult_unique_s"]) > 0
            if run["inference_input_s"]:
                valid = valid and float(run["inference_input_s"]) > 0
            signature = (run["setup_id"], workers, tuple(sorted(keys(run, "asset_ids"))))
            rates[where] = (signature, valid, rate, cpu / 3600 / timeline, iso / timeline if iso else None)
        for where, b in batches.items():
            trials = [rates[k] for k in keys(b, "benchmark_run_ids")]
            require(len(trials) >= 3 and len({t[0] for t in trials}) == 1, "use >=3 repeats of one identical benchmark")
            require(all(t[1] for t in trials), "needs warm recomputed, processed, QC-passed runs")
            demand = number(b, "peak_timeline_h")
            budget = number(b, "deadline_h")
            extra = number(b, "other_critical_h")
            require(demand > 0 and budget > extra, "positive demand and available compute budget required")
            if b["manual_baseline_h"]:
                number(b, "manual_baseline_h")
            ratio = trials[0][4]
            if ratio is None:
                require(not b["peak_iso_h"], "stereo prints have no ISO-hour denominator")
            else:
                require(math.isclose(number(b, "peak_iso_h") / demand, ratio, rel_tol=0.001), "ISO density mismatch")
            speed = statistics.median(t[2] for t in trials)
            low = min(t[2] for t in trials)
            typical, slow = demand / speed, demand / low
            core_h = demand * statistics.median(t[3] for t in trials)
            results["batch_estimates"].append([where, speed, low, typical, slow, typical + extra,
                                                slow + extra, budget - typical - extra, core_h, demand / (budget - extra)])
    except (ValueError, KeyError) as exc:
        raise ValueError(f"{where}: {exc}") from exc
    return results


def write(folder, headers, rows):
    folder.mkdir(exist_ok=False, parents=True)
    for name, fields in headers.items():
        with (folder / (name + ".csv")).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            for values in rows.get(name, []):
                writer.writerow([format(v, ".12g") if isinstance(v, float) else v for v in values])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory with the five input CSVs")
    parser.add_argument("--out", type=Path, help="new directory for calculated tables; omit to validate only")
    args = parser.parse_args()
    try:
        data = {n: read(args.folder, n) for n in HEADERS}
        output = calculate(data)
        print(", ".join(f"{len(v)} {k}" for k, v in data.items()))
        if not data["runs"]:
            print("No runs recorded. Schema check only.")
        if args.out:
            write(args.out, OUTPUTS, output)
    except (ValueError, OSError, csv.Error, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
