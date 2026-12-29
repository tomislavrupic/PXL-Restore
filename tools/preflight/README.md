# Local benchmark preflight

Validate timing and listening logs for a 48 kHz restoration run. This standalone Python 3.9+ tool reads five CSVs, counts synchronized tracks once per timeline and estimates batch duration. It uses only the standard library. All measurements come from your logs.

## Run

From this directory, check the templates and create a private working copy outside the checkout.

```sh
python3 -B test_recorder.py
work="$(mktemp -d)"
cp -R templates "$work/inputs"
python3 -B recorder.py "$work/inputs"
echo "$work/inputs"
```

Populate the copied files. Keep the UTF-8 header order. Join multiple IDs with `|` and use anonymous IDs such as `mic01`. Use a fresh output directory for each export.

```sh
python3 -B recorder.py "$work/inputs" --out "$work/results"
```

| File | What to record |
| --- | --- |
| assets.csv | One mono `iso` or stereo `print` per row. Give synchronized ISOs the same take ID, start frame and length. Use the SHA-256 of each original full stream and a consistent zero-based frame origin across excerpts. Set both permission fields to `yes`, `no` or `pending`. A run requires local permission. |
| setups.csv | Frozen software, hardware and settings. Choose `dry`, `pxl_dsp`, `dfn3`, `pxl_dfn3` or `other`. Both DFN3 paths require the weight hash. |
| runs.csv | One timed job, including concurrent tracks. Record wall seconds, aggregate CPU seconds, peak RSS in MiB, worker count and `cold`, `warm` or `replay`. Leave unmeasured optional stage fields empty. |
| qc.csv | One completed review per run. A `pass` requires all four checks marked `yes` and zero length, start and lag differences in frames. Otherwise mark `fail` or omit unfinished reviews. |
| batches.csv | Optional projections. Reference at least three reviewed warm runs with identical assets, setup and worker count. Use matching ISO density. Leave ISO hours blank for stereo prints. |

Keep unused tables at header only. Record each repeat as a separate job. Overlapping ranges of the same original stream within a job are rejected.

## Read the results

`run_metrics.csv` reports wall time divided by unique timeline duration, its reciprocal, channel hours and CPU use. For example, two synchronized one-hour ISOs processed together in 30 minutes yield a real-time factor of 0.5 and throughput of 2×.

`batch_estimates.csv` uses median and slowest observed qualifying speeds and adds the other critical-path hours once. Positive median slack indicates spare time. The calculator cannot verify audio quality, permissions or source identities independently.
