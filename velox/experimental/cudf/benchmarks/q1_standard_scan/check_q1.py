# Copyright (c) Facebook, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import json
import math
import statistics
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("log")
p.add_argument("--input", choices=["original", "delta"], required=True)
p.add_argument("--reference", required=True)
p.add_argument("--output", required=True)
p.add_argument("--warmup", type=int, default=1)
p.add_argument("--check-only", action="store_true")
args = p.parse_args()
records = []
for line in Path(args.log).read_text().splitlines():
    try:
        records.append(json.loads(line))
    except json.JSONDecodeError:
        pass
passes = [r for r in records if r.get("event") == "query_pass"]
values = [r["values"] for r in records if r.get("event") == "query_result"]
refs = [json.loads(x) for x in Path(args.reference).read_text().splitlines()]
expected = next(r["groups"] for r in reversed(refs) if r.get("event") == "q1_result")
fields = [
    "l_returnflag",
    "l_linestatus",
    "sum_qty",
    "sum_base_price",
    "sum_disc_price",
    "sum_charge",
    "avg_qty",
    "avg_price",
    "avg_disc",
    "count_order",
]
actual = [dict(zip(fields, v, strict=True)) for v in values]
assert len(actual) == len(expected), (len(actual), len(expected))
worst = 0.0
for a, b in zip(actual, expected, strict=True):
    for k, v in b.items():
        if k in ["l_returnflag", "l_linestatus", "count_order"]:
            assert a[k] == v, (k, a[k], v)
        else:
            assert math.isfinite(a[k]) and math.isclose(
                a[k], v, rel_tol=1e-9, abs_tol=1e-7
            ), (k, a[k], v)
            worst = max(worst, abs(a[k] - v) / max(1, abs(v)))
assert passes and all(r["result_rows"] == len(expected) for r in passes)
if args.check_only:
    summary = {
        "correct": True,
        "max_relative_error": worst,
        "repeats": len(passes),
        "result_rows": len(expected),
        "query_results": actual,
    }
    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    raise SystemExit(0)
selected = passes[args.warmup :]
assert selected
meta = json.loads((Path(__file__).resolve().parent / "input-stats.json").read_text())[
    args.input
]
seconds = [r["seconds"] for r in selected]
summary = {
    "input": args.input,
    "correct": True,
    "max_relative_error": worst,
    "repeats": len(passes),
    "warmup_repeats": args.warmup,
    "measured_repeats": len(selected),
    "seconds": seconds,
    "median_seconds": statistics.median(seconds),
    "selected_encoded_bytes": meta["selected_encoded_bytes"],
    "median_encoded_GBps": statistics.median(
        meta["selected_encoded_bytes"] / s / 1e9 for s in seconds
    ),
    "rows": meta["rows"],
    "result_rows": len(expected),
    "query_results": actual,
    "last_run": passes[-1],
}
Path(args.output).write_text(json.dumps(summary, indent=2) + "\n")
print(
    json.dumps(
        {k: v for k, v in summary.items() if k not in ["last_run", "query_results"]},
        indent=2,
    )
)
