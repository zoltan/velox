# Q1 partial aggregation through the standard TableScan

Experimental branch `zoltan/velox:bench/tpch-q1-standard-scan`, based on
`05d349e1e5ed0bd5017b9ea59d3b2193fb0cf0ae`. The implementation is opt-in and retains
the tested base rather than rebasing it during publication.

The benchmark lowers eligible scan/project/partial-aggregation plans before
creating drivers. The resulting plan uses ordinary `exec::TableScan` and the
existing `CudfHiveDataSource`:

```
TableScan [cuDF predicate + expressions + partial aggregation]
  -> CudfLocalPartition / LocalExchange
  -> CudfGroupbyFINAL -> CudfOrderBy -> CudfToVelox
```

A versioned connector handle carries the raw input schema, assignments, typed
expressions, predicates and partial output schema. The scan keeps its original
ID for split delivery. Each consuming data source reuses its compiled program
across splits, accumulates partials on GPU, then emits ordinary partial rows once
per split. The existing exchange and final aggregation consume those rows. There
is no new execution operator or core TableScan modification on this path.

cuDF supplies page preparation, decompression, AST row IR, cached runtime
compilation/linking, and UDF reduction for state merging. The custom coordinated
decoder reuses cuDF delta/RLE helpers, reconstructs matching rows across columns
in small register/shared-memory tiles, evaluates the expressions and writes
partial states. It avoids full decoded input and expression columns. This is
fusion of decoding and computation, not aggregation over unreconstructed deltas.

Unsupported plans retain their ordinary operators. Unsupported page layouts
fall back to decoded tables feeding the same aggregation session. Eligibility
checks run before updating batch aggregation state. The prototype declines
projection chains containing unused computed expressions to preserve observable
errors. Predicate handle identity is checked at construction for safe serde.
Consumed input rows are tracked independently of filtered output cardinality.

## Dependency and build

CMake pins the cuDF fork to
`6b78b3265169f9f1b52c50e255bfcd12102ee71f` on
[`bench/parquet-encoded-pages`](https://github.com/zoltan/cudf/tree/bench/parquet-encoded-pages),
with a GitHub tarball URL and SHA-256. This includes the prior dictionary-output
fix, scalar LTO reduction port and native Q1 benchmark. The new reader extension
exposes borrowed prepared pages and the next chunk's input-row count. No manual
patch to a downloaded dependency is required. RAPIDS-CMake and the Velox cuDF
call sites are updated for the pinned API version.

In an environment with the normal Velox/cuDF build prerequisites installed,
configure the GPU architecture for the target machine (120 in the measured run):

```sh
cmake -S . -B _build/oss-release \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DVELOX_ENABLE_CUDF=ON -DVELOX_ENABLE_PARQUET=ON \
  -DVELOX_ENABLE_TPCH_CONNECTOR=ON -DVELOX_ENABLE_BENCHMARKS=ON \
  -DVELOX_BUILD_TESTING=ON -DVELOX_CUDF_BUILD_AST_SUM_PROTOTYPE=ON
cmake --build _build/oss-release -j 6 --target \
  velox_cudf_tpch_benchmark velox_cudf_ast_sum_test \
  velox_cudf_table_scan_test velox_cudf_split_reader_test
```

Run those three test binaries under
`_build/oss-release/velox/experimental/cudf/tests/`.
The measured environment used CUDA 13.2 and GCC 14. Build and runtime library
paths depend on the environment. The codec fatbin is loaded from the build
location compiled into the connector; keep that build directory available.
Portable installation/packaging of the fragment remains future work.

## Input and benchmark

The data directory must contain `lineitem/` with the Parquet files. The tested
input has physical INT32 numeric/date columns with DELTA_BINARY_PACKED encoding,
dictionary string flags, V2 pages, no nulls and no compression. Prices are scaled
by 100; discount/tax are integer hundredths; quantity is an integer and shipdate
is epoch days. The benchmark's input adapter preserves the Q1 DOUBLE expression
semantics, including scaling, inside the timed query.

For the same SF1000 input:

```sh
q1=velox/experimental/cudf/benchmarks/q1_standard_scan
bash "$q1/run_q1.sh" _build/oss-release /path/to/data > q1.out
python3 "$q1/check_q1.py" q1.out --input delta \
  --reference "$q1/sf1000-reference.jsonl" --output q1-check.json
```

The checker uses the recorded SF1000 encoded-byte count for throughput. For a
different dataset, supply its own reference and use `--check-only` rather than
reporting bandwidth with the recorded numerator. Extra benchmark flags may be
passed after the two runner arguments. For example,
`--cudf_encoded_scan_prototype=false` uses decoded tables before reduction.
Input pinning is unchanged; these measurements use pageable-host staging.

## Results and evidence

Measured 2026-12-12 on an NVIDIA RTX PRO 6000 Blackwell Server Edition:

| Quantity | Result |
|---|---:|
| Input rows | 5,999,989,709 |
| Selected encoded column-chunk bytes | 43,084,134,146 |
| Median of six warm queries | 3.3675 seconds |
| Encoded-input end-to-end bandwidth | 12.79 GB/s |
| Maximum relative numeric error | 6.88e-11 |
| Fused batches per query | 120 |
| Output partial rows / batches | 240 / 60 |
| Final groups | 4 |

Seven queries ran, with the first excluded from timing. Configuration: four
drivers, eight I/O threads, 48 GiB host cache and 64 row groups per pass.
Wall time includes transfer, decode, Q1 computation, exchange, final aggregation,
sort and result consumption. It excludes JSON result printing and its separate
correctness query. The numerator is selected encoded Parquet bytes, not decoded
schema bytes or all-file bytes. This does not meet the 50 GB/s target.

The runtime C++ matches the validated implementation after canonical formatting
and removal of leading license headers. Publication adds the repository-required
formatting/headers, an immutable dependency pin and these artifacts.
[source-sha256.json](source-sha256.json) records both tested and published hashes.
The cuDF source archive was verified against all tracked files. This was not a
fresh full build of the publication checkout.

- [SF1000 checked result and counters](sf1000-check.json) and
  [raw query output](sf1000-query.out): exact keys/counts; floating values within
  1e-9 relative / 1e-7 absolute tolerance. All seven queries report correct raw
  rows and 120 encoded batches.
- [AST/scan tests](ast-tests-final.log): 21 passed.
- [TableScan tests](table-scan-tests.log): 64 passed; two multi-GPU tests skipped.
- [Split reader tests](split-reader-tests.log): three passed.
- [Memcheck](memcheck.log) and [synccheck](synccheck.log): five focused tests
  each; zero sanitizer errors.
- Mixed fixture: [reader filter](reader-check.json), [fused filter](fused-check.json)
  and [tiny chunks](chunked-check.json) all produce six correct groups. Each mode
  reports all 18,484 consumed input rows, including rejected rows.
- [Saved baseline check](baseline-isolated-check.json): the prior executable was
  checked with its original test build directory hidden, using the preserved
  hash-verified codec. That historical binary is not included in this branch.

## Supported scope

The encoded backend requires the seven known Q1 fields, non-null flat V2 pages,
physical INT32 delta numeric/date values, dictionary string flags with one-byte
entries (at most 16 keys), and matching page row ranges. Its group domain is
`{A,N,R} x {F,O}`. Predicate deferral accepts the recognized directly mapped
null-rejecting integer/date ranges, with no remaining expression. Positive
row-group batching enables the encoded path; chunked reads use decoded fallback.
GPU consumers complete before borrowed reader buffers are released.

This is not general aggregate pushdown. Arbitrary grouping domains, nullable or
nested inputs, differently aligned page boundaries, wider query topology and an
asynchronous page-ownership API remain work for a reusable upstream design.
