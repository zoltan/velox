# Elastic encoded-input cache

The GPU cache retains immutable input above OSS `AsyncDataCache` and shares
a memory resource and arbitrator with query operators. Ordinary scans retain
Parquet byte ranges. Eligible decoded column scans retain the compressed cuDF
payload instead. Cache reclamation releases idle GPU input. Operator state
spilling requires separate support.

## Enablement

Install the CPU `AsyncDataCache` instance and call
`registerCudfMemoryResource(deviceCapacity)` before `registerCudf()`. Registration
owns the GPU input cache when the backend enables discardable reclamation.
Set `CudfConfig::kGpuInputCacheEnabled` (`cudf.gpu_input_cache_enabled`) to `false`
for CPU-only input caching. A previously installed explicit cache takes priority.

All GPU queries sharing this backend must use `attachCudfMemoryPool(queryCtx)`
before task creation. Registration does not attach query pools. The cache and
query pools share the device budget. An application-supplied backend must enable
discardable reclamation; registration preserves its policy and capacity.
Finish all readers and queries before `unregisterCudf()`, which releases the
registration-owned cache. Host footer inspection may precede query resource
attachment; the datasource retains file identity during that preparation.

BufferedInputDataSource uses an installed cache automatically when BufferedInput
has a host cache and the file has a retained immutable identity. Disabling the
installed cache leaves the existing batched copy path. An uncacheable source or
refused admission also uses that path. A file generation lease prevents reuse of
its numeric identity while GPU bytes are retained. The byte coordinates and
Parquet decoder padding form the remaining key contract.

### Compressed column residency

The cuDF Hive connector can cache decoded columns for immutable Parquet
files. Set `parquet.immutable-files=true` and
`cudf.hive.experimental-decoded-column-cache-enabled=true` on the connector.
The latter defaults to false and has a session override,
`cudf.hive.experimental_decoded_column_cache_enabled`. Keep the chunk and
pass limits at zero. Iceberg scans, nested columns and row-index reads
continue through the ordinary reader.

The reader uses the existing Hive `TableScan`. It prunes row groups for
each split, restores covered column ranges, and decodes the remaining
columns together. It packs unfiltered data with cuDF's `prepare_pack`
and `pack_into` using automatic compression. Applying predicates after
restoration lets later queries reuse the same columns with other filters.

The standalone TPC-H plans use double literals. Prepare immutable Parquet
input with decimal columns converted to doubles as described in the
[benchmark instructions](../benchmarks/README.md#data). To run Q6 three
times with a shared 28 GiB GPU budget, use the following command.

```sh
./velox_cudf_tpch_benchmark --data_path=/path/to/tpch/sf100 --data_format=parquet \
  --run_query_verbose=6 --num_drivers=1 --num_repeats=3 --include_custom_stats \
  --gpu_input_cache --gpu_capacity_bytes=30064771072 --cache_gb=40 \
  --cudf_decoded_column_cache
```

The benchmark sets both Hive properties for `--cudf_decoded_column_cache`.
Omit that flag to cache ordinary Parquet byte ranges. Omit
`--gpu_input_cache` to restore packed columns from pinned host memory.

The Hive split reader suppresses device admission of raw ranges for eligible
packed scans. Each immutable packed chunk has a process-unique GPU key. The
host index maps file identity, column, reader options and row ranges to
chunks. It retains the cuDF metadata and the pinned backing payload. After
`pack_into`, the cache copies the actual compressed bytes from the device
scratch buffer into a right-sized device entry. The scratch allocation uses
cuDF's worst-case size and can be substantially larger than the payload.

The pinned payload pool is separate from the host `AsyncDataCache`. It
grows on demand up to 70 GiB by default. Set a different limit with
`CudfDecodedColumnCache::configureMaxPinnedBytes` before first use. The
backing copies live for the process lifetime. Ranges that cannot be
admitted are read from Parquet again on the next miss.

With GPU caching enabled, prepared splits retain host references.
At unpack time the reader leases each payload on the consumer stream and
passes its device address directly to `materialize`. A miss refills from
the pinned backing copy.
If cache admission fails, a query temporary holds the upload. Both paths
count toward `h2d_bytes` in the benchmark's cumulative `Packed cache` output.
`restored_bytes` includes resident hits. These counters exclude Parquet reads,
cuDF metadata and unrelated operator transfers.

### Reclamation

Each lease records CUDA completion before releasing its pin. The last lease
release appends the entry to its shard's idle list with a new sequence number.
Eviction compares the oldest idle entries across all 16 shards, rechecks each
candidate under one shard lock and skips entries in use. A cutoff at the
start of each eviction bounds the work under concurrent access. The cache
waits for consumer completion outside the shard locks before freeing storage.
Cache fills use spare capacity and never spill or abort query state.

Logical capacity pressure uses SharedArbitrator's discardable-first policy.
An operator allocation that encounters a physical RMM allocation failure can
also request cache-only reclamation and retry. This path drains concurrent
reclamation, recognizes that physical release may receive no capacity credit,
and bounds its retry batches. Admission does not use this recovery path.

A budget must accommodate live operator state, pinned input, and reservation
rounding. An elastic cache cannot release bytes that a decoder is still reading.
Once discardable entries are exhausted, ordinary arbitration behavior applies;
operator-state spilling requires its own implementation.

## Validation

`velox_cudf_gpu_input_cache_test` exercises device pointer reuse, padding, retained
identity, concurrent fills/evictions, logical pressure and a bounded physical RMM
pool. Set `VELOX_GPU_CACHE_FULL_CAPACITY_TEST=1` on an idle 96 GiB GPU to exercise
an actual 90 GiB shared budget. The test reports live allocation peak and device
memory delta. The opt-in test allocates tens of GiB and is unsuitable for shared
CI GPUs.

`velox_cudf_gpu_encoded_cache_exception_test` isolates allocation and CUDA event
failure injection. `velox_cudf_memory_resource_test` includes rollback, pinned
cache, concurrent reclaim and retained-capacity controls. The standalone cuDF
Parquet accepted-read cleanup fix is a dependency for cancellation safety;
`velox_cudf_read_failure_test` and `velox_cudf_copy_failure_test` reproduce the
failure on the unmodified cuDF pin. Keep that cuDF source change separate when
submitting the Velox branches.

The saved-plan benchmark accepts `--suite_passes`, `--suite_queries`, and
`--suite_output` to run queries with shared process caches. Set
`--gpu_capacity_bytes` to attach accounting and `--gpu_input_cache` to install the
cache. `--suite_memory` reports actual live RMM allocation peaks in a separate
measurement run. Query time includes cursor creation, reads, execution and
completion, and excludes plan loading and JSON result serialization. Results
include column names because stripping a PartitionedOutput root can change their
order relative to SQL output. Validate names and values against the saved output
schema, preserving row multiplicities.

## Cold reads and pressure

The datasource reserves all ranges before submitting reads. Adjacent cache
misses share a host read up to 16 MiB; a single larger requested range remains
indivisible. Independent groups are submitted to the IO executor before
returning a pending batch. Same-batch duplicates share their reservation. A
reservation still being filled by another batch is bypassed, so that producer's
read failure cannot fail an unrelated query.

Cached and uncached uploads share one completion-retirement service. Each read
records an event immediately after its copies and transfers its host buffer to
a dedicated polling thread. Neither the driver nor an IO worker waits for normal
upload retirement. The poller checks each stream's oldest pending event and drains its ready
prefix. New uploads join the next 1 ms poll instead of waking an active poller.
Each owner is checked independently because concurrent submissions can enqueue
owners in a different order from event recording. An incomplete stream
does not prevent observing completion on another stream. Buffer destruction runs
outside the queue lock and outside CUDA callbacks; destructors may call CUDA.
Completed events return to the submitting thread's pool, which retains at most
64 idle handles. In-flight uploads keep that pool alive after its thread exits.
An event is reused only after completion has been established.

Host allocations must remain valid until copy completion whether their memory is
pageable or pinned. This contract also supports readers that retain pinned cache
leases; it does not require another staging copy or change the host cache. On
exceptional handoff failure the owner drains synchronously. If CUDA cannot
establish completion, cleanup retains the host allocation rather than freeing
potential DMA input. `unregisterCudf()` drains pending uploads before releasing
cuDF resources. Reader submissions must already have stopped, as required for
resource teardown. The worker starts lazily on the next read after registration;
its static destructor is only a fallback for callers that omit unregister.

The batch drains every accepted read on failure or abandonment. A rejected
submission discards unpublished destinations after accepted work completes.
Successful groups remain cached for retry.

When admission is refused, the cache may evict its own idle entries and retry
once. Global query waiters take priority over new cache admissions. Pinned
entries remain valid. Discardable pools are never arbitration abort victims;
if an explicit abort or a reclaim exception aborts the cache, admission is
disabled, idle entries are released, and future reads use the normal copy path.
Physical allocation recovery has separate request, duration and capacity
counters in `SharedArbitrator::discardableRecoveryStats()`.

## cuDF failure regression dependency

`VELOX_CUDF_TEST_READ_COMPLETION_FIX` defaults to `OFF`. Enable it only when
building against cuDF with the accepted-read completion fix; it registers the
isolated read/copy failure regression executables. The current pinned cuDF fails
these tests. The gate keeps default CI honest; it does not remove the cache's
cuDF dependency for cancellation and exceptional read completion. Production
cache deployment must include that fix until the dependency pin contains it.

## Relationship to the host cache

This is a device-resident reuse layer above OSS `AsyncDataCache`. Device input
needs contiguous allocations and CUDA stream completion to govern reclamation.
The host cache keeps its own statistics, TTL and SSD policy. Evicting a GPU entry
only releases its device allocation. BufferedInput reconstructs file ranges
from host cache or storage. The packed column cache uses its pinned backup.
Operator spilling is independent of both paths.
The memory library depends on `velox_exec` for driver suspension hooks; it sits
below cuDF readers and operators, not below all of Velox execution.

### Host upload storage

The OSS datasource accounts contiguous staging buffers through BufferedInput's
external-allocation API and retains that pool with each buffer. CPU staging
counts toward the query's CPU memory limit, independently of GPU caching. The existing
vector allocation path is preserved. Both pinned buffers supplied
by another datasource and these pageable buffers remain alive until the recorded
copy event completes. CUDA's asynchronous pageable-copy contract does not promise
source completion at API return. This is independent of GPU input caching.
Already-accounted host cache pins returned by an override incur no second charge.

CUDA 12.8 introduces `cudaMemcpyBatchAsync` with
`cudaMemcpySrcAccessOrderDuringApiCall`; its signature changes in CUDA 13. An
RTX PRO 6000/CUDA 13 experiment found explicit source completion slower for
1 MiB and 16 MiB transfers, so the production path retains event-based completion.
This also preserves asynchronous copies from internal pinned host caches.

### Staging arbitration and read completion

An OSS staging allocation can enter CPU arbitration from an IO executor thread.
A driver draining that read must acknowledge task pause; otherwise reclaiming
its own query waits for a driver that is waiting for the allocation. cuDF read
submission and completion now suspend the current driver around blocking work,
including failed submissions, destruction of abandoned batches, and cancellation.
No driver context means no suspension. Nested scopes reuse the outer suspension.

Task suspension has an explicit cleanup option for already-terminated drivers.
It updates the running-thread count while mandatory asynchronous cleanup drains,
then restores the count when the driver leaves suspension. Ordinary suspension
still reports termination. Tests cover the old termination behavior and a pause
that completes only after the cleanup suspension acknowledges it.

This avoids reserving all requested ranges before submitting a batch: warm hits
need no staging, and internal host_read overrides may return already-accounted
pinned buffers. Actual OSS staging remains charged to the query pool, and its
CPU limit can reject a request. Retaining the prior untracked-allocation behavior
would hide memory, rather than preserve a valid memory limit.

The regression uses a 32 MiB arbitrator, a query holding 24 MiB, and a 16 MiB
pending read. Its reclaimer pauses the reading task and releases the held bytes.
It fails before suspension, and also exposes cancellation if cleanup suspension
is omitted. Cached and uncached reads pass explicit wait, abandonment, and
cancellation cases; staging charges return to zero after upload retirement.
