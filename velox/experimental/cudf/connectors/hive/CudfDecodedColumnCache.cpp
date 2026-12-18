/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/connectors/hive/CudfDecodedColumnCache.h"
#include "velox/experimental/cudf/exec/GpuInputCache.h"
#include "velox/experimental/cudf/exec/GpuInputCacheRegistry.h"

#include "velox/common/base/Exceptions.h"

#include <cudf/concatenate.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/reduction/distinct_count.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda/memory_pool>
#include <cuda_runtime_api.h>

#include <fmt/format.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <mutex>
#include <tuple>
#include <unordered_map>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

namespace pack = cudf::experimental;

template <typename T>
void hashCombine(size_t& seed, const T& value) {
  seed ^= std::hash<T>{}(value) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
}

struct FileKeyHash {
  size_t operator()(const CudfDecodedColumnCache::FileKey& key) const {
    size_t seed = 0;
    hashCombine(seed, key.connectorId);
    hashCombine(seed, key.filePath);
    hashCombine(seed, key.size);
    hashCombine(seed, key.modificationTime);
    return seed;
  }
};

struct ColumnKeyHash {
  size_t operator()(const CudfDecodedColumnCache::ColumnKey& key) const {
    size_t seed = FileKeyHash{}(key.file);
    hashCombine(seed, key.deviceId);
    hashCombine(seed, key.columnName);
    hashCombine(seed, key.veloxType);
    hashCombine(seed, static_cast<int>(key.timestampType));
    hashCombine(seed, key.usePandasMetadata);
    hashCombine(seed, key.useArrowSchema);
    hashCombine(seed, key.allowMismatchedSchemas);
    hashCombine(seed, key.caseSensitive);
    return seed;
  }
};

cuda::memory_pool_properties pinnedPoolProperties(uint64_t maxPinnedBytes) {
  cuda::memory_pool_properties properties;
  properties.release_threshold = maxPinnedBytes;
  properties.max_pool_size = maxPinnedBytes;
  return properties;
}

struct CacheConfiguration {
  std::mutex mutex;
  uint64_t maxPinnedBytes{CudfDecodedColumnCache::kMaxPinnedBytes};
  bool initialized{false};
};

CacheConfiguration& cacheConfiguration() {
  static auto* configuration = new CacheConfiguration();
  return *configuration;
}

uint64_t takeConfiguredMaxPinnedBytes() {
  auto& configuration = cacheConfiguration();
  std::lock_guard<std::mutex> lock(configuration.mutex);
  configuration.initialized = true;
  return configuration.maxPinnedBytes;
}

int currentNumaNode() {
  unsigned cpu = 0;
  unsigned node = 0;
  VELOX_CHECK_EQ(
      ::syscall(SYS_getcpu, &cpu, &node, nullptr),
      0,
      "Failed to determine the NUMA node for the decoded column cache");
  return static_cast<int>(node);
}

// Avoid building a full dictionary for unique strings such as comments.
// A sample only decides whether to try encoding. Check the actual key count
// before keeping the dictionary, as cardinality can change within a segment.
std::unique_ptr<cudf::column> tryDictionary(
    cudf::column_view strings,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  constexpr cudf::size_type kSampleRows = 4096;
  constexpr cudf::size_type kMaxKeys = 1 << 16;
  if (strings.size() > kSampleRows) {
    const auto sample = cudf::slice(strings, {0, kSampleRows}, stream).front();
    if (cudf::distinct_count(
            cudf::table_view{{sample}}, cudf::null_equality::EQUAL, stream) >
        kSampleRows / 4) {
      return nullptr;
    }
  }
  auto encoded = cudf::dictionary::encode(
      strings, cudf::data_type{cudf::type_id::INT32}, stream, {mr, mr});
  const auto keys = cudf::dictionary_column_view(encoded->view()).keys().size();
  if (keys > kMaxKeys || keys > std::max(1, strings.size() / 4)) {
    return nullptr;
  }
  return encoded;
}

class CachePipelineEvent {
 public:
  CachePipelineEvent() {
    CUDF_CUDA_TRY(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming));
  }

  ~CachePipelineEvent() {
    if (event_ != nullptr) {
      cudaEventDestroy(event_);
    }
  }

  CachePipelineEvent(const CachePipelineEvent&) = delete;
  CachePipelineEvent& operator=(const CachePipelineEvent&) = delete;

  void record(cuda::stream_ref stream) const {
    CUDF_CUDA_TRY(cudaEventRecord(event_, stream.get()));
  }

  void wait(cuda::stream_ref stream) const {
    CUDF_CUDA_TRY(cudaStreamWaitEvent(stream.get(), event_, 0));
  }

 private:
  cudaEvent_t event_{nullptr};
};

} // namespace

class PinnedHostAllocation {
 public:
  PinnedHostAllocation(
      cuda::pinned_memory_pool* pool,
      std::atomic<uint64_t>* allocatedBytes,
      size_t size)
      : pool_(pool),
        allocatedBytes_(allocatedBytes),
        data_(size ? pool->allocate_sync(size) : nullptr),
        size_(size) {}

  ~PinnedHostAllocation() {
    if (data_ != nullptr) {
      pool_->deallocate_sync(data_, size_);
      allocatedBytes_->fetch_sub(size_, std::memory_order_relaxed);
    }
  }

  void* data() const {
    return data_;
  }

  size_t size() const {
    return size_;
  }

 private:
  cuda::pinned_memory_pool* pool_;
  std::atomic<uint64_t>* allocatedBytes_;
  void* data_;
  size_t size_;
};

struct CudfDecodedColumnCache::Impl {
  explicit Impl(uint64_t maxPinnedBytes)
      : maxPinnedBytes(maxPinnedBytes),
        pinnedPool(currentNumaNode(), pinnedPoolProperties(maxPinnedBytes)) {}

  std::shared_ptr<const PinnedHostAllocation> allocate(size_t size) {
    auto current = allocatedBytes.load(std::memory_order_relaxed);
    do {
      if (size > maxPinnedBytes - current) {
        return nullptr;
      }
    } while (not allocatedBytes.compare_exchange_weak(
        current,
        current + size,
        std::memory_order_relaxed,
        std::memory_order_relaxed));

    try {
      return std::make_shared<const PinnedHostAllocation>(
          &pinnedPool, &allocatedBytes, size);
    } catch (const std::exception& error) {
      allocatedBytes.fetch_sub(size, std::memory_order_relaxed);
      LOG(WARNING) << "Skipping decoded column cache admission after pinned "
                      "allocation failed: "
                   << error.what();
      return nullptr;
    }
  }

  std::optional<std::vector<CoveredColumnRange>> findColumnRangesLocked(
      const ColumnKey& key,
      int64_t firstRow,
      int64_t lastRow) const {
    const auto it = columns.find(key);
    if (it == columns.end()) {
      return std::nullopt;
    }

    std::vector<CoveredColumnRange> result;
    auto cursor = firstRow;
    while (cursor < lastRow) {
      ColumnRangePtr best;
      for (const auto& chunk : it->second) {
        if (chunk->firstRow() > cursor) {
          break;
        }
        if (chunk->lastRow() > cursor and
            (not best or chunk->lastRow() > best->lastRow())) {
          best = chunk;
        }
      }
      if (not best) {
        return std::nullopt;
      }

      const auto coveredUntil = std::min(lastRow, best->lastRow());
      result.push_back({best, cursor, coveredUntil});
      cursor = coveredUntil;
    }
    return result;
  }

  mutable std::mutex mutex;
  const uint64_t maxPinnedBytes;

  cuda::pinned_memory_pool pinnedPool;
  std::atomic<uint64_t> allocatedBytes{0};
  std::atomic<uint64_t> prefetchBytes{0};
  std::atomic<uint64_t> insertedUncompressedBytes{0};
  std::atomic<uint64_t> restoreCalls{0};
  std::atomic<uint64_t> restoredStoredBytes{0};
  // Never reuse a generation, even across clearForTesting() and late evictions.
  uint64_t nextChunkId{0};
  std::atomic<uint64_t> deviceInsertBytes{0};
  std::atomic<uint64_t> deviceHits{0};
  std::atomic<uint64_t> deviceHitBytes{0};
  std::atomic<uint64_t> deviceRefillBytes{0};
  std::atomic<uint64_t> hostToDeviceBytes{0};
  std::unordered_map<FileKey, MetadataPtr, FileKeyHash> metadata;
  std::unordered_map<ColumnKey, std::vector<ColumnRangePtr>, ColumnKeyHash>
      columns;
};

size_t PinnedColumnChunk::packedSize() const {
  return data_->size();
}

const void* PinnedColumnChunk::pinnedData() const {
  return data_->data();
}

CudfDecodedColumnCache::CudfDecodedColumnCache()
    : impl_(std::make_unique<Impl>(takeConfiguredMaxPinnedBytes())) {}

CudfDecodedColumnCache::~CudfDecodedColumnCache() = default;

CudfDecodedColumnCache& CudfDecodedColumnCache::instance() {
  // Keep the pinned backing pool alive through CUDA static teardown.
  static auto* cache = new CudfDecodedColumnCache();
  return *cache;
}

void CudfDecodedColumnCache::configureMaxPinnedBytes(uint64_t maxPinnedBytes) {
  VELOX_USER_CHECK_GT(
      maxPinnedBytes, 0, "Decoded column cache limit must be positive");
  auto& configuration = cacheConfiguration();
  std::lock_guard<std::mutex> lock(configuration.mutex);
  VELOX_USER_CHECK(
      not configuration.initialized,
      "Decoded column cache limit must be configured before first use");
  configuration.maxPinnedBytes = maxPinnedBytes;
}

CudfDecodedColumnCache::MetadataPtr CudfDecodedColumnCache::findMetadata(
    const FileKey& key) const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  const auto it = impl_->metadata.find(key);
  return it == impl_->metadata.end() ? nullptr : it->second;
}

CudfDecodedColumnCache::MetadataPtr
CudfDecodedColumnCache::insertMetadataIfAbsent(
    FileKey key,
    ParquetMetadataPtr metadata) {
  VELOX_CHECK_NOT_NULL(metadata);
  auto candidate = std::make_shared<CachedParquetFileMetadata>();
  candidate->parquetMetadata = std::move(metadata);
  const auto numRowGroups = candidate->parquetMetadata->row_groups.size();
  candidate->rowOffsets.reserve(numRowGroups + 1);
  candidate->rowOffsets.push_back(0);
  for (const auto& rowGroup : candidate->parquetMetadata->row_groups) {
    VELOX_CHECK_GE(rowGroup.num_rows, 0);
    candidate->rowOffsets.push_back(
        candidate->rowOffsets.back() + rowGroup.num_rows);
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->metadata.try_emplace(std::move(key), std::move(candidate))
      .first->second;
}

std::optional<std::vector<CoveredColumnRange>>
CudfDecodedColumnCache::findColumnRanges(
    const ColumnKey& key,
    int64_t firstRow,
    int64_t lastRow) const {
  VELOX_CHECK_LT(firstRow, lastRow, "Decoded cache range must be non-empty");
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->findColumnRangesLocked(key, firstRow, lastRow);
}

bool CudfDecodedColumnCache::containsColumnRange(
    const ColumnKey& key,
    int64_t firstRow,
    int64_t lastRow) const {
  return findColumnRanges(key, firstRow, lastRow).has_value();
}

bool CudfDecodedColumnCache::insertColumnRangeIfAbsent(
    ColumnKey key,
    int64_t firstRow,
    int64_t lastRow,
    cudf::column_view column,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref tempMr) {
  VELOX_CHECK_LT(firstRow, lastRow, "Decoded cache range must be non-empty");
  VELOX_CHECK_EQ(
      lastRow - firstRow,
      column.size(),
      "Decoded cache range must match column size");
  if (containsColumnRange(key, firstRow, lastRow)) {
    return false;
  }

  // Dictionary codes avoid transferring repeated string data. For
  // single-byte strings the code and dictionary can cost more than the text.
  std::unique_ptr<cudf::column> dictionary;
  if (column.type().id() == cudf::type_id::STRING &&
      cudf::strings_column_view(column).chars_size(stream) > column.size()) {
    dictionary = tryDictionary(column, stream, tempMr);
    if (dictionary) {
      column = dictionary->view();
    }
  }

  // The plan gives an upper bound. Admit only the actual payload, and
  // publish after the asynchronous copy completes so other streams can use it.
  auto plan = pack::prepare_pack(
      cudf::table_view{{column}},
      {.compression = pack::pack_compression::automatic},
      stream,
      {tempMr, tempMr});
  const auto sizes = plan.sizes();
  rmm::device_buffer buffer(sizes.payload_bytes, stream, tempMr);
  auto result = pack::pack_into(
      plan,
      {static_cast<uint8_t*>(buffer.data()), buffer.size()},
      {tempMr, tempMr});
  auto allocation = impl_->allocate(result.payload_bytes);
  if (!allocation) {
    return false;
  }
  if (result.payload_bytes != 0) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        allocation->data(),
        buffer.data(),
        result.payload_bytes,
        cudaMemcpyDeviceToHost,
        stream.get()));
    stream.sync();
  }
  auto candidate = std::make_shared<PinnedColumnChunk>();
  candidate->firstRow_ = firstRow;
  candidate->lastRow_ = lastRow;
  candidate->metadata_ = std::move(result.metadata);
  candidate->data_ = std::move(allocation);
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->findColumnRangesLocked(key, firstRow, lastRow)) {
      return false;
    }
    candidate->gpuKey_ = fmt::format("packed:{}", impl_->nextChunkId++);
    auto& chunks = impl_->columns[std::move(key)];
    chunks.push_back(candidate);
    std::sort(
        chunks.begin(), chunks.end(), [](const auto& left, const auto& right) {
          return std::tie(left->firstRow_, left->lastRow_) <
              std::tie(right->firstRow_, right->lastRow_);
        });
  }

  // pack_into requires an upper-bound buffer. Retain only the actual
  // compressed bytes. The temporary and this copy share a stream. Publish
  // the immutable host backing first so a concurrent reader can fill from
  // it too. Never enter memory arbitration under the column index mutex.
  if (auto gpu = gpuInputCache(); gpu && result.payload_bytes != 0) {
    gpu->getOrFill(
        candidate->gpuKey_, result.payload_bytes, stream.get(), [&](void* dst) {
          CUDF_CUDA_TRY(cudaMemcpyAsync(
              dst,
              buffer.data(),
              result.payload_bytes,
              cudaMemcpyDeviceToDevice,
              stream.get()));
          impl_->deviceInsertBytes += result.payload_bytes;
        });
  }
  impl_->insertedUncompressedBytes.fetch_add(
      sizes.uncompressed_payload_bytes, std::memory_order_relaxed);
  return true;
}

struct CudfDecodedColumnCache::PendingRead {
  struct Piece {
    size_t requestIndex;
    CoveredColumnRange range;
    bool allowDictionary;
  };

  struct Transfer {
    rmm::device_buffer storedData;
    CachePipelineEvent ready;

    void copy(
        Impl& stats,
        const PinnedColumnChunk& chunk,
        cuda::stream_ref stream,
        rmm::device_async_resource_ref mr) {
      storedData = rmm::device_buffer(chunk.packedSize(), stream, mr);
      if (chunk.packedSize() != 0) {
        CUDF_CUDA_TRY(cudaMemcpyAsync(
            storedData.data(),
            chunk.pinnedData(),
            chunk.packedSize(),
            cudaMemcpyHostToDevice,
            stream.get()));
        stats.hostToDeviceBytes += chunk.packedSize();
      }
      ready.record(stream);
    }
  };

  explicit PendingRead(cuda::stream_ref stream, std::atomic<uint64_t>& budget)
      : transferStream(stream), prefetchBytes(budget) {}

  ~PendingRead() {
    // A split can be abandoned without a call to next(). Unconsumed buffers
    // still have the transfer stream as their RMM deallocation stream.
    prefetchBytes.fetch_sub(reserved, std::memory_order_relaxed);
  }

  cuda::stream_ref transferStream;
  std::atomic<uint64_t>& prefetchBytes;
  uint64_t reserved{0};
  std::shared_ptr<GpuInputCache> gpu;
  std::vector<Piece> work;
  std::vector<size_t> pieceCounts;
  std::unique_ptr<Transfer[]> transfers;
};

std::shared_ptr<CudfDecodedColumnCache::PendingRead>
CudfDecodedColumnCache::prepareRead(
    const std::vector<ColumnRangeRequest>& requests,
    cuda::stream_ref transferStream,
    rmm::device_async_resource_ref tempMr) const {
  auto read =
      std::make_shared<PendingRead>(transferStream, impl_->prefetchBytes);
  read->pieceCounts.resize(requests.size());
  uint64_t bytes = 0;
  for (size_t i = 0; i < requests.size(); ++i) {
    for (const auto& [first, last] : requests[i].ranges) {
      auto coverage = findColumnRanges(requests[i].key, first, last);
      if (!coverage) {
        return nullptr;
      }
      read->pieceCounts[i] += coverage->size();
      for (auto& range : *coverage) {
        bytes += range.chunk->packedSize();
        read->work.push_back(
            {i, std::move(range), requests[i].allowDictionary});
      }
    }
  }

  read->gpu = gpuInputCache();
  if (read->gpu) {
    return read;
  }

  // Limit speculative, compressed input across all queued splits. Leave
  // device memory for outputs and downstream operators. Pool resources may
  // have reserved device memory already, so use total capacity for the cap.
  auto limit = rmm::available_device_memory().second / 4;
  auto used = impl_->prefetchBytes.load(std::memory_order_relaxed);
  do {
    if (used >= limit || bytes > limit - used) {
      return read;
    }
  } while (!impl_->prefetchBytes.compare_exchange_weak(
      used, used + bytes, std::memory_order_relaxed));
  read->reserved = bytes;
  try {
    read->transfers =
        std::make_unique<PendingRead::Transfer[]>(read->work.size());
    for (size_t i = 0; i < read->work.size(); ++i) {
      read->transfers[i].copy(
          *impl_, *read->work[i].range.chunk, transferStream, tempMr);
    }
  } catch (const std::bad_alloc&) {
    read->transfers.reset();
    impl_->prefetchBytes.fetch_sub(
        std::exchange(read->reserved, 0), std::memory_order_relaxed);
  }
  return read;
}

std::vector<std::unique_ptr<cudf::column>>
CudfDecodedColumnCache::materializeColumnRanges(
    std::shared_ptr<PendingRead> read,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref outputMr,
    rmm::device_async_resource_ref tempMr) const {
  const auto& work = read->work;
  const auto& pieceCounts = read->pieceCounts;
  std::vector<std::vector<std::unique_ptr<cudf::column>>> pieces(
      pieceCounts.size());
  const bool prefetched = read->transfers != nullptr;
  if (!read->gpu && !prefetched && !work.empty()) {
    read->transfers = std::make_unique<PendingRead::Transfer[]>(2);
    read->transfers[0].copy(
        *impl_, *work[0].range.chunk, read->transferStream, tempMr);
  }
  for (size_t workIndex = 0; workIndex < work.size(); ++workIndex) {
    const auto& item = work[workIndex];
    const auto& chunk = item.range.chunk;
    const auto bytes = chunk->packedSize();
    const bool full = item.range.firstRow == chunk->firstRow() &&
        item.range.lastRow == chunk->lastRow();
    const auto mr = pieceCounts[item.requestIndex] == 1 ? outputMr : tempMr;
    const auto materialize = [&](const void* data) {
      const pack::packed_data_view input{
          chunk->metadata_, {static_cast<const uint8_t*>(data), bytes}};
      return pack::materialize(input, stream, {full ? mr : tempMr, tempMr})
          ->release();
    };

    std::vector<std::unique_ptr<cudf::column>> restored;
    if (read->gpu && bytes != 0) {
      // The lease records consumer completion on this stream. Releasing it
      // right after unpack lets subsequent allocations reclaim the payload.
      bool refilled = false;
      auto lease = read->gpu->getOrFill(
          chunk->gpuKey_, bytes, stream.get(), [&](void* dst) {
            CUDF_CUDA_TRY(cudaMemcpyAsync(
                dst,
                chunk->pinnedData(),
                bytes,
                cudaMemcpyHostToDevice,
                stream.get()));
            refilled = true;
            impl_->deviceRefillBytes += bytes;
            impl_->hostToDeviceBytes += bytes;
          });
      if (lease) {
        if (!refilled) {
          ++impl_->deviceHits;
          impl_->deviceHitBytes += bytes;
        }
        restored = materialize(lease->data());
      } else {
        // Cache admission can be refused during arbitration. The query may
        // still allocate its own temporary and consume the backing bytes.
        rmm::device_buffer staging(bytes, stream, tempMr);
        CUDF_CUDA_TRY(cudaMemcpyAsync(
            staging.data(),
            chunk->pinnedData(),
            bytes,
            cudaMemcpyHostToDevice,
            stream.get()));
        impl_->hostToDeviceBytes += bytes;
        restored = materialize(staging.data());
      }
    } else if (read->gpu) {
      restored = materialize(nullptr);
    } else {
      if (!prefetched && workIndex + 1 < work.size()) {
        read->transfers[(workIndex + 1) % 2].copy(
            *impl_,
            *work[workIndex + 1].range.chunk,
            read->transferStream,
            tempMr);
      }
      auto& slot = read->transfers[prefetched ? workIndex : workIndex % 2];
      slot.ready.wait(stream);
      slot.storedData.set_stream(stream);
      restored = materialize(slot.storedData.data());
      slot.storedData = rmm::device_buffer{};
    }
    VELOX_CHECK_EQ(restored.size(), 1);
    auto piece = std::move(restored.front());
    if (piece->type().id() == cudf::type_id::DICTIONARY32 &&
        !(item.allowDictionary && full && pieceCounts[item.requestIndex] == 1 &&
          !piece->has_nulls())) {
      piece = cudf::dictionary::decode(
          cudf::dictionary_column_view(piece->view()),
          stream,
          {full ? mr : tempMr, tempMr});
    }
    if (!full) {
      const auto first = item.range.firstRow - chunk->firstRow();
      const auto last = item.range.lastRow - chunk->firstRow();
      auto views = cudf::slice(
          piece->view(),
          {static_cast<cudf::size_type>(first),
           static_cast<cudf::size_type>(last)},
          stream);
      piece = std::make_unique<cudf::column>(views.front(), stream, mr);
    }
    impl_->restoreCalls.fetch_add(1, std::memory_order_relaxed);
    impl_->restoredStoredBytes.fetch_add(
        chunk->packedSize(), std::memory_order_relaxed);
    pieces[item.requestIndex].push_back(std::move(piece));
  }

  std::vector<std::unique_ptr<cudf::column>> outputs;
  outputs.reserve(pieceCounts.size());
  for (auto& requestPieces : pieces) {
    VELOX_CHECK(not requestPieces.empty());
    if (requestPieces.size() == 1) {
      outputs.push_back(std::move(requestPieces.front()));
      continue;
    }
    std::vector<cudf::column_view> pieceViews;
    pieceViews.reserve(requestPieces.size());
    for (const auto& piece : requestPieces) {
      pieceViews.push_back(piece->view());
    }
    outputs.push_back(
        cudf::concatenate(pieceViews, stream, {outputMr, tempMr}));
  }
  return outputs;
}

CudfDecodedColumnCache::Stats CudfDecodedColumnCache::stats() const {
  return {
      impl_->maxPinnedBytes,
      impl_->allocatedBytes.load(),
      impl_->insertedUncompressedBytes.load(),
      impl_->restoreCalls.load(),
      impl_->restoredStoredBytes.load(),
      impl_->deviceInsertBytes.load(),
      impl_->deviceHits.load(),
      impl_->deviceHitBytes.load(),
      impl_->deviceRefillBytes.load(),
      impl_->hostToDeviceBytes.load()};
}

void CudfDecodedColumnCache::clearForTesting() {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->metadata.clear();
  impl_->columns.clear();
  impl_->insertedUncompressedBytes = 0;
  impl_->restoreCalls = 0;
  impl_->restoredStoredBytes = 0;
  impl_->deviceInsertBytes = 0;
  impl_->deviceHits = 0;
  impl_->deviceHitBytes = 0;
  impl_->deviceRefillBytes = 0;
  impl_->hostToDeviceBytes = 0;
}

} // namespace facebook::velox::cudf_velox::connector::hive
