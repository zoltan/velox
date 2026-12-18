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

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

class PinnedHostAllocation;

/// An immutable decoded column range serialized into CUDA-pinned host memory.
class PinnedColumnChunk {
 public:
  int64_t firstRow() const {
    return firstRow_;
  }

  int64_t lastRow() const {
    return lastRow_;
  }

  size_t packedSize() const;

  const void* pinnedData() const;

 private:
  friend class CudfDecodedColumnCache;

  int64_t firstRow_;
  int64_t lastRow_;
  // One process-unique identity per immutable payload and its metadata.
  // The column index owns this identity, never a long-lived GPU lease.
  std::string gpuKey_;
  std::vector<uint8_t> metadata_;
  std::shared_ptr<const PinnedHostAllocation> data_;
};

struct CoveredColumnRange {
  std::shared_ptr<const PinnedColumnChunk> chunk;
  int64_t firstRow;
  int64_t lastRow;
};

/// Immutable footer and absolute row offsets shared by readers of one file.
struct CachedParquetFileMetadata {
  std::shared_ptr<const cudf::io::parquet::FileMetaData> parquetMetadata;
  std::vector<int64_t> rowOffsets;
};

/// Experimental process-lifetime cache for decoded Parquet column ranges.
///
/// Pinned host memory backs immutable packed columns. The optional GPU input
/// cache retains the same payloads until query pressure evicts them. A request
/// may span multiple overlapping entries as long as their union has no gaps.
class CudfDecodedColumnCache {
 public:
  static constexpr uint64_t kMaxPinnedBytes = 70ULL << 30;
  struct Stats {
    uint64_t maxPinnedBytes{0};
    uint64_t pinnedBytes{0};
    uint64_t insertedUncompressedBytes{0};
    uint64_t restoreCalls{0};
    uint64_t restoredStoredBytes{0};
    uint64_t deviceInsertBytes{0};
    uint64_t deviceHits{0};
    uint64_t deviceHitBytes{0};
    uint64_t deviceRefillBytes{0};
    uint64_t hostToDeviceBytes{0};
  };

  struct FileKey {
    std::string connectorId;
    std::string filePath;
    std::optional<int64_t> size;
    std::optional<int64_t> modificationTime;

    bool operator==(const FileKey&) const = default;
  };

  /// Column identity excluding row range. Row ranges are stored independently
  /// so differently chunked scans can reuse one another.
  struct ColumnKey {
    FileKey file;
    int deviceId;
    std::string columnName;
    std::string veloxType;
    cudf::type_id timestampType;
    bool usePandasMetadata;
    bool useArrowSchema;
    bool allowMismatchedSchemas;
    bool caseSensitive;

    bool operator==(const ColumnKey&) const = default;
  };

  /// All source-row intervals needed to assemble one output column. Keeping
  /// the intervals together lets cache restoration pipeline chunks across the
  /// complete file projection instead of materializing one column at a time.
  struct ColumnRangeRequest {
    ColumnKey key;
    std::vector<std::pair<int64_t, int64_t>> ranges;
    // The caller can evaluate a filter directly on an unsliced dictionary.
    bool allowDictionary{false};
  };

  using ParquetMetadataPtr =
      std::shared_ptr<const cudf::io::parquet::FileMetaData>;
  using MetadataPtr = std::shared_ptr<const CachedParquetFileMetadata>;
  using ColumnRangePtr = std::shared_ptr<const PinnedColumnChunk>;

  static CudfDecodedColumnCache& instance();

  /// Overrides the process-lifetime pinned pool limit before instance() is
  /// first called. The experimental cache retains a 70 GiB default.
  static void configureMaxPinnedBytes(uint64_t maxPinnedBytes);

  MetadataPtr findMetadata(const FileKey& key) const;
  MetadataPtr insertMetadataIfAbsent(FileKey key, ParquetMetadataPtr metadata);

  /// Returns a gap-free, ordered coverage of [firstRow, lastRow), or nullopt.
  std::optional<std::vector<CoveredColumnRange>> findColumnRanges(
      const ColumnKey& key,
      int64_t firstRow,
      int64_t lastRow) const;

  bool containsColumnRange(
      const ColumnKey& key,
      int64_t firstRow,
      int64_t lastRow) const;

  /// Packs and inserts [firstRow, lastRow). Returns false when the range is
  /// already covered or when admitting it would exceed the configured pinned
  /// pool limit. Allocation failure is treated as non-admission, not query
  /// failure.
  bool insertColumnRangeIfAbsent(
      ColumnKey key,
      int64_t firstRow,
      int64_t lastRow,
      cudf::column_view column,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref tempMr);

  struct PendingRead;

  /// Resolve coverage, returning nullptr for a gap. Acquire GPU input leases
  /// only at materialization so queued splits cannot pin the working set.
  /// Without a GPU cache, prefetch from host within the staging budget.
  std::shared_ptr<PendingRead> prepareRead(
      const std::vector<ColumnRangeRequest>& requests,
      cuda::stream_ref transferStream,
      rmm::device_async_resource_ref tempMr) const;

  /// Consume a prepared read on the split's compute stream.
  std::vector<std::unique_ptr<cudf::column>> materializeColumnRanges(
      std::shared_ptr<PendingRead> read,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref outputMr,
      rmm::device_async_resource_ref tempMr) const;

  Stats stats() const;

  /// Clears all entries for test isolation. Production code never calls this.
  void clearForTesting();

 private:
  struct Impl;

  CudfDecodedColumnCache();
  ~CudfDecodedColumnCache();

  std::unique_ptr<Impl> impl_;
};

} // namespace facebook::velox::cudf_velox::connector::hive
