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
#include "velox/experimental/cudf/connectors/hive/BufferedInputDataSource.h"
#include "velox/experimental/cudf/connectors/hive/CudfSplitReader.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/SubfieldFiltersToAst.h"

#include "velox/common/caching/CacheTTLController.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/time/Timer.h"
#include "velox/connectors/common/BufferedInputBuilder.h"
#include "velox/connectors/hive/FileHandle.h"
#include "velox/connectors/hive/HiveConfig.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/connectors/hive/HiveDataSource.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/functions/lib/string/StringImpl.h"
#ifdef VELOX_ENABLE_ABFS
#include "velox/connectors/hive/storage_adapters/abfs/AbfsUtil.h"
#endif

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/experimental/hybrid_scan_multifile.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/text/byte_range_info.hpp>
#include <cudf/io/types.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda_runtime.h>
#include <nvtx3/nvtx3.hpp>

#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <system_error>
#include <tuple>
#include <utility>

namespace facebook::velox::cudf_velox::connector::hive {

using namespace facebook::velox::connector;
using namespace facebook::velox::connector::hive;

namespace {

// Checks whether the `path` uses an ABFS scheme
bool isAbfsPath([[maybe_unused]] const std::string_view path) {
#ifdef VELOX_ENABLE_ABFS
  return ::facebook::velox::filesystems::isAbfsFile(path);
#else
  return false;
#endif
}

// Rebuilds a struct/list column in-place after possibly transforming (e.g.,
// decimal-casting) its children.
template <typename TransformChildrenFn>
std::unique_ptr<cudf::column> rebuildWithTransformedChildren(
    std::unique_ptr<cudf::column> col,
    TransformChildrenFn&& transformFn) {
  auto const type = col->type();
  auto const size = col->size();
  auto const nullCount = col->null_count();
  auto contents = col->release();
  transformFn(contents.children);
  return std::make_unique<cudf::column>(
      type,
      size,
      std::move(*contents.data),
      std::move(*contents.null_mask),
      nullCount,
      std::move(contents.children));
}

// Recursively casts columns to the expected Velox type iff the column is:
//  - Decimal type but not the expected Velox type.
//  - Struct type: with any of its children being decimal type but not the
//  expected Velox type. Rebuilt in place with the casted children.
//  - List type: with its `child` being decimal type but not the expected Velox
//  type. Rebuilt in place with the casted children.
std::unique_ptr<cudf::column> castDecimalColumns(
    std::unique_ptr<cudf::column> col,
    const TypePtr& veloxType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // Decimal type (base case)
  if (veloxType->isDecimal()) {
    auto const targetType = veloxToCudfDataType(veloxType);
    if (col->type() != targetType) {
      return cudf::cast(col->view(), targetType, stream, mr);
    }
    return col;
  }

  // Struct type
  if (veloxType->kind() == TypeKind::ROW) {
    auto const& rowType = veloxType->asRow();
    auto const numChildren = static_cast<size_t>(col->num_children());
    VELOX_CHECK_EQ(
        numChildren,
        rowType.size(),
        "Scanned STRUCT column has {} fields but the expected schema has {}.",
        numChildren,
        rowType.size());
    return rebuildWithTransformedChildren(std::move(col), [&](auto& children) {
      for (size_t i = 0; i < numChildren; ++i) {
        children[i] = castDecimalColumns(
            std::move(children[i]), rowType.childAt(i), stream, mr);
      }
    });
  }

  // List type
  if (veloxType->kind() == TypeKind::ARRAY) {
    // A LIST column stores [offsets, child]; only the child may hold decimal
    // data.
    VELOX_CHECK_EQ(
        col->num_children(),
        2,
        "LIST column must have exactly 2 children: [offsets, child]");
    return rebuildWithTransformedChildren(std::move(col), [&](auto& children) {
      auto const childIdx = cudf::lists_column_view::child_column_index;
      children[childIdx] = castDecimalColumns(
          std::move(children[childIdx]), veloxType->childAt(0), stream, mr);
    });
  }

  return col;
}

} // namespace

std::unique_ptr<cudf::table> castDecimalColumnsToVeloxTypes(
    std::unique_ptr<cudf::table>&& table,
    std::span<const TypePtr> columnTypes,
    size_t numPrependedColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK_EQ(
      numPrependedColumns + columnTypes.size(),
      table->view().num_columns(),
      "Read column types must match the cuDF table width");
  auto columns = table->release();
  for (size_t i = 0; i < columnTypes.size(); ++i) {
    const auto columnIndex = numPrependedColumns + i;
    columns[columnIndex] = castDecimalColumns(
        std::move(columns[columnIndex]), columnTypes[i], stream, mr);
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

std::optional<cudf::type_id> constantTimestampType(
    const CudfHiveConfig& config,
    const config::ConfigBase* session) {
  const auto timestampType = config.timestampTypeSession(session).id();
  if (timestampType == cudf::type_id::TIMESTAMP_DAYS) {
    return std::nullopt;
  }
  return timestampType;
}

struct CudfSplitReader::DecodedFilter {
  size_t outputCount;
  const cudf::ast::expression* otherPredicate{nullptr};
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  std::vector<std::pair<size_t, const cudf::ast::expression*>> stringPredicates;

  std::unique_ptr<cudf::column> evaluateStrings(
      cudf::table_view input,
      std::unique_ptr<cudf::column> mask,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref tempMr,
      DecodedCacheStats& stats) const {
    for (const auto& [index, expr] : stringPredicates) {
      const auto column = input.column(index);
      std::unique_ptr<cudf::column> matches;
      if (column.type().id() == cudf::type_id::DICTIONARY32) {
        // The cache only exposes full, null-free dictionaries. Evaluate
        // each key once and gather the result by its per-row index.
        const cudf::dictionary_column_view dict(column);
        auto keyMask = cudf::compute_column(
            cudf::table_view{{dict.keys()}}, *expr, stream, {tempMr, tempMr});
        auto masks = cudf::gather(
                         cudf::table_view{{keyMask->view()}},
                         dict.indices(),
                         cudf::out_of_bounds_policy::DONT_CHECK,
                         stream,
                         {tempMr, tempMr})
                         ->release();
        matches = std::move(masks.front());
        ++stats.dictionaryFilters;
      } else {
        matches = cudf::compute_column(
            cudf::table_view{{column}}, *expr, stream, {tempMr, tempMr});
      }
      if (mask) {
        mask = cudf::binary_operation(
            mask->view(),
            matches->view(),
            cudf::binary_operator::NULL_LOGICAL_AND,
            cudf::data_type{cudf::type_id::BOOL8},
            stream,
            {tempMr, tempMr});
      } else {
        mask = std::move(matches);
      }
    }
    return mask;
  }

  std::unique_ptr<cudf::table> apply(
      cudf::table_view input,
      const cudf::ast::expression& combined,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref outputMr,
      rmm::device_async_resource_ref tempMr,
      DecodedCacheStats& stats) const {
    std::vector<cudf::column_view> views(input.begin(), input.end());
    bool hasDictionary = false;
    for (auto& view : views) {
      if (view.type().id() == cudf::type_id::DICTIONARY32) {
        view = cudf::dictionary_column_view(view).indices();
        hasDictionary = true;
      }
    }
    // Use the original combined predicate whenever it cannot see a dictionary
    // index in place of a string. All decimals have their logical width here.
    const bool split = hasDictionary && !stringPredicates.empty();
    const auto* predicate = split ? otherPredicate : &combined;
    std::unique_ptr<cudf::column> mask;
    if (predicate) {
      mask = cudf::compute_column(
          cudf::table_view(views), *predicate, stream, {tempMr, tempMr});
    }
    if (split) {
      mask = evaluateStrings(input, std::move(mask), stream, tempMr, stats);
    }
    views.resize(outputCount);
    auto kept = cudf::apply_retention_mask(
        cudf::table_view(views), mask->view(), stream, {outputMr, tempMr});
    if (!hasDictionary) {
      return kept;
    }
    // The input table owns the keys until the final gather has been submitted.
    // Only surviving rows of projected strings need to be expanded.
    auto selected = kept->release();
    for (size_t i = 0; i < outputCount; ++i) {
      if (input.column(i).type().id() == cudf::type_id::DICTIONARY32) {
        const cudf::dictionary_column_view dict(input.column(i));
        auto strings = cudf::gather(
                           cudf::table_view{{dict.keys()}},
                           selected[i]->view(),
                           cudf::out_of_bounds_policy::DONT_CHECK,
                           stream,
                           {outputMr, tempMr})
                           ->release();
        selected[i] = std::move(strings.front());
      }
    }
    return std::make_unique<cudf::table>(std::move(selected));
  }
};

void CudfSplitReader::setDecodedFilterProjection(
    size_t outputCount,
    const common::SubfieldFilters& filters) {
  if (!shouldUseDecodedColumnCache()) {
    return;
  }
  VELOX_CHECK_GT(outputCount, 0);
  VELOX_CHECK_LE(outputCount, readColumnNames_.size());
  decodedFilter_ = std::make_unique<DecodedFilter>();
  decodedFilter_->outputCount = outputCount;
  if (std::ranges::none_of(readColumnTypes_, [](const auto& type) {
        return type->isVarchar();
      })) {
    return;
  }
  // Split the conjunction into independent string predicates and a single
  // predicate on the remaining columns. Each dictionary has its own keys.
  common::SubfieldFilters others;
  for (const auto& [field, filter] : filters) {
    const auto index = outputType_->getChildIdx(field.toString());
    if (!readColumnTypes_[index]->isVarchar()) {
      others.emplace(field.clone(), filter->clone());
      continue;
    }
    const auto keyType = ROW({field.toString()}, {VARCHAR()});
    const auto& expression = createAstFromSubfieldFilter(
        field, *filter, decodedFilter_->tree, decodedFilter_->scalars, keyType);
    decodedFilter_->stringPredicates.emplace_back(index, &expression);
  }
  if (!others.empty() && !decodedFilter_->stringPredicates.empty()) {
    decodedFilter_->otherPredicate = &createAstFromSubfieldFilters(
        others, decodedFilter_->tree, decodedFilter_->scalars, outputType_);
  }
}

CudfSplitReader::CudfSplitReader(
    std::shared_ptr<CudfHiveConnectorSplit> split,
    std::shared_ptr<const HiveTableHandle> tableHandle,
    const RowTypePtr& outputType,
    const std::vector<std::string>& readColumnNames,
    FileHandleFactory* fileHandleFactory,
    folly::Executor* executor,
    const ConnectorQueryCtx* connectorQueryCtx,
    const std::shared_ptr<CudfHiveConfig>& cudfHiveConfig,
    const std::shared_ptr<io::IoStatistics>& ioStatistics,
    const std::shared_ptr<IoStats>& ioStats,
    const cudf::ast::expression* subfieldFilterAst)
    : NvtxHelper(
          nvtx3::rgb{80, 171, 241},
          std::nullopt,
          fmt::format("[split:{}]", split ? split->filePath : "unknown")),
      split_(std::move(split)),
      tableHandle_(std::move(tableHandle)),
      outputType_(outputType),
      readColumnNames_(readColumnNames),
      readColumnTypes_(outputType->children()),
      fileHandleFactory_(fileHandleFactory),
      executor_(executor),
      connectorQueryCtx_(connectorQueryCtx),
      ioStatistics_(ioStatistics),
      ioStats_(ioStats),
      cudfHiveConfig_(cudfHiveConfig),
      pool_(connectorQueryCtx->memoryPool()),
      baseReaderOpts_(pool_),
      subfieldFilterAst_(subfieldFilterAst),
      pushdownFilterExpr_(subfieldFilterAst) {
  VELOX_CHECK_GE(
      readColumnNames_.size(),
      readColumnTypes_.size(),
      "Read columns must include all output columns");
  if (readColumnNames_.size() > readColumnTypes_.size()) {
    const auto& dataColumns = tableHandle_->dataColumns();
    VELOX_CHECK_NOT_NULL(
        dataColumns,
        "Table schema is required to resolve filter-only column types");
    for (size_t i = readColumnTypes_.size(); i < readColumnNames_.size(); ++i) {
      readColumnTypes_.push_back(dataColumns->findChild(readColumnNames_[i]));
    }
  }
  VELOX_DCHECK_EQ(readColumnNames_.size(), readColumnTypes_.size());
  baseReaderOpts_.setDataIoStats(ioStatistics_);
  baseReaderOpts_.setMetadataIoStats(ioStatistics_);

  // The cuDF path doesn't use connector::hive::configureReaderOptions() to
  // apply configurations so load-quantum, max-coalesced-bytes and
  // max-coalesced-distance-bytes are applied here so a tuned load-quantum
  // reaches CachedBufferedInput.
  const ::facebook::velox::connector::hive::HiveConfig hiveConfig(
      cudfHiveConfig_->config());
  const auto* sessionProperties = connectorQueryCtx_->sessionProperties();
  baseReaderOpts_.setLoadQuantum(hiveConfig.loadQuantum(sessionProperties));
  baseReaderOpts_.setMaxCoalesceBytes(
      hiveConfig.maxCoalescedBytes(sessionProperties));
  baseReaderOpts_.setMaxCoalesceDistance(
      hiveConfig.maxCoalescedDistanceBytes(sessionProperties));
  caseInsensitiveColumnNames_ =
      hiveConfig.isFileColumnNamesReadAsLowerCase(sessionProperties);
}

void CudfSplitReader::setMemoryResources(
    cuda::mr::any_resource<cuda::mr::device_accessible> temp,
    cuda::mr::any_resource<cuda::mr::device_accessible> output) {
  VELOX_CHECK(
      !tempMemoryResource_ && !outputMemoryResource_ && !splitReader_ &&
          !passState_,
      "Memory resources must be set once, before split preparation");
  tempMemoryResource_ = std::move(temp);
  outputMemoryResource_ = std::move(output);
}

CudfSplitReader::~CudfSplitReader() {
  // A split abandoned before it is read, e.g. when the task is cancelled while
  // the preloader prepares it, can still have reads in flight or queued.
  if (passState_ == nullptr) {
    return;
  }
  try {
    releaseCurrentPassData();
  } catch (const std::exception& e) {
    // The data of a failed read is being dropped anyway, so the failure must
    // not propagate out of the destructor.
    LOG(ERROR) << fmt::format(
        "Failed to discard the reads of an abandoned split. Path: {}. Error: {}.",
        split_ != nullptr ? split_->filePath : "unknown",
        e.what());
  }
}

void CudfSplitReader::prepareSplitInternal(
    dwio::common::RuntimeStats& /*runtimeStats*/) {
  // Read file metadata and cache schema information
  cacheSchemaFromMetadata();

  // No columns to read (e.g. `count(*)`): take the row count from the footer.
  noColumnsToRead_ = readColumnNames_.empty();
  if (noColumnsToRead_) {
    VELOX_CHECK_NULL(
        pushdownFilter(),
        "A footer-derived row count cannot honor a pushed-down filter");
    return;
  }

  createCudfReader();
}

void CudfSplitReader::cacheSchemaFromMetadata() {
  fileMetaDatas();

  VELOX_CHECK_EQ(
      fileMetaDatas_.size(),
      1,
      "Expected a single parquet footer for the split's data file");
  const auto& meta = fileMetaDatas_.front();
  VELOX_CHECK(not meta.schema.empty(), "Parquet footer schema is empty");
  VELOX_CHECK_GE(meta.num_rows, 0, "Parquet footer reports negative row count");
  std::tie(baseReadOffset_, splitRowCount_) = computeSplitRowRange();

  const auto& root = meta.schema.front();
  fileColumnNames_.clear();
  fileColumnNames_.reserve(root.children_idx.size());
  for (const auto childIdx : root.children_idx) {
    VELOX_CHECK_LT(
        childIdx,
        meta.schema.size(),
        "Parquet schema child index out of range");
    const auto& name = meta.schema[childIdx].name;
    fileColumnNames_.insert(
        caseInsensitiveColumnNames_
            ? ::facebook::velox::functions::stringImpl::utf8StrToLowerCopy(name)
            : name);
  }
}

std::pair<std::size_t, std::size_t> CudfSplitReader::computeSplitRowRange()
    const {
  // Note: This function implements the same logic as cuDF's hybrid scan
  // reader's `filter_row_groups_with_byte_range()` API
  const auto rowGroupOffset = [](const auto& rowGroup) {
    if (rowGroup.file_offset.has_value()) {
      return rowGroup.file_offset.value();
    }
    if (rowGroup.columns.front().file_offset != 0) {
      return rowGroup.columns.front().file_offset;
    }
    const auto& column = rowGroup.columns.front().meta_data;
    return column.dictionary_page_offset != 0
        ? std::min(column.dictionary_page_offset, column.data_page_offset)
        : column.data_page_offset;
  };

  std::size_t startRow{0};
  std::size_t numRows{0};
  for (const auto& rowGroup : fileMetaDatas_.front().row_groups) {
    VELOX_CHECK(
        not rowGroup.columns.empty(),
        "Parquet footer reports a row group with no column chunks");
    const auto offset = rowGroupOffset(rowGroup);
    if (std::cmp_less(offset, split_->start)) {
      startRow += rowGroup.num_rows;
    } else if (offset - split_->start < split_->size()) {
      numRows += rowGroup.num_rows;
    }
  }
  return {startRow, numRows};
}

void CudfSplitReader::setPushdownFilter(const cudf::ast::expression* filter) {
  VELOX_CHECK_NOT_NULL(filter);
  pushdownFilterExpr_ = filter;
  hasSplitSpecificPushdownFilter_ = true;
}

void CudfSplitReader::prepareSplit(dwio::common::RuntimeStats& runtimeStats) {
  std::optional<ScopedCudfMemoryResources> memoryResources;
  if (tempMemoryResource_) {
    memoryResources.emplace(*tempMemoryResource_, *outputMemoryResource_);
  }
  stream_ = cudfGlobalStreamPool().get_stream();
  fileMetaDatas();
  // A split-specific predicate can arrive after the footer was cached. If
  // there is no logical predicate to apply on a hit, let Parquet filter the
  // rows. A footer hit may have skipped opening the data source entirely.
  if (decodedMetadata_ && !shouldUseDecodedColumnCache()) {
    decodedMetadata_.reset();
    setupCudfDataSource();
  }
  if (emptySplit_) {
    return;
  }
  prepareSplitInternal(runtimeStats);

  // Update runtime stats.
  if (isSplitSkipped()) {
    runtimeStats.skippedSplits++;
    // An unbounded length means the whole file, whose size the split does not
    // carry, so it contributes no byte count.
    if (split_->length != std::numeric_limits<uint64_t>::max()) {
      runtimeStats.skippedSplitBytes += static_cast<int64_t>(split_->length);
    }
  } else {
    runtimeStats.processedSplits++;
  }
}

std::optional<CudfSplitReader::TableChunk> CudfSplitReader::next(
    uint64_t /*size*/) {
  // Older cuDF decode APIs still allocate temporaries through the current MR.
  // Use the reader's resources even after adoption by a different source.
  std::optional<ScopedCudfMemoryResources> memoryResources;
  if (tempMemoryResource_) {
    memoryResources.emplace(*tempMemoryResource_, *outputMemoryResource_);
  }
  VELOX_NVTX_OPERATOR_FUNC_RANGE();

  // Record start time before reading chunk
  auto startTimeUs = SteadyTime::now<std::chrono::microseconds>();

  auto chunkOpt = readNextChunk();
  if (!chunkOpt.has_value()) {
    return std::nullopt;
  }

  TotalScanTimeCallbackData* callbackData =
      new TotalScanTimeCallbackData{startTimeUs, ioStatistics_};

  // Launch host callback to calculate timing when scan completes
  cudaLaunchHostFunc(
      stream_.get(), &CudfSplitReader::totalScanTimeCalculator, callbackData);

  return chunkOpt;
}

void CudfSplitReader::setConnectorQueryCtx(
    const ConnectorQueryCtx* connectorQueryCtx) {
  VELOX_CHECK_NOT_NULL(connectorQueryCtx);
  // A preloaded split can be adopted by a driver with a different memory pool.
  // Only the context pointer changes; 'pool_' and its buffers stay with the
  // pool that allocated them.
  connectorQueryCtx_ = connectorQueryCtx;
}

std::optional<CudfSplitReader::TableChunk> CudfSplitReader::readNextChunk() {
  if (noColumnsToRead_) {
    // A Velox vector holds at most `vector_size_t` rows, so the footer row
    // count of a larger split is returned over several tables.
    const auto numRows = std::min<std::size_t>(
        splitRowCount_,
        static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()));
    if (numRows == 0) {
      return std::nullopt;
    }
    splitRowCount_ -= numRows;
    return TableChunk{
        std::make_unique<cudf::table>(
            std::vector<std::unique_ptr<cudf::column>>{}),
        static_cast<vector_size_t>(numRows)};
  }

  VELOX_CHECK_NOT_NULL(splitReader_, "cuDF parquet reader not present");
  VELOX_CHECK_NOT_NULL(passState_, "Row group pass state not present");

  auto outputMr = determineCudfMemoryResource();

  if (passState_->currentPass >= passState_->passes.size()) {
    return std::nullopt;
  }

  if (decodedPass_) {
    return readDecodedPass();
  }
  if (not passState_->isChunkingSetup) {
    setupChunkingForCurrentPass(outputMr);
    VELOX_CHECK(
        splitReader_->has_next_table_chunk(),
        "cuDF row group pass did not produce a table chunk");
  }

  auto tableWithMetadata = splitReader_->materialize_all_columns_chunk();

  // This was the last chunk of the pass. Drop its fetch buffers and begin
  // I/O for the next pass while the caller consumes this table.
  if (not splitReader_->has_next_table_chunk()) {
    releaseCurrentPassData();
    passState_->isChunkingSetup = false;
    ++passState_->currentPass;
    if (passState_->currentPass < passState_->passes.size()) {
      startColumnChunkFetch();
    } else {
      passState_->passes.clear();
    }
  }

  auto table = castDecimalColumnsToVeloxTypes(
      std::move(tableWithMetadata.tbl),
      readColumnTypes_,
      prependRowIndex_ ? 1 : 0,
      stream_,
      outputMr);
  const auto numRows = table->num_rows();
  return TableChunk{std::move(table), numRows};
}

void CudfSplitReader::startColumnChunkFetch() {
  // Return if there's no passes or if the fetch is already started or if
  // the chunking is already setup.
  if (passState_ == nullptr or
      passState_->currentPass >= passState_->passes.size() or
      (decodedPass_ and decodedPass_->missingIndices.empty()) or
      static_cast<bool>(passState_->fetch) or passState_->isChunkingSetup) {
    return;
  }

  const auto& rowGroupIndices = passState_->passes[passState_->currentPass];

  // Byte ranges are flattened across sources; the source index map is only
  // needed once a reader spans multiple data sources.
  const auto columnChunkByteRanges =
      splitReader_
          ->all_column_chunks_byte_ranges(rowGroupIndices, readerOptions_)
          .first;

  nvtxRangePush("startColumnChunkFetch");
  passState_->fetch = fetchByteRangesAsync(
      dataSource_,
      columnChunkByteRanges,
      serializeIoRequests_,
      stream_,
      {tempMemoryResource(), tempMemoryResource()});
  nvtxRangePop();
}

std::vector<cudf::device_span<const uint8_t>>
CudfSplitReader::columnChunkViews() {
  // Retain the source-owned batch until the decoder has submitted its work.
  passState_->fetch.waitOn(stream_);

  std::vector<cudf::device_span<const uint8_t>> deviceViews;
  deviceViews.reserve(passState_->fetch.data.size());
  for (const auto& view : passState_->fetch.data) {
    deviceViews.emplace_back(view.data(), view.size());
  }
  return deviceViews;
}

void CudfSplitReader::setupChunkingForCurrentPass(
    rmm::device_async_resource_ref mr) {
  // No-op when the fetch was already started while preparing the split.
  startColumnChunkFetch();
  const auto deviceViews = columnChunkViews();
  splitReader_->setup_chunking_for_all_columns(
      chunkReadLimit_,
      passReadLimit_,
      passState_->passes[passState_->currentPass],
      deviceViews,
      readerOptions_,
      stream_,
      mr);

  passState_->isChunkingSetup = true;
}

void CudfSplitReader::releaseCurrentPassData() {
  // Queued or active reads can still write into the buffers being released.
  passState_->fetch.wait();
  passState_->fetch = {};
}

void CudfSplitReader::resetSplit() {
  if (passState_ != nullptr) {
    releaseCurrentPassData();
  }
  splitReader_.reset();
  passState_.reset();
  decodedMetadata_.reset();
  decodedPass_.reset();
  decodedCacheStats_ = {};
  dataSource_.reset();
  fileMetaDatas_.clear();
  pushdownFilterExpr_ = subfieldFilterAst_;
  hasSplitSpecificPushdownFilter_ = false;
  emptySplit_ = false;
  fileColumnNames_.clear();
  baseReadOffset_ = 0;
  splitRowCount_ = 0;
  readAllFileColumns_ = false;
  noColumnsToRead_ = false;
}

cudf::ast::expression const* CudfSplitReader::pushdownFilter() const {
  return pushdownFilterExpr_;
}

const cudf::ast::expression* CudfSplitReader::subfieldFilterAst() const {
  return subfieldFilterAst_;
}

bool CudfSplitReader::isSplitSkipped() const {
  return false;
}

bool CudfSplitReader::hasSplitSpecificPushdownFilter() const {
  return hasSplitSpecificPushdownFilter_;
}

namespace {

// Names the split's file for cuDF, with its size when the split carries one,
// so that a remote open skips the request for the size.
cudf::io::source_info makeSourceInfo(const CudfHiveConnectorSplit& split) {
  cudf::io::filepath_source source{.path = split.filePath};
  if (const auto fileSize = split.fileSize()) {
    source.size = static_cast<std::size_t>(*fileSize);
  }
  return cudf::io::source_info{
      std::vector<cudf::io::filepath_source>{std::move(source)}};
}

} // namespace

bool CudfSplitReader::ignoreMissingFiles() const {
  const HiveConfig hiveConfig(cudfHiveConfig_->config());
  return hiveConfig.ignoreMissingFiles(connectorQueryCtx_->sessionProperties());
}

void CudfSplitReader::markSplitEmpty() {
  emptySplit_ = true;
  dataSource_.reset();
  fileMetaDatas_.clear();
}

void CudfSplitReader::setupCudfDataSource() {
  if (dataSource_ or emptySplit_) {
    return;
  }

  const auto useBufferedInput = cudfHiveConfig_->useBufferedInputSession(
      connectorQueryCtx_->sessionProperties());

  VELOX_CHECK(
      not isAbfsPath(split_->filePath) or useBufferedInput,
      "ABFS blobs require buffered input data source. "
      "Set the session property '{}' (or connector property '{}') to 'true'. "
      "Blob Path: {}.",
      CudfHiveConfig::kUseBufferedInputSession,
      CudfHiveConfig::kUseBufferedInput,
      split_->filePath);

  const bool ignoreMissingFiles = this->ignoreMissingFiles();

  // Helper to create a KvikIO data source.
  auto makeKvikioDataSource = [&]() {
    try {
      dataSource_ = std::move(
          cudf::io::make_datasources(makeSourceInfo(*split_)).front());
    } catch (const std::system_error& e) {
      // KvikIO preserves errno for local opens only.
      // TODO: Ignore missing remote files once KvikIO reports them
      // distinctly.
      if (ignoreMissingFiles and
          e.code() == std::errc::no_such_file_or_directory) {
        markSplitEmpty();
        return;
      }
      throw;
    }
  };

  // Use KvikIO data source if we don't want to use the BufferedInput source
  if (not useBufferedInput) {
    VLOG(1) << fmt::format(
        "Using KvikIO data source for file: {}", split_->filePath);
    makeKvikioDataSource();
    return;
  }

  auto fileHandleCachePtr = FileHandleCachedPtr{};
  try {
    const auto fileHandleKey = FileHandleKey{
        .filename = split_->filePath,
        .tokenProvider = connectorQueryCtx_->fsTokenProvider()};
    auto fileProperties = split_->properties.value_or(FileProperties{});
    // The size can also come from the $file_size info column.
    fileProperties.fileSize = split_->fileSize();
    fileHandleCachePtr = fileHandleFactory_->generate(
        fileHandleKey, &fileProperties, ioStats_ ? ioStats_.get() : nullptr);
    VELOX_CHECK_NOT_NULL(fileHandleCachePtr.get());
  } catch (const VeloxRuntimeError& e) {
    if (ignoreMissingFiles) {
      if (e.errorCode() == error_code::kFileNotFound) {
        markSplitEmpty();
        return;
      }
      // Rethrow actual filesystem errors only. Unsupported paths may fall back
      // to KvikIO.
      if (filesystems::isPathSupportedByRegisteredFileSystems(
              split_->filePath)) {
        throw;
      }
    }
    // ABFS blobs can not fall back to KvikIO. Throw the original error.
    if (isAbfsPath(split_->filePath)) {
      VELOX_USER_FAIL(
          "Failed to generate file handle cache for ABFS blob. Ensure "
          "registerAbfsFileSystem() and registerAzureClientProvider() have "
          "been called and the connector config provides Azure credentials. "
          "Blob path: {}. Error: {}.",
          split_->filePath,
          e.what());
    }

    LOG(WARNING) << fmt::format(
        "Failed to generate file handle cache for file. Falling back to KvikIO. Path: {}",
        split_->filePath);
    makeKvikioDataSource();
    return;
  }

  // Here we keep adding new entries to CacheTTLController when new
  // fileHandles are generated, if CacheTTLController was created. Creator of
  // CacheTTLController needs to make sure a size control strategy was
  // available such as removing aged out entries.
  if (auto* cacheTTLController = cache::CacheTTLController::getInstance()) {
    cacheTTLController->addOpenFileInfo(fileHandleCachePtr->uuid.id());
  }

  auto bufferedInput =
      velox::connector::BufferedInputBuilder::getInstance()->create(
          *fileHandleCachePtr,
          baseReaderOpts_,
          connectorQueryCtx_,
          ioStatistics_,
          ioStats_,
          executor_);
  if (not bufferedInput) {
    // ABFS blobs can not fall back to KvikIO
    if (isAbfsPath(split_->filePath)) {
      VELOX_USER_FAIL(
          "Failed to create buffered input data source for the ABFS blob. Ensure that the registered "
          "BufferedInputBuilder is ABFS-aware. Blob path: {}.",
          split_->filePath);
    }

    LOG(WARNING) << fmt::format(
        "Failed to create buffered input data source for file. Falling back to the KvikIO. Path: {}",
        split_->filePath);
    makeKvikioDataSource();
    return;
  }
  dataSource_ = std::make_shared<BufferedInputDataSource>(
      std::move(bufferedInput),
      ioStats_,
      // Packed columns replace encoded file ranges in the GPU cache.
      // Host AsyncDataCache still serves ordinary Parquet reads on misses.
      baseReaderOpts_.cacheable() && !shouldUseDecodedColumnCache()
          ? std::make_shared<StringIdLease>(fileHandleCachePtr->uuid)
          : nullptr);
}

cudf::io::parquet_reader_options CudfSplitReader::baseParquetOptions() const {
  const auto* sessionProperties = connectorQueryCtx_->sessionProperties();

  return cudf::io::parquet_reader_options::builder()
      .use_pandas_metadata(
          cudfHiveConfig_->isUsePandasMetadataSession(sessionProperties))
      .use_arrow_schema(
          cudfHiveConfig_->isUseArrowSchemaSession(sessionProperties))
      .allow_mismatched_pq_schemas(
          cudfHiveConfig_->isAllowMismatchedCudfHiveSchemasSession(
              sessionProperties))
      .timestamp_type(cudfHiveConfig_->timestampTypeSession(sessionProperties))
      // cuDF currently only folds ASCII letters, unlike the CPU reader's
      // UTF-8 folding, so non-ASCII names (rare case) that differ in case
      // do not match.
      .case_sensitive_names(not caseInsensitiveColumnNames_)
      .build();
}

void CudfSplitReader::setupReaderOptions() {
  readerOptions_ = baseParquetOptions();

  // Set skip_bytes and num_bytes if available
  if (split_->start != 0) {
    readerOptions_.set_skip_bytes(split_->start);
  }
  if (split_->size() != std::numeric_limits<uint64_t>::max()) {
    readerOptions_.set_num_bytes(split_->size());
  }

  if (auto* filter = pushdownFilter(); filter != nullptr) {
    readerOptions_.set_filter(*filter);
  }

  // Skip column selection when reading every file column in file order
  if (not readAllFileColumns_) {
    readerOptions_.set_column_names(readColumnNames_);
  }

  if (prependRowIndex_) {
    readerOptions_.enable_prepend_row_index_column(true);
  }
}

rmm::device_async_resource_ref CudfSplitReader::determineCudfMemoryResource()
    const {
  return outputMemoryResource();
}

const std::vector<cudf::io::parquet::FileMetaData>&
CudfSplitReader::fileMetaDatas() {
  if (not fileMetaDatas_.empty()) {
    return fileMetaDatas_;
  }

  const bool useCache = shouldUseDecodedColumnCache();
  if (useCache) {
    decodedMetadata_ = Cache::instance().findMetadata(decodedFileKey());
    if (decodedMetadata_) {
      // The multifile reader takes ownership of its footer. Row-group
      // selection still runs for every split with the current predicate.
      fileMetaDatas_.push_back(*decodedMetadata_->parquetMetadata);
      return fileMetaDatas_;
    }
  }

  // Setup the datasource
  setupCudfDataSource();
  if (emptySplit_) {
    return fileMetaDatas_;
  }

  // Check that the datasource is set up
  VELOX_CHECK_NOT_NULL(
      dataSource_,
      "CudfSplitReader does not have a datasource. Call setupCudfDataSource() first");

  // Wrap the existing datasource without transferring ownership.
  std::vector<std::unique_ptr<cudf::io::datasource>> sources;
  sources.push_back(cudf::io::datasource::create(dataSource_.get()));
  try {
    fileMetaDatas_ = cudf::io::read_parquet_footers(sources);
  } catch (const VeloxRuntimeError& e) {
    // An open that knows the file size sends no request to the storage, so a
    // missing file first shows at this read.
    if (ignoreMissingFiles() and e.errorCode() == error_code::kFileNotFound) {
      markSplitEmpty();
      return fileMetaDatas_;
    }
    throw;
  }
  VELOX_CHECK_GE(
      fileMetaDatas_.size(),
      1,
      "CudfSplitReader failed to read any parquet metadatas");
  if (useCache) {
    decodedMetadata_ = Cache::instance().insertMetadataIfAbsent(
        decodedFileKey(),
        std::make_shared<const cudf::io::parquet::FileMetaData>(
            fileMetaDatas_.front()));
  }
  return fileMetaDatas_;
}

void CudfSplitReader::createCudfReader() {
  fileMetaDatas();

  // Check if we are reading all columns in order
  const auto& schema = fileMetaDatas_.front().schema;
  readAllFileColumns_ = std::ranges::equal(
      schema.front().children_idx, readColumnNames_, {}, [&](auto childIdx) {
        const auto& name = schema[childIdx].name;
        return caseInsensitiveColumnNames_
            ? ::facebook::velox::functions::stringImpl::utf8StrToLowerCopy(name)
            : name;
      });

  // Setup reader options
  setupReaderOptions();

  // A reader spanning multiple sources also needs the byte range source index
  // map to fetch column chunks from the matching data source.
  VELOX_CHECK_EQ(
      fileMetaDatas_.size(),
      1,
      "cuDF parquet reader supports a single parquet metadata per split");

  const auto* sessionProperties = connectorQueryCtx_->sessionProperties();
  chunkReadLimit_ =
      cudfHiveConfig_->maxChunkReadLimitSession(sessionProperties);
  passReadLimit_ = cudfHiveConfig_->maxPassReadLimitSession(sessionProperties);
  serializeIoRequests_ =
      cudfHiveConfig_->serializeIoRequestsSession(sessionProperties);

  // Create a hybrid scan reader over all sources of the split
  splitReader_ = std::make_unique<CudfParquetReader>(
      std::move(fileMetaDatas_), readerOptions_);

  if (!decodedMetadata_) {
    setupPageIndexes();
  }

  passState_ = std::make_unique<RowGroupPassState>();
  passState_->passes = selectRowGroupPasses();
  if (decodedMetadata_ && !passState_->passes.empty()) {
    CUDF_CUDA_TRY(cudaGetDevice(&deviceId_));
    prepareDecodedPass();
  }
}

bool CudfSplitReader::shouldUseDecodedColumnCache() const {
  const auto* session = connectorQueryCtx_->sessionProperties();
  return cudfHiveConfig_->experimentalDecodedColumnCacheEnabledSession(
             session) &&
      cudfHiveConfig_->immutableFiles() && supportsDecodedColumnCache() &&
      !split_->filePath.empty() && !readColumnNames_.empty() &&
      !prependRowIndex_ && (!pushdownFilter() || subfieldFilterAst_) &&
      cudfHiveConfig_->maxChunkReadLimitSession(session) == 0 &&
      cudfHiveConfig_->maxPassReadLimitSession(session) == 0 &&
      std::ranges::all_of(readColumnTypes_, [](const auto& type) {
           return type->isPrimitiveType();
         });
}

CudfDecodedColumnCache::FileKey CudfSplitReader::decodedFileKey() const {
  return {
      split_->connectorId,
      split_->filePath,
      split_->fileSize(),
      split_->properties ? split_->properties->modificationTime : std::nullopt};
}

CudfDecodedColumnCache::ColumnKey CudfSplitReader::decodedColumnKey(
    size_t index) const {
  return {
      decodedFileKey(),
      deviceId_,
      readColumnNames_[index],
      readColumnTypes_[index]->toString(),
      readerOptions_.get_timestamp_type().id(),
      readerOptions_.is_enabled_use_pandas_metadata(),
      readerOptions_.is_enabled_use_arrow_schema(),
      readerOptions_.is_enabled_allow_mismatched_pq_schemas(),
      readerOptions_.is_enabled_case_sensitive_names()};
}

void CudfSplitReader::prepareDecodedPass() {
  decodedPass_ = std::make_unique<DecodedPass>();
  auto& pass = *decodedPass_;
  const auto& groups = passState_->passes[passState_->currentPass];
  VELOX_CHECK_EQ(groups.size(), 1);
  const auto& offsets = decodedMetadata_->rowOffsets;
  for (auto group : groups.front()) {
    const auto first = offsets.at(group);
    const auto last = offsets.at(group + 1);
    if (first == last) {
      continue;
    }
    if (!pass.runs.empty() && pass.runs.back().second == first) {
      pass.runs.back().second = last;
    } else {
      pass.runs.emplace_back(first, last);
    }
  }

  // A cache miss reads only columns with gaps. Statistics have already
  // pruned row groups. Delay row filtering until all columns are assembled.
  std::vector<std::string> missingNames;
  std::vector<Cache::ColumnRangeRequest> hits;
  const auto& cache = Cache::instance();
  for (size_t i = 0; i < readColumnNames_.size(); ++i) {
    auto key = decodedColumnKey(i);
    if (!pass.runs.empty() && std::ranges::all_of(pass.runs, [&](auto range) {
          return cache.containsColumnRange(key, range.first, range.second);
        })) {
      const bool allowDictionary =
          decodedFilter_ && readColumnTypes_[i]->isVarchar();
      hits.push_back({std::move(key), pass.runs, allowDictionary});
      pass.hitIndices.push_back(i);
    } else {
      missingNames.push_back(readColumnNames_[i]);
      pass.missingIndices.push_back(i);
    }
  }
  if (!hits.empty()) {
    pass.pending = cache.prepareRead(
        hits, cudfGlobalStreamPool().get_stream(), tempMemoryResource());
    VELOX_CHECK_NOT_NULL(pass.pending);
  }
  if (!missingNames.empty()) {
    setupCudfDataSource();
    if (emptySplit_) {
      return;
    }
    setupPageIndexes();
    splitReader_->reset_column_selection();
    readerOptions_ = baseParquetOptions();
    readerOptions_.set_column_names(missingNames);
  }
}

CudfSplitReader::TableChunk CudfSplitReader::readDecodedPass() {
  VELOX_NVTX_OPERATOR_FUNC_RANGE("decoded-cache");
  auto& cache = Cache::instance();
  auto& pass = *decodedPass_;
  const auto outputMr = determineCudfMemoryResource();
  const auto tempMr = tempMemoryResource();
  std::vector<std::unique_ptr<cudf::column>> columns(readColumnNames_.size());
  startColumnChunkFetch();
  if (pass.pending) {
    auto restored = cache.materializeColumnRanges(
        std::move(pass.pending), stream_, outputMr, tempMr);
    for (size_t i = 0; i < pass.hitIndices.size(); ++i) {
      columns[pass.hitIndices[i]] = std::move(restored.at(i));
    }
    decodedCacheStats_.hits += pass.hitIndices.size();
  }
  if (!pass.missingIndices.empty()) {
    const auto deviceViews = columnChunkViews();
    auto decoded = splitReader_->materialize_all_columns(
        passState_->passes[passState_->currentPass],
        deviceViews,
        readerOptions_,
        stream_,
        {outputMr, tempMr});
    releaseCurrentPassData();
    ++decodedCacheStats_.decodeCalls;
    decodedCacheStats_.misses += pass.missingIndices.size();
    auto raw = decoded.tbl->release();
    VELOX_CHECK_EQ(raw.size(), pass.missingIndices.size());
    for (size_t i = 0; i < raw.size(); ++i) {
      const auto index = pass.missingIndices[i];
      auto column = castDecimalColumns(
          std::move(raw[i]), readColumnTypes_[index], stream_, outputMr);
      int64_t cursor = 0;
      for (auto [first, last] : pass.runs) {
        const auto end = cursor + (last - first);
        VELOX_CHECK_LE(end, column->size());
        const auto slice = cudf::slice(
            column->view(),
            {static_cast<cudf::size_type>(cursor),
             static_cast<cudf::size_type>(end)},
            stream_);
        cache.insertColumnRangeIfAbsent(
            decodedColumnKey(index),
            first,
            last,
            slice.front(),
            stream_,
            tempMr);
        cursor = end;
      }
      VELOX_CHECK_EQ(cursor, column->size());
      columns[index] = std::move(column);
    }
  }
  auto table = std::make_unique<cudf::table>(std::move(columns));
  if (subfieldFilterAst_) {
    if (decodedFilter_) {
      table = decodedFilter_->apply(
          table->view(),
          *subfieldFilterAst_,
          stream_,
          outputMr,
          tempMr,
          decodedCacheStats_);
    } else {
      auto mask = cudf::compute_column(
          table->view(), *subfieldFilterAst_, stream_, {tempMr, tempMr});
      table = cudf::apply_retention_mask(
          table->view(), mask->view(), stream_, {outputMr, tempMr});
    }
  }
  ++passState_->currentPass;
  if (passState_->currentPass < passState_->passes.size()) {
    prepareDecodedPass();
    startColumnChunkFetch();
  }
  const auto numRows = table->num_rows();
  return {std::move(table), numRows};
}

void CudfSplitReader::setupPageIndexes() {
  const auto pageIndexByteRanges = splitReader_->page_index_byte_ranges();

  // No page index bytes
  if (std::ranges::all_of(pageIndexByteRanges, [](const auto& byteRange) {
        return byteRange.is_empty();
      })) {
    return;
  }

  [[maybe_unused]] auto [pageIndexBuffers, pageIndexData] =
      fetchPageIndexes(dataSource_, pageIndexByteRanges);
  splitReader_->setup_page_indexes(pageIndexData);
}

CudfSplitReader::RowGroupPasses CudfSplitReader::selectRowGroupPasses() {
  auto rowGroupIndices = splitReader_->all_row_groups(readerOptions_);

  // Filter row groups using row group byte ranges
  if (readerOptions_.get_skip_bytes() > 0 or
      readerOptions_.get_num_bytes().has_value()) {
    rowGroupIndices = splitReader_->filter_row_groups_with_byte_range(
        rowGroupIndices, readerOptions_);
  }

  // Filter row groups using column chunk statistics
  if (readerOptions_.get_filter().has_value()) {
    rowGroupIndices = splitReader_->filter_row_groups_with_stats(
        rowGroupIndices, readerOptions_, stream_);
  }

  const auto numRowGroups = std::accumulate(
      rowGroupIndices.begin(),
      rowGroupIndices.end(),
      std::size_t{0},
      [](auto sum, const auto& sourceRowGroups) {
        return sum + sourceRowGroups.size();
      });

  // No row groups to read.
  if (numRowGroups == 0) {
    return {};
  }

  // Construct row group passes using all (or selected) columns for pass memory
  // estimation.
  return splitReader_->construct_row_group_passes(
      cudf::io::parquet::experimental::read_columns_mode::ALL_COLUMNS,
      rowGroupIndices,
      passReadLimit_,
      readerOptions_);
}

void CudfSplitReader::totalScanTimeCalculator(void* userData) {
  TotalScanTimeCallbackData* data =
      static_cast<TotalScanTimeCallbackData*>(userData);

  // Record end time in callback
  auto endTimeUs = SteadyTime::now<std::chrono::microseconds>();

  // Calculate elapsed time in microseconds and convert to nanoseconds
  auto elapsedUs = endTimeUs - data->startTimeUs;
  auto elapsedNs = elapsedUs * 1000; // Convert microseconds to nanoseconds

  // Update totalScanTime
  data->ioStatistics->incTotalScanTimeNs(elapsedNs);

  delete data;
}

} // namespace facebook::velox::cudf_velox::connector::hive
