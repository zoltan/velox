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

#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfSplitReader.h"
#include "velox/experimental/cudf/exec/CudfMemoryArbitration.h"
#include "velox/experimental/cudf/exec/GpuInputCache.h"
#include "velox/experimental/cudf/exec/GpuInputCacheRegistry.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/SubfieldFiltersToAst.h"
#include "velox/experimental/cudf/tests/utils/CudfHiveConnectorTestBase.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/common/caching/FileHandle.h"
#include "velox/common/config/Config.h"
#include "velox/common/memory/MemoryArbitrator.h"
#include "velox/type/tests/SubfieldFiltersBuilder.h"

#include <cudf/ast/expressions.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_stream.hpp>

#include <folly/ScopeGuard.h>

#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

class MetadataOnlySplitReader final : public CudfSplitReader {
 public:
  using CudfSplitReader::CudfSplitReader;

  cudf::ast::expression const* logicalFilter() const {
    return subfieldFilterAst();
  }

  cudf::ast::expression const* splitFilter() const {
    return pushdownFilter();
  }

  bool hasSplitFilter() const {
    return hasSplitSpecificPushdownFilter();
  }

 protected:
  void prepareSplitInternal(
      dwio::common::RuntimeStats& /*runtimeStats*/) override {}
};

class CudfSplitReaderTest : public ::facebook::velox::cudf_velox::exec::test::
                                CudfHiveConnectorTestBase {};

TEST_F(CudfSplitReaderTest, accountsFilterScalarsDuringSourceConstruction) {
  auto rowType = ROW({"c0"}, {BIGINT()});
  auto properties = std::make_shared<config::ConfigBase>(
      std::unordered_map<std::string, std::string>{});
  FileHandleFactory files(
      std::make_unique<FileHandleCache>(1000),
      std::make_unique<FileHandleGenerator>());
  ColumnHandleMap columns{{"c0", makeColumnHandle("c0", BIGINT())}};
  for (const bool tracked : {false, true}) {
    SCOPED_TRACE(tracked);
    auto backend = createCudfCustomMemoryResource(32L << 20);
    auto root = memory::memoryManager()->addCustomRootPool(
        "filter-scalars-root", backend);
    auto gpuPool = root->addLeafChild("filter-scalars");
    auto builder = ::facebook::velox::connector::ConnectorQueryCtx::Builder();
    builder.operatorPool(pool_.get())
        .connectorPool(pool_.get())
        .sessionProperties(properties.get());
    if (tracked) {
      builder.customPools({{"gpu", gpuPool.get()}});
    }
    auto context = builder.build();
    common::SubfieldFilters filters;
    filters.emplace(
        common::Subfield("c0"),
        std::make_unique<common::BigintRange>(1, 3, false));
    auto table = makeTableHandle("filtered", rowType, std::move(filters));
    const auto baseline = cudfAllocatedBytes();
    auto source = std::make_unique<CudfHiveDataSource>(
        rowType,
        table,
        columns,
        &files,
        ioExecutor_.get(),
        context.get(),
        std::make_shared<CudfHiveConfig>(properties));
    EXPECT_GT(cudfAllocatedBytes(), baseline);
    if (tracked) {
      EXPECT_GT(gpuPool->usedBytes(), 0);
      EXPECT_NE(gpuPool->reclaimer(), nullptr);
      EXPECT_FALSE(gpuPool->reclaimableBytes().has_value());
      EXPECT_GT(backend->arbitrator()->stats().numRequests, 0);
    } else {
      EXPECT_EQ(gpuPool->usedBytes(), 0);
      EXPECT_EQ(gpuPool->reclaimer(), nullptr);
    }
    source.reset();
    EXPECT_EQ(gpuPool->usedBytes(), 0);
    EXPECT_EQ(cudfAllocatedBytes(), baseline);
  }
}

TEST_F(CudfSplitReaderTest, adoptedReaderOwnsResourcesWithoutQueryContext) {
  const auto rowType = ROW({"c0"}, {BIGINT()});
  constexpr vector_size_t kRows = 4096;
  constexpr int kGroups = 3;
  auto file = common::testutil::TempFilePath::create();
  std::vector<RowVectorPtr> inputs;
  for (int group = 0; group < kGroups; ++group) {
    inputs.push_back(makeRowVector(
        {"c0"}, {makeFlatVector<int64_t>(kRows, [group](vector_size_t i) {
          return group * kRows + i;
        })}));
  }
  writeToFile(file->getPath(), inputs);

  for (const bool buffered : {false, true}) {
    SCOPED_TRACE(buffered ? "buffered" : "direct");
    auto properties = std::make_shared<config::ConfigBase>(
        std::unordered_map<std::string, std::string>{
            {CudfHiveConfig::kUseBufferedInput, buffered ? "true" : "false"},
            {CudfHiveConfig::kMaxChunkReadLimit, "8192"},
            // Force later passes after the prepared source is destroyed.
            {CudfHiveConfig::kMaxPassReadLimit, "1"}});
    auto gpuRoot = memory::memoryManager()->addRootPool("adopted-reader");
    auto preparedPool = gpuRoot->addLeafChild("prepared-scan");
    auto activePool = gpuRoot->addLeafChild("active-scan");
    std::weak_ptr<memory::MemoryPool> weakPool = preparedPool;
    std::weak_ptr<memory::MemoryPool> weakActivePool = activePool;
    auto makeContext = [&](memory::MemoryPool* gpuPool) {
      return ::facebook::velox::connector::ConnectorQueryCtx::Builder()
          .operatorPool(pool_.get())
          .connectorPool(pool_.get())
          .sessionProperties(properties.get())
          .queryId("query.reader-handoff")
          .taskId("task.reader-handoff")
          .planNodeId("scan")
          .customPools({{"gpu", gpuPool}})
          .build();
    };
    auto preparedContext = makeContext(preparedPool.get());
    auto activeContext = makeContext(activePool.get());
    FileHandleFactory files(
        std::make_unique<FileHandleCache>(1000),
        std::make_unique<FileHandleGenerator>());
    ColumnHandleMap columns{{"c0", makeColumnHandle("c0", BIGINT())}};
    auto tableHandle = makeTableHandle("parquet_table", rowType);
    auto config = std::make_shared<CudfHiveConfig>(properties);
    auto makeSource = [&](const auto& context) {
      return std::make_unique<CudfHiveDataSource>(
          rowType,
          tableHandle,
          columns,
          &files,
          ioExecutor_.get(),
          context.get(),
          config);
    };
    auto prepared = makeSource(preparedContext);
    prepared->addSplit(makeCudfHiveConnectorSplit(file->getPath()));
    preparedContext.reset();
    auto active = makeSource(activeContext);
    active->setFromDataSource(std::move(prepared));
    RowVectorPtr retained;
    vector_size_t rows = 0;
    int chunks = 0;
    for (;;) {
      ContinueFuture future;
      auto result = active->next(kRows, future);
      ASSERT_TRUE(result.has_value());
      if (!*result)
        break;
      auto gpu = std::dynamic_pointer_cast<CudfVector>(*result);
      ASSERT_NE(gpu, nullptr);
      gpu->stream().sync();
      auto column = gpu->getTableView().column(0);
      std::vector<int64_t> actual(column.size());
      ASSERT_EQ(
          cudaMemcpy(
              actual.data(),
              column.data<int64_t>(),
              actual.size() * sizeof(int64_t),
              cudaMemcpyDeviceToHost),
          cudaSuccess);
      for (size_t i = 0; i < actual.size(); ++i)
        EXPECT_EQ(actual[i], rows + i);
      rows += gpu->size();
      ++chunks;
      if (!retained)
        retained = *result;
    }
    EXPECT_EQ(rows, kGroups * kRows);
    EXPECT_GT(chunks, 1);
    EXPECT_GT(gpuRoot->peakBytes(), 0);
    EXPECT_EQ(activePool->usedBytes(), 0);
    active.reset();
    activeContext.reset();
    preparedPool.reset();
    activePool.reset();
    gpuRoot.reset();
    ASSERT_FALSE(weakPool.expired());
    EXPECT_GT(weakPool.lock()->usedBytes(), 0);
    retained.reset();
    EXPECT_TRUE(weakPool.expired());
    EXPECT_TRUE(weakActivePool.expired());
  }
}

TEST_F(CudfSplitReaderTest, setsPushdownFilterAfterReadingMetadata) {
  auto rowType = ROW({"c0"}, {BIGINT()});
  auto dataFile = common::testutil::TempFilePath::create();
  writeToFile(
      dataFile->getPath(),
      makeNamedRowVector("c0", makeFlatVector<int64_t>({1, 2, 3})));

  auto properties = std::make_shared<config::ConfigBase>(
      std::unordered_map<std::string, std::string>{});
  auto connectorQueryCtx =
      ::facebook::velox::connector::ConnectorQueryCtx::Builder()
          .operatorPool(pool_.get())
          .connectorPool(pool_.get())
          .sessionProperties(properties.get())
          .queryId("query.CudfSplitReaderTest")
          .taskId("task.CudfSplitReaderTest")
          .planNodeId("plan.CudfSplitReaderTest")
          .build();
  FileHandleFactory fileHandleFactory(
      std::make_unique<FileHandleCache>(1000),
      std::make_unique<FileHandleGenerator>());
  auto split =
      CudfHiveConnectorSplitBuilder(dataFile->getPath())
          .connectorId(
              ::facebook::velox::cudf_velox::exec::test::kCudfHiveConnectorId)
          .build();

  cudf::ast::column_reference logicalFilter{0};
  cudf::ast::column_reference splitFilter{0};
  MetadataOnlySplitReader reader(
      std::move(split),
      ::facebook::velox::cudf_velox::exec::test::CudfHiveConnectorTestBase::
          makeTableHandle("parquet_table", rowType),
      rowType,
      {"c0"},
      &fileHandleFactory,
      ioExecutor_.get(),
      connectorQueryCtx.get(),
      std::make_shared<CudfHiveConfig>(properties),
      std::make_shared<io::IoStatistics>(),
      std::make_shared<IoStats>(),
      &logicalFilter);

  EXPECT_EQ(reader.logicalFilter(), &logicalFilter);
  EXPECT_EQ(reader.splitFilter(), &logicalFilter);
  EXPECT_FALSE(reader.hasSplitFilter());

  const auto& fileMetadatas = reader.fileMetaDatas();
  ASSERT_FALSE(fileMetadatas.empty());
  EXPECT_GT(fileMetadatas.front().schema.size(), 1);
  EXPECT_EQ(&reader.fileMetaDatas(), &fileMetadatas);

  reader.setPushdownFilter(&splitFilter);
  dwio::common::RuntimeStats runtimeStats;
  // Footer inspection only allocates host metadata. Attach GPU resources before
  // preparation, and reject replacing them even before decoding starts.
  reader.setMemoryResources(*mr_, *output_mr_);
  EXPECT_THROW(reader.setMemoryResources(*mr_, *output_mr_), VeloxRuntimeError);
  reader.prepareSplit(runtimeStats);
  EXPECT_THROW(reader.setMemoryResources(*mr_, *output_mr_), VeloxRuntimeError);
  EXPECT_EQ(reader.logicalFilter(), &logicalFilter);
  EXPECT_EQ(reader.splitFilter(), &splitFilter);
  EXPECT_TRUE(reader.hasSplitFilter());
  EXPECT_EQ(runtimeStats.processedSplits, 1);
}

// The reader casts file timestamps to the session's
// parquet.reader.timestamp_type when the session sets it, and to the
// connector's parquet.reader.timestamp-type otherwise.
TEST_F(CudfSplitReaderTest, timestampTypeFollowsSession) {
  auto rowType = ROW({"c0"}, {TIMESTAMP()});
  auto dataFile = common::testutil::TempFilePath::create();
  writeToFile(
      dataFile->getPath(),
      makeNamedRowVector(
          "c0", makeFlatVector<Timestamp>({Timestamp(1, 0), Timestamp(2, 0)})));
  // Both settings take the enumerator's integer value.
  const auto seconds =
      std::to_string(static_cast<int32_t>(cudf::type_id::TIMESTAMP_SECONDS));
  const auto microseconds = std::to_string(
      static_cast<int32_t>(cudf::type_id::TIMESTAMP_MICROSECONDS));

  // Reads the file with the connector config 'connectorConfig' under
  // 'session' and returns the cuDF type of its column.
  const auto readTimestampType =
      [&](const std::unordered_map<std::string, std::string>& connectorConfig,
          const std::unordered_map<std::string, std::string>& session) {
        auto sessionProperties = std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>(session));
        auto connectorQueryCtx =
            ::facebook::velox::connector::ConnectorQueryCtx::Builder()
                .operatorPool(pool_.get())
                .connectorPool(pool_.get())
                .sessionProperties(sessionProperties.get())
                .queryId("query.CudfSplitReaderTest")
                .taskId("task.CudfSplitReaderTest")
                .planNodeId("plan.CudfSplitReaderTest")
                .build();
        FileHandleFactory fileHandleFactory(
            std::make_unique<FileHandleCache>(1000),
            std::make_unique<FileHandleGenerator>());
        auto split = CudfHiveConnectorSplitBuilder(dataFile->getPath())
                         .connectorId(
                             ::facebook::velox::cudf_velox::exec::test::
                                 kCudfHiveConnectorId)
                         .build();
        CudfSplitReader reader(
            std::move(split),
            ::facebook::velox::cudf_velox::exec::test::
                CudfHiveConnectorTestBase::makeTableHandle(
                    "parquet_table", rowType),
            rowType,
            {"c0"},
            &fileHandleFactory,
            ioExecutor_.get(),
            connectorQueryCtx.get(),
            std::make_shared<CudfHiveConfig>(
                std::make_shared<config::ConfigBase>(
                    std::unordered_map<std::string, std::string>(
                        connectorConfig))),
            std::make_shared<io::IoStatistics>(),
            std::make_shared<IoStats>(),
            nullptr);
        dwio::common::RuntimeStats runtimeStats;
        reader.prepareSplit(runtimeStats);
        auto chunk = reader.next(std::numeric_limits<uint64_t>::max());
        reader.stream().sync();
        if (!chunk.has_value()) {
          ADD_FAILURE() << "The reader returned no chunk";
          return cudf::type_id::EMPTY;
        }
        return chunk->table->view().column(0).type().id();
      };

  EXPECT_EQ(readTimestampType({}, {}), cudf::type_id::TIMESTAMP_MILLISECONDS);
  EXPECT_EQ(
      readTimestampType({{CudfHiveConfig::kTimestampType, seconds}}, {}),
      cudf::type_id::TIMESTAMP_SECONDS);
  EXPECT_EQ(
      readTimestampType(
          {{CudfHiveConfig::kTimestampType, seconds}},
          {{CudfHiveConfig::kTimestampTypeSession, microseconds}}),
      cudf::type_id::TIMESTAMP_MICROSECONDS);
}

TEST_F(CudfSplitReaderTest, packedPayloadResidencyAndRefill) {
  using Cache = CudfDecodedColumnCache;
  auto& cache = Cache::instance();
  cache.clearForTesting();
  auto previous = gpuInputCache();
  auto gpu = GpuInputCache::create(
      createCudfCustomMemoryResource(32L << 20, true),
      createMemoryResource("cuda", 0));
  setGpuInputCache(gpu);
  SCOPE_EXIT {
    setGpuInputCache(previous);
    cache.clearForTesting();
  };
  auto mr = cudf::get_current_device_resource_ref();
  rmm::cuda_stream producer;
  rmm::cuda_stream consumer;
  Cache::ColumnKey key{
      {"hive", "/packed", 123, 1},
      0,
      "c0",
      "BIGINT",
      cudf::type_id::TIMESTAMP_MICROSECONDS,
      false,
      false,
      false,
      false};
  auto insert = [&](int64_t base) {
    auto rows = makeRowVector(
        {"c0"},
        {makeFlatVector<int64_t>(256, [=](auto i) { return i + base; })});
    auto table = with_arrow::toCudfTable(rows, rows->pool(), producer, mr);
    ASSERT_TRUE(cache.insertColumnRangeIfAbsent(
        key, 0, 256, table->view().column(0), producer, mr));
  };
  const auto prepare = [&] {
    return cache.prepareRead({{key, {{16, 64}}, false}}, producer, mr);
  };
  const auto consume = [&](std::shared_ptr<Cache::PendingRead> read,
                           int64_t base) {
    ASSERT_TRUE(read);
    auto columns =
        cache.materializeColumnRanges(std::move(read), consumer, mr, mr);
    ASSERT_EQ(columns.size(), 1);
    ASSERT_EQ(columns[0]->size(), 48);
    std::vector<int64_t> actual(48);
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        actual.data(),
        columns[0]->view().data<int64_t>(),
        actual.size() * sizeof(int64_t),
        cudaMemcpyDeviceToHost,
        consumer.value()));
    consumer.synchronize();
    for (size_t i = 0; i < actual.size(); ++i) {
      EXPECT_EQ(actual[i], base + 16 + i);
    }
  };

  insert(100);
  const auto bytes = cache.stats().pinnedBytes;
  ASSERT_GT(bytes, 0);
  EXPECT_EQ(bytes, cache.stats().deviceInsertBytes);
  consume(prepare(), 100);
  EXPECT_EQ(cache.stats().deviceHits, 1);
  EXPECT_EQ(cache.stats().hostToDeviceBytes, 0);

  // A queued scan must not prevent eviction. Refill once, then read directly.
  auto queued = prepare();
  EXPECT_EQ(gpu->evict(0), bytes);
  consume(std::move(queued), 100);
  EXPECT_EQ(cache.stats().deviceRefillBytes, bytes);
  consume(prepare(), 100);
  EXPECT_EQ(cache.stats().deviceHits, 2);
  EXPECT_EQ(cache.stats().hostToDeviceBytes, bytes);

  // A fresh generation must never see a stale GPU entry with the same key.
  cache.clearForTesting();
  insert(200);
  consume(prepare(), 200);
  EXPECT_EQ(cache.stats().deviceHits, 1);
  EXPECT_EQ(cache.stats().hostToDeviceBytes, 0);

  // When everything in the device cache is pinned, use a query temporary.
  gpu.reset();
  gpu = GpuInputCache::create(
      createCudfCustomMemoryResource(16L << 20, true),
      createMemoryResource("cuda", 0));
  setGpuInputCache(gpu);
  auto pinned =
      gpu->getOrFill("busy", 16L << 20, producer.value(), [](void*) {});
  ASSERT_TRUE(pinned);
  consume(prepare(), 200);
  EXPECT_EQ(cache.stats().deviceRefillBytes, 0);
  EXPECT_EQ(cache.stats().hostToDeviceBytes, cache.stats().pinnedBytes);
}

class DecodedColumnReaderTest : public CudfSplitReaderTest {
 protected:
  static constexpr cudf::size_type kRowsPerRowGroup = 4;
  struct ReadResult {
    uint64_t hits;
    uint64_t misses;
    uint64_t decodeCalls;
    size_t chunks;
    size_t rows;
  };

  void SetUp() override {
    CudfSplitReaderTest::SetUp();
    CudfDecodedColumnCache::instance().clearForTesting();
    properties_ = std::make_shared<config::ConfigBase>(
        std::unordered_map<std::string, std::string>{
            {CudfHiveConfig::kExperimentalDecodedColumnCacheEnabled, "true"},
            {CudfHiveConfig::kImmutableFiles, "true"},
        });
    connectorQueryCtx_ =
        ::facebook::velox::connector::ConnectorQueryCtx::Builder()
            .operatorPool(pool_.get())
            .connectorPool(pool_.get())
            .sessionProperties(properties_.get())
            .queryId("query.CudfSplitReaderTest")
            .taskId("task.CudfSplitReaderTest")
            .planNodeId("plan.CudfSplitReaderTest")
            .build();
  }

  void TearDown() override {
    connectorQueryCtx_.reset();
    CudfDecodedColumnCache::instance().clearForTesting();
    CudfSplitReaderTest::TearDown();
  }

  std::shared_ptr<common::testutil::TempFilePath> writeRowGroups(
      const RowVectorPtr& input) {
    auto dataFile = common::testutil::TempFilePath::create();

    auto stream = cudf::get_default_stream();
    auto cudfTable = with_arrow::toCudfTable(
        input, input->pool(), stream, cudf::get_current_device_resource_ref());
    cudf::io::table_input_metadata metadata(cudfTable->view());
    for (size_t i = 0; i < input->rowType()->size(); ++i) {
      metadata.column_metadata[i].set_name(input->rowType()->nameOf(i));
    }
    auto writerOptions =
        cudf::io::parquet_writer_options::builder(
            cudf::io::sink_info{dataFile->getPath()}, cudfTable->view())
            .metadata(std::move(metadata))
            .row_group_size_rows(kRowsPerRowGroup)
            .max_page_size_rows(kRowsPerRowGroup)
            .max_page_fragment_size(kRowsPerRowGroup)
            .build();
    cudf::io::write_parquet(writerOptions, stream);
    stream.sync();

    return dataFile;
  }

  std::shared_ptr<config::ConfigBase> properties_;
  std::unique_ptr<::facebook::velox::connector::ConnectorQueryCtx>
      connectorQueryCtx_;
  FileHandleFactory files_{
      std::make_unique<FileHandleCache>(1000),
      std::make_unique<FileHandleGenerator>()};
};

TEST_F(DecodedColumnReaderTest, batchesDecodedColumnsAcrossFileRowGroups) {
  constexpr cudf::size_type kNumRowGroups = 3;
  auto input = makeRowVector(
      {"c0", "c1", "c2"},
      {makeFlatVector<int64_t>(12, folly::identity),
       makeFlatVector<int64_t>(12, [](auto row) { return 100 + row; }),
       makeFlatVector<int64_t>(12, [](auto row) { return 200 + row; })});
  auto dataFile = writeRowGroups(input);

  auto sources =
      cudf::io::make_datasources(cudf::io::source_info{dataFile->getPath()});
  auto fileMetadata = cudf::io::read_parquet_footers(sources);
  ASSERT_EQ(fileMetadata.size(), 1);
  ASSERT_EQ(fileMetadata.front().row_groups.size(), kNumRowGroups);
  auto rowGroupOffset = [](const cudf::io::parquet::RowGroup& rowGroup) {
    if (rowGroup.file_offset.has_value()) {
      return static_cast<uint64_t>(rowGroup.file_offset.value());
    }
    if (rowGroup.columns.front().file_offset != 0) {
      return static_cast<uint64_t>(rowGroup.columns.front().file_offset);
    }
    const auto& columnMetadata = rowGroup.columns.front().meta_data;
    return static_cast<uint64_t>(
        columnMetadata.dictionary_page_offset != 0
            ? std::min(
                  columnMetadata.dictionary_page_offset,
                  columnMetadata.data_page_offset)
            : columnMetadata.data_page_offset);
  };
  const auto middleRowGroupOffset =
      rowGroupOffset(fileMetadata.front().row_groups[1]);
  sources.clear();
  fileMetadata.clear();

  auto read = [&](std::vector<std::string> names,
                  RowTypePtr outputType,
                  uint64_t start,
                  uint64_t length) {
    auto split =
        CudfHiveConnectorSplitBuilder(dataFile->getPath())
            .connectorId(
                ::facebook::velox::cudf_velox::exec::test::kCudfHiveConnectorId)
            .start(start)
            .length(length)
            .build();
    CudfSplitReader reader(
        std::move(split),
        makeTableHandle("parquet_table", input->rowType()),
        outputType,
        names,
        &files_,
        ioExecutor_.get(),
        connectorQueryCtx_.get(),
        std::make_shared<CudfHiveConfig>(properties_),
        std::make_shared<io::IoStatistics>(),
        std::make_shared<IoStats>(),
        nullptr);
    dwio::common::RuntimeStats runtimeStats;
    reader.prepareSplit(runtimeStats);
    reader.startColumnChunkFetch();
    size_t chunks = 0;
    size_t rows = 0;
    while (auto chunk = reader.next(0)) {
      ++chunks;
      rows += chunk->numRows;
      // Check the projection and row offset, including partial hits.
      const auto base = start == 0 ? 0 : kRowsPerRowGroup;
      for (size_t i = 0; i < names.size(); ++i) {
        std::vector<int64_t> values(chunk->numRows);
        CUDF_CUDA_TRY(cudaMemcpyAsync(
            values.data(),
            chunk->table->view().column(i).data<int64_t>(),
            values.size() * sizeof(int64_t),
            cudaMemcpyDeviceToHost,
            reader.stream().get()));
        reader.stream().sync();
        for (size_t row = 0; row < values.size(); ++row) {
          EXPECT_EQ(values[row], 100 * (names[i].back() - '0') + base + row);
        }
      }
    }
    return ReadResult{
        reader.decodedCacheStats().hits,
        reader.decodedCacheStats().misses,
        reader.decodedCacheStats().decodeCalls,
        chunks,
        rows};
  };

  // Warm c0 and c1 together across all three row groups. The cold read must
  // issue one multi-column, multi-row-group cuDF decode.
  auto first = read(
      {"c0", "c1"},
      ROW({"c0", "c1"}, {BIGINT(), BIGINT()}),
      0,
      std::numeric_limits<uint64_t>::max());
  EXPECT_EQ(first.hits, 0);
  EXPECT_EQ(first.misses, 2);
  EXPECT_EQ(first.decodeCalls, 1);
  EXPECT_EQ(first.chunks, 1);
  EXPECT_EQ(first.rows, kRowsPerRowGroup * kNumRowGroups);

  // Select only the middle row group and overlap on c1. c1 hits while c2 is
  // decoded and cached, demonstrating independent column and row-group reuse.
  auto second = read(
      {"c1", "c2"},
      ROW({"c1", "c2"}, {BIGINT(), BIGINT()}),
      middleRowGroupOffset,
      1);
  EXPECT_EQ(second.hits, 1);
  EXPECT_EQ(second.misses, 1);
  EXPECT_EQ(second.decodeCalls, 1);
  EXPECT_EQ(second.chunks, 1);
  EXPECT_EQ(second.rows, kRowsPerRowGroup);

  // A full hit must not open the file for its footer or column data.
  ASSERT_TRUE(std::filesystem::remove(dataFile->getPath()));
  auto third = read(
      {"c0", "c1"},
      ROW({"c0", "c1"}, {BIGINT(), BIGINT()}),
      0,
      std::numeric_limits<uint64_t>::max());
  EXPECT_EQ(third.hits, 2);
  EXPECT_EQ(third.misses, 0);
  EXPECT_EQ(third.decodeCalls, 0);
  EXPECT_EQ(third.chunks, 1);
  EXPECT_EQ(third.rows, kRowsPerRowGroup * kNumRowGroups);

  // A cached byte-range hit retains the hybrid-reader selection path.
  auto fourth = read(
      {"c1", "c2"},
      ROW({"c1", "c2"}, {BIGINT(), BIGINT()}),
      middleRowGroupOffset,
      1);
  EXPECT_EQ(fourth.hits, 2);
  EXPECT_EQ(fourth.misses, 0);
  EXPECT_EQ(fourth.decodeCalls, 0);
  EXPECT_EQ(fourth.chunks, 1);
  EXPECT_EQ(fourth.rows, kRowsPerRowGroup);
}

TEST_F(DecodedColumnReaderTest, cachesStatsPrunedNonContiguousRowGroups) {
  auto input = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>(
           12,
           [](auto row) {
             if (row < 4) {
               return static_cast<int64_t>(row);
             }
             if (row < 8) {
               return static_cast<int64_t>(100 + row);
             }
             return static_cast<int64_t>(row - 4);
           }),
       makeFlatVector<int64_t>(
           12, [](auto row) { return static_cast<int64_t>(1'000 + row); })});
  const auto fileRowType = input->rowType();
  auto dataFile = writeRowGroups(input);

  auto subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add("c0", std::make_unique<common::BigintRange>(1, 6, false))
          .build();
  cudf::ast::tree filterTree;
  std::vector<std::unique_ptr<cudf::scalar>> filterScalars;
  const auto& filterExpr = createAstFromSubfieldFilters(
      subfieldFilters, filterTree, filterScalars, fileRowType);

  auto read = [&](const cudf::ast::expression* filter, bool late = false) {
    auto split =
        CudfHiveConnectorSplitBuilder(dataFile->getPath())
            .connectorId(
                ::facebook::velox::cudf_velox::exec::test::kCudfHiveConnectorId)
            .build();
    CudfSplitReader reader(
        std::move(split),
        makeTableHandle("parquet_table", fileRowType),
        fileRowType,
        {"c0", "c1"},
        &files_,
        ioExecutor_.get(),
        connectorQueryCtx_.get(),
        std::make_shared<CudfHiveConfig>(properties_),
        std::make_shared<io::IoStatistics>(),
        std::make_shared<IoStats>(),
        late ? nullptr : filter);
    if (late) {
      EXPECT_FALSE(reader.fileMetaDatas().empty());
      reader.setPushdownFilter(filter);
    }
    dwio::common::RuntimeStats runtimeStats;
    reader.prepareSplit(runtimeStats);
    reader.startColumnChunkFetch();
    size_t chunks = 0;
    size_t rows = 0;
    while (auto chunk = reader.next(0)) {
      ++chunks;
      rows += chunk->numRows;
      reader.stream().sync();
    }
    return ReadResult{
        reader.decodedCacheStats().hits,
        reader.decodedCacheStats().misses,
        reader.decodedCacheStats().decodeCalls,
        chunks,
        rows};
  };

  // Footer statistics prune the middle row group. The two surviving,
  // non-contiguous groups are decoded together and stored as two source-row
  // runs.
  auto cold = read(&filterExpr);
  EXPECT_EQ(cold.hits, 0);
  EXPECT_EQ(cold.misses, 2);
  EXPECT_EQ(cold.decodeCalls, 1);
  EXPECT_EQ(cold.chunks, 1);
  EXPECT_EQ(cold.rows, 6);

  // A physical predicate supplied after a cached footer lookup has no
  // logical equivalent to run against packed columns.
  auto late = read(&filterExpr, true);
  EXPECT_EQ(late.hits, 0);
  EXPECT_EQ(late.misses, 0);
  EXPECT_EQ(late.rows, 6);

  ASSERT_TRUE(std::filesystem::remove(dataFile->getPath()));
  auto hot = read(&filterExpr);
  EXPECT_EQ(hot.hits, 2);
  EXPECT_EQ(hot.misses, 0);
  EXPECT_EQ(hot.decodeCalls, 0);
  EXPECT_EQ(hot.chunks, 1);
  EXPECT_EQ(hot.rows, 6);

  // A different predicate must see rows removed by the first predicate.
  auto widerFilters =
      common::test::SubfieldFiltersBuilder()
          .add("c0", std::make_unique<common::BigintRange>(0, 9, false))
          .build();
  cudf::ast::tree widerTree;
  std::vector<std::unique_ptr<cudf::scalar>> widerScalars;
  const auto& wider = createAstFromSubfieldFilters(
      widerFilters, widerTree, widerScalars, fileRowType);
  auto again = read(&wider);
  EXPECT_EQ(again.hits, 2);
  EXPECT_EQ(again.decodeCalls, 0);
  EXPECT_EQ(again.rows, 8);
}

} // namespace
} // namespace facebook::velox::cudf_velox::connector::hive
