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
/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 * Licensed under the Apache License, Version 2.0.
 */
#include "velox/experimental/cudf/connectors/hive/CudfScanAggregation.h"
#include "velox/experimental/cudf/exec/AggregationRegistry.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/PrestoAggregateFunctions.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"
#include "velox/experimental/cudf/tests/AstSumPrototype.h"
#include "velox/experimental/cudf/tests/utils/CudfHiveConnectorTestBase.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/exec/PartitionFunction.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

#include <cudf/io/parquet.hpp>

namespace facebook::velox::cudf_velox::exec::test {
namespace {
using namespace facebook::velox::exec::test;
using cudf_velox::test::kAstFilterPrototype;
using cudf_velox::test::kAstScanPrototype;
using cudf_velox::test::kAstSumPrototype;

class AstScanTest : public CudfHiveConnectorTestBase {
 protected:
  void SetUp() override {
    CudfHiveConnectorTestBase::SetUp();
    Type::registerSerDe();
    common::Filter::registerSerDe();
    facebook::velox::exec::registerPartitionFunctionSerDe();
    core::ITypedExpr::registerSerDe();
    core::PlanNode::registerSerDe();
    facebook::velox::connector::hive::HiveTableHandle::registerSerDe();
    facebook::velox::connector::hive::HiveColumnHandle::registerSerDe();
    CudfConfig::getInstance().streamingGroupbyEnabled = false;
    registerPrestoFunctions(CudfConfig::getInstance().functionNamePrefix);
    registerPrestoAggregateFunctions("");
    cudf_velox::test::registerAstSumPrototype();
  }
  void TearDown() override {
    cudf_velox::test::unregisterAstSumPrototype();
    unregisterAggregateFunctions();
    CudfHiveConnectorTestBase::TearDown();
  }

  bool mixed_{false};
  bool emptySplits_{false};
  bool holes_{false};
  bool encoded_{false};
  bool v2_{true};
  bool compressed_{false};

  RowVectorPtr scanData(int rows, int seed) {
    auto base = data(rows, seed);
    if (!encoded_)
      return base;
    auto names = asRowType(base->type())->names();
    names.push_back("l_tax");
    names.push_back("l_shipdate");
    auto columns = base->children();
    columns.push_back(
        makeFlatVector<int32_t>(rows, [](auto i) { return i % 9; }));
    columns.push_back(
        makeFlatVector<int32_t>(rows, [](auto i) { return 10470 + i % 4; }));
    return makeRowVector(names, columns);
  }
  void writeScanFile(const std::string& path, const RowVectorPtr& input) {
    if (!encoded_) {
      writeToFile(path, input);
      return;
    }
    auto stream = cudfGlobalStreamPool().get_stream();
    auto table =
        with_arrow::toCudfTable(input, pool(), stream, get_output_mr());
    cudf::io::table_input_metadata metadata(table->view());
    auto type = asRowType(input->type());
    for (int i = 0; i < type->size(); ++i) {
      metadata.column_metadata[i]
          .set_name(type->nameOf(i))
          .set_nullability(false)
          .set_encoding(
              type->childAt(i)->kind() == TypeKind::VARCHAR
                  ? cudf::io::column_encoding::DICTIONARY
                  : cudf::io::column_encoding::DELTA_BINARY_PACKED);
    }
    auto options = cudf::io::parquet_writer_options::builder(
                       cudf::io::sink_info(path), table->view())
                       .metadata(metadata)
                       .compression(
                           compressed_ ? cudf::io::compression_type::SNAPPY
                                       : cudf::io::compression_type::NONE)
                       .write_v2_headers(v2_)
                       .row_group_size_rows(1025)
                       .max_page_size_rows(1025)
                       .max_page_fragment_size(1025)
                       .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
                       .build();
    cudf::io::write_parquet(options, stream);
    stream.sync();
  }

  RowVectorPtr data(int rows, int seed) {
    return makeRowVector(
        {"l_returnflag",
         "l_linestatus",
         "l_extendedprice",
         "l_discount",
         "l_quantity"},
        {makeFlatVector<StringView>(
             rows,
             [=](auto i) {
               return StringView(
                   (i + seed) % 3 == 0       ? "A"
                       : (i + seed) % 3 == 1 ? "N"
                                             : "R");
             }),
         makeFlatVector<StringView>(
             rows,
             [=](auto i) { return StringView((i + seed) % 2 ? "O" : "F"); }),
         makeFlatVector<int32_t>(
             rows, [=](auto i) { return 100000 + 17 * i + seed; }),
         makeFlatVector<int32_t>(rows, [=](auto i) { return (i + seed) % 11; }),
         makeFlatVector<int32_t>(rows, [=, this](auto i) {
           return holes_ ? ((i + seed) % 2 ? 1 : 50) : (i + seed) % 50 + 1;
         })});
  }

  core::PlanNodePtr finishPlan(
      PlanBuilder& builder,
      const std::string& function,
      int multiplier) {
    return builder
        .project(
            {"l_returnflag",
             "l_linestatus",
             "cast(l_extendedprice as double) / 100.0 as price",
             "cast(l_discount as double) / 100.0 as discount"})
        .project(
            {"l_returnflag",
             "l_linestatus",
             "price * (1.0 - discount) * " + std::to_string(multiplier) +
                 ".0 as revenue"})
        .partialAggregation(
            {"l_returnflag", "l_linestatus"},
            {function + "(revenue)", "avg(revenue)", "count(0)"})
        .localPartition({})
        .finalAggregation()
        .planNode();
  }

  void check(
      const std::string& remainingFilter,
      bool fuse,
      bool dictionary,
      int drivers,
      const std::string& function = "sum",
      int multiplier = 1,
      bool explicitFilter = false,
      bool noSplits = false,
      bool deferPredicate = false,
      const std::string& pushedFilter = "") {
    std::vector<RowVectorPtr> inputs{
        scanData(33, 0), scanData(2049, 1), scanData(8193, 5)};
    if (emptySplits_) {
      inputs.insert(inputs.begin(), scanData(0, 0));
      inputs.push_back(scanData(0, 0));
    }
    auto type = asRowType(inputs.front()->type());
    PlanBuilder expectedBuilder(pool());
    expectedBuilder.values(
        noSplits ? std::vector<RowVectorPtr>{scanData(0, 0)} : inputs);
    if (!pushedFilter.empty())
      expectedBuilder.filter(pushedFilter);
    if (!remainingFilter.empty())
      expectedBuilder.filter(remainingFilter);
    auto expectedPlan = finishPlan(expectedBuilder, function, multiplier);
    auto expected = AssertQueryBuilder(expectedPlan)
                        .config(CudfConfig::kCudfEnabled, false)
                        .config(CudfConfig::kCudfAllowCpuFallback, true)
                        .copyResults(pool());

    auto builder = PlanBuilder(pool());
    auto& scan = builder.startTableScan();
    scan.connectorId(kCudfHiveConnectorId)
        .outputType(type)
        .dataColumns(type)
        .assignments(HiveConnectorTestBase::allRegularColumns(type));
    if (!remainingFilter.empty() && !explicitFilter)
      scan.remainingFilter(remainingFilter);
    if (!pushedFilter.empty())
      scan.subfieldFilters({pushedFilter});
    scan.endTableScan();
    if (explicitFilter)
      builder.filter(remainingFilter);
    auto plan = finishPlan(builder, function, multiplier);
    std::vector<std::shared_ptr<TempFilePath>> files;
    std::vector<std::shared_ptr<facebook::velox::connector::ConnectorSplit>>
        splits;
    if (!noSplits)
      for (const auto& input : inputs) {
        auto file = TempFilePath::create();
        auto version = v2_;
        if (mixed_ && input->size() == 2049)
          v2_ = false;
        writeScanFile(file->getPath(), input);
        v2_ = version;
        splits.push_back(makeCudfHiveConnectorSplit(file->getPath()));
        files.push_back(file);
      }
    std::unordered_map<std::string, std::string> settings{
        {kAstSumPrototype, "true"},
        {kAstScanPrototype, fuse ? "true" : "false"},
        {kAstFilterPrototype, deferPredicate ? "true" : "false"},
        {cudf_velox::test::kEncodedScanPrototype, encoded_ ? "true" : "false"}};
    auto ctx = core::QueryCtx::Builder()
                   .queryConfig(core::QueryConfig(settings))
                   .build();
    auto originalPlan = plan;
    plan = cudf_velox::test::lowerAstScan(plan, *ctx, pool());
    const bool lowered = plan != originalPlan;
    EXPECT_EQ(
        lowered,
        fuse && function == "sum" && !explicitFilter &&
            remainingFilter.empty());
    // Exercise complete plan serde and AVG ROW output bindings before
    // execution.
    if (lowered) {
      auto copy =
          ISerializable::deserialize<core::PlanNode>(plan->serialize(), pool());
      EXPECT_EQ(copy->toString(true, true), plan->toString(true, true));
      plan = std::move(copy);
    }
    std::shared_ptr<facebook::velox::exec::Task> task;
    auto actual =
        AssertQueryBuilder(plan)
            .splits(splits)
            .config(kAstSumPrototype, true)
            .config(kAstScanPrototype, fuse)
            .config(kAstFilterPrototype, deferPredicate)
            .config(cudf_velox::test::kEncodedScanPrototype, encoded_)
            .config(core::QueryConfig::kMaxSplitPreloadPerDriver, 2)
            .config(core::QueryConfig::kTableScanGetOutputTimeLimitMs, 1)
            .connectorSessionProperty(
                kCudfHiveConnectorId, "cudf.test.row_group_batch_size", "2")
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                "cudf.test.dictionary_output",
                dictionary ? "true" : "false")
            .maxDrivers(drivers)
            .copyResults(pool(), task);
    ASSERT_TRUE(assertEqualResults({expected}, {actual}));
    int scans = 0, partials = 0, finals = 0;
    const bool supported = function == "sum" && !explicitFilter;
    for (const auto& pipeline : task->taskStats().pipelineStats) {
      for (const auto& op : pipeline.operatorStats) {
        if (op.operatorType == "TableScan" &&
            pushedFilter != "l_quantity > 1000") {
          uint64_t expectedRows = 0;
          if (!noSplits)
            for (const auto& input : inputs)
              expectedRows += input->size();
          EXPECT_EQ(op.rawInputPositions, expectedRows);
        }
        if (op.operatorType == "TableScan" && lowered) {
          ++scans;
          EXPECT_LE(op.outputPositions, 6 * splits.size());
          if (!noSplits)
            EXPECT_EQ(
                op.runtimeStats.at("astScanFinishedSplits").sum, splits.size());
          if (op.runtimeStats.count("astSumPrograms"))
            EXPECT_LE(op.runtimeStats.at("astSumPrograms").sum, drivers);
          if (pushedFilter == "l_quantity > 1000") {
            EXPECT_EQ(op.runtimeStats.count("astScanDecodedBatches"), 0);
            EXPECT_EQ(op.runtimeStats.count("astSumPredicatePrograms"), 0);
          }
          if (!noSplits &&
              remainingFilter != "l_quantity + l_discount > 1000" &&
              pushedFilter != "l_quantity > 1000") {
            bool encodedExpected = encoded_ && v2_ && remainingFilter.empty() &&
                !pushedFilter.empty();
            if (encodedExpected) {
              EXPECT_GT(op.runtimeStats.at("astScanEncodedBatches").sum, 0);
              EXPECT_EQ(
                  op.runtimeStats.count("astScanDecodedBatches") > 0, mixed_);
              EXPECT_GT(op.runtimeStats.at("astEncodedInputRows").sum, 0);
            } else
              EXPECT_GT(op.runtimeStats.at("astScanDecodedBatches").sum, 0);
            const bool deferred = deferPredicate && !pushedFilter.empty() &&
                remainingFilter.empty();
            EXPECT_EQ(
                op.runtimeStats.count("astSumPredicatePrograms") > 0, deferred);
            if (deferred && !encodedExpected) {
              EXPECT_GT(op.runtimeStats.at("astSumPredicateInputRows").sum, 0);
            }
            if (!encodedExpected) {
              EXPECT_GT(
                  op.runtimeStats
                      .at(dictionary ? "astSumDictionaryKeyColumns"
                                     : "astSumStringKeyColumns")
                      .sum,
                  0);
            }
          }
        }
        if (op.operatorType == "CudfAstSumPartial")
          ++partials;
        if (op.operatorType == "CudfGroupbyFINAL")
          ++finals;
        if (lowered) {
          EXPECT_NE(op.operatorType, "CudfAstScanPartial");
          EXPECT_NE(op.operatorType, "CudfFilterProject");
          EXPECT_NE(op.operatorType, "CudfGroupbyPARTIAL");
        }
      }
    }
    EXPECT_EQ(scans, lowered ? 1 : 0);
    EXPECT_EQ(partials, !lowered && supported ? 1 : 0);
    EXPECT_EQ(finals, 1);
  }
};

TEST_F(AstScanTest, fusedEncodedPages) {
  encoded_ = true;
  check("", true, true, 1, "sum", 1, false, false, true, "l_quantity <= 25");
  check("", true, true, 4, "sum", 3, false, false, true, "l_quantity <= 37");
  compressed_ = true;
  check(
      "",
      true,
      true,
      4,
      "sum",
      2,
      false,
      false,
      true,
      "l_quantity between cast(15 as integer) and cast(35 as integer)");
}
TEST_F(AstScanTest, fusedEncodedEmptyAndFallback) {
  encoded_ = true;
  holes_ = true;
  check(
      "",
      true,
      true,
      4,
      "sum",
      1,
      false,
      false,
      true,
      "l_quantity between cast(20 as integer) and cast(30 as integer)");
  holes_ = false;
  v2_ = false;
  check("", true, true, 4, "sum", 1, false, false, true, "l_quantity <= 25");
  check(
      "l_quantity + l_discount > 45",
      true,
      true,
      4,
      "sum",
      1,
      false,
      false,
      true,
      "l_quantity <= 48");
}

TEST_F(AstScanTest, dictionaryAndRemainingFilter) {
  check("l_quantity + l_discount > 45", true, true, 1);
  check("l_quantity + l_discount > 45", true, true, 4);
}
TEST_F(AstScanTest, stringsAndDynamicExpression) {
  check("l_quantity + l_discount > 45", true, false, 1, "sum", 3);
  check("l_quantity + l_discount > 45", false, false, 1, "sum", 3);
}
TEST_F(AstScanTest, noRows) {
  check("l_quantity + l_discount > 1000", true, true, 4);
  check("", true, true, 4, "sum", 1, false, true);
}
TEST_F(AstScanTest, unsupportedPlansKeepOrdinaryOperators) {
  check("", true, false, 1, "min");
  check("", true, true, 1, "min");
  check("l_quantity + l_discount > 45", true, false, 1, "sum", 1, true);
}
TEST_F(AstScanTest, predicateInsideReduction) {
  check("", true, true, 1, "sum", 1, false, false, true, "l_quantity <= 25");
  check("", true, true, 4, "sum", 1, false, false, true, "l_quantity <= 37");
  check(
      "",
      true,
      false,
      1,
      "sum",
      3,
      false,
      false,
      true,
      "l_quantity between cast(15 as integer) and cast(35 as integer)");
}
TEST_F(AstScanTest, deferredPredicateRejectsAllRowsAndRetainsPruning) {
  holes_ = true;
  // Metadata overlaps the range, but no row survives: the UDF must reject all.
  check(
      "",
      true,
      true,
      1,
      "sum",
      1,
      false,
      false,
      true,
      "l_quantity between cast(20 as integer) and cast(30 as integer)");
  // Metadata can reject these files before decoding.
  check("", true, true, 1, "sum", 1, false, false, true, "l_quantity > 1000");
}
TEST_F(AstScanTest, remainingExpressionPreventsPredicateDeferral) {
  check(
      "l_quantity + l_discount > 45",
      true,
      true,
      1,
      "sum",
      1,
      false,
      false,
      true,
      "l_quantity <= 48");
  check("", false, true, 1, "sum", 1, false, false, true, "l_quantity <= 25");
  check("", true, true, 1, "min", 1, false, false, true, "l_quantity <= 25");
}
TEST_F(AstScanTest, standardScanContractAndSplitLifecycle) {
  using namespace cudf_velox::connector::hive;
  using facebook::velox::connector::ConnectorRegistry;
  encoded_ = true;
  auto input = scanData(8193, 2);
  auto type = asRowType(input->type());
  PlanBuilder builder(pool());
  builder.startTableScan()
      .connectorId(kCudfHiveConnectorId)
      .outputType(type)
      .dataColumns(type)
      .assignments(HiveConnectorTestBase::allRegularColumns(type))
      .subfieldFilters({"l_quantity <= 25"})
      .endTableScan();
  auto original = finishPlan(builder, "sum", 3);
  std::unordered_map<std::string, std::string> settings{
      {kAstSumPrototype, "true"},
      {kAstScanPrototype, "true"},
      {kAstFilterPrototype, "true"},
      {cudf_velox::test::kEncodedScanPrototype, "true"}};
  auto ctx = core::QueryCtx::Builder()
                 .queryConfig(core::QueryConfig(settings))
                 .build();
  auto plan = cudf_velox::test::lowerAstScan(original, *ctx, pool());
  ASSERT_NE(plan, original);
  auto node = plan;
  while (!node->sources().empty())
    node = node->sources()[0];
  auto scan = std::dynamic_pointer_cast<const core::TableScanNode>(node);
  ASSERT_NE(scan, nullptr);
  EXPECT_EQ(scan->id(), "0");
  auto handle = std::dynamic_pointer_cast<const CudfAggregateTableHandle>(
      scan->tableHandle());
  ASSERT_NE(handle, nullptr);
  // Serde may record only ownership because the constructor enforces that
  // the consumer and metadata pruning use exactly the same table predicate.
  auto differentPredicate = ISerializable::deserialize<
      facebook::velox::connector::hive::HiveTableHandle>(
      handle->rawTable->serialize(), pool());
  auto invalidSpec = handle->spec;
  invalidSpec.filterHandle = differentPredicate;
  EXPECT_THROW(
      std::make_shared<CudfAggregateTableHandle>(
          handle->rawTable,
          handle->rawAssignments,
          handle->outputType,
          invalidSpec),
      VeloxException);
  auto restored = CudfAggregateTableHandle::create(handle->serialize(), pool());
  EXPECT_EQ(restored->spec.filterHandle, restored->rawTable);
  auto invalid = handle->serialize();
  invalid["version"] = 2;
  EXPECT_THROW(
      CudfAggregateTableHandle::create(invalid, pool()), VeloxException);
  EXPECT_THROW(
      handle->validateOutput(type, scan->assignments()), VeloxException);
  auto wrongSettings = settings;
  wrongSettings[core::QueryConfig::kLegacyCast] = "true";
  EXPECT_THROW(
      handle->validateSettings(core::QueryConfig(wrongSettings)),
      VeloxException);

  // Query-scoped isolation must prevent lowering even if a global GPU catalog
  // exists.
  ctx->setRegistry(
      ConnectorRegistry::kRegistryKey, ConnectorRegistry::create());
  EXPECT_EQ(cudf_velox::test::lowerAstScan(original, *ctx, pool()), original);
  for (bool enabled : {false, true}) {
    auto cfg = settings;
    cfg[CudfConfig::kCudfEnabled] = enabled ? "true" : "false";
    auto query =
        core::QueryCtx::Builder().queryConfig(core::QueryConfig(cfg)).build();
    EXPECT_EQ(
        cudf_velox::test::lowerAstScan(original, *query, pool()) != original,
        enabled);
    query->setConnectorSessionOverridesUnsafe(
        kCudfHiveConnectorId, {{CudfConfig::kCudfEnabled, "false"}});
    EXPECT_EQ(
        cudf_velox::test::lowerAstScan(original, *query, pool()), original);
  }
  const auto connector = ConnectorRegistry::tryGet(kCudfHiveConnectorId);
  const config::ConfigBase disabled{
      std::unordered_map<std::string, std::string>{
          {CudfConfig::kCudfEnabled, "false"}}};
  auto disabledCtx = makeConnectorQueryCtx(&disabled);
  EXPECT_THROW(
      connector->createDataSource(
          scan->outputType(),
          scan->tableHandle(),
          scan->assignments(),
          disabledCtx.get()),
      VeloxException);

  const config::ConfigBase properties{
      std::unordered_map<std::string, std::string>{
          {"cudf.test.row_group_batch_size", "2"}}};
  auto connectorCtx = makeConnectorQueryCtx(&properties);
  auto create = [&] {
    return connector->createDataSource(
        scan->outputType(),
        scan->tableHandle(),
        scan->assignments(),
        connectorCtx.get());
  };
  auto source = create();
  EXPECT_EQ(source->getFilters(), nullptr);
  auto file = TempFilePath::create();
  writeScanFile(file->getPath(), input);
  auto empty = TempFilePath::create();
  writeScanFile(empty->getPath(), scanData(0, 0));
  uint64_t totalRows = 0;
  for (int splitIndex = 0; splitIndex < 4; ++splitIndex) {
    bool isEmpty = splitIndex == 0 || splitIndex == 2;
    auto prepared = create();
    prepared->addSplit(makeCudfHiveConnectorSplit(
        isEmpty ? empty->getPath() : file->getPath()));
    EXPECT_EQ(prepared->getRuntimeStats().count("astSumPrograms"), 0);
    source->setFromDataSource(std::move(prepared));
    ContinueFuture future = ContinueFuture::makeEmpty();
    int outputs = 0, progress = 0;
    uint64_t previousRows = source->getCompletedRows();
    while (true) {
      // TableScan can grow this request after empty progress. Raw work must
      // still be bounded by two row groups per call.
      auto result = source->next(std::numeric_limits<uint64_t>::max(), future);
      ASSERT_TRUE(result.has_value());
      EXPECT_FALSE(future.valid());
      auto rows = source->getCompletedRows();
      EXPECT_GE(rows, previousRows);
      EXPECT_LE(rows - previousRows, 2050);
      previousRows = rows;
      if (!*result)
        break;
      EXPECT_TRUE(*(*result)->type() == *scan->outputType());
      if ((*result)->size() == 0) {
        ++progress;
        continue;
      }
      ++outputs;
      EXPECT_EQ((*result)->size(), 6);
      EXPECT_THROW(
          source->addSplit(makeCudfHiveConnectorSplit(file->getPath())),
          VeloxException);
    }
    EXPECT_EQ(outputs, isEmpty ? 0 : 1);
    EXPECT_EQ(progress, isEmpty ? 0 : 4);
    if (!isEmpty)
      totalRows += input->size();
    EXPECT_EQ(source->getCompletedRows(), totalRows);
  }
  auto stats = source->getRuntimeStats();
  EXPECT_EQ(stats.at("astSumPrograms").sum, 1);
  EXPECT_EQ(stats.at("astEncodedPrograms").sum, 1);
  EXPECT_EQ(stats.at("astScanFinishedSplits").sum, 4);
  EXPECT_EQ(stats.at("astScanEncodedBatches").sum, 8);
  // Destruction of a prepared but unread split exercises queued-read cleanup.
  auto abandoned = create();
  abandoned->addSplit(makeCudfHiveConnectorSplit(file->getPath()));
  abandoned.reset();
}

TEST_F(AstScanTest, standardScanMixedFallbackAndEmptySplits) {
  encoded_ = true;
  mixed_ = true;
  emptySplits_ = true;
  check("", true, true, 1, "sum", 2, false, false, true, "l_quantity <= 25");
  check("", true, true, 4, "sum", 3, false, false, true, "l_quantity <= 37");
}

TEST_F(AstScanTest, unusedComputedProjectionKeepsErrorBehavior) {
  auto input = scanData(33, 0);
  auto type = asRowType(input->type());
  auto file = TempFilePath::create();
  writeScanFile(file->getPath(), input);
  for (bool intermediate : {false, true}) {
    PlanBuilder builder(pool());
    builder.startTableScan()
        .connectorId(kCudfHiveConnectorId)
        .outputType(type)
        .dataColumns(type)
        .assignments(HiveConnectorTestBase::allRegularColumns(type))
        .endTableScan();
    builder.project(
        {"l_returnflag",
         "l_linestatus",
         "cast(l_extendedprice as double) as revenue",
         "cast(fail('unused_projection_must_throw') as double) as unused"});
    if (intermediate)
      builder.project({"l_returnflag", "l_linestatus", "revenue"});
    auto original = builder
                        .partialAggregation(
                            {"l_returnflag", "l_linestatus"},
                            {"sum(revenue)", "avg(revenue)", "count(0)"})
                        .localPartition({})
                        .finalAggregation()
                        .planNode();
    std::unordered_map<std::string, std::string> settings{
        {kAstSumPrototype, "true"},
        {kAstScanPrototype, "true"},
        {CudfConfig::kCudfAllowCpuFallback, "true"}};
    auto ctx = core::QueryCtx::Builder()
                   .queryConfig(core::QueryConfig(settings))
                   .build();
    auto lowered = cudf_velox::test::lowerAstScan(original, *ctx, pool());
    ASSERT_EQ(lowered, original);
    VELOX_ASSERT_THROW(
        AssertQueryBuilder(lowered)
            .splits({makeCudfHiveConnectorSplit(file->getPath())})
            .configs(settings)
            .maxDrivers(1)
            .copyResults(pool()),
        "unused_projection_must_throw");
  }
}

TEST_F(AstScanTest, readerPredicateCountsRejectedInputRows) {
  using namespace cudf_velox::connector::hive;
  using facebook::velox::connector::ConnectorRegistry;
  encoded_ = true;
  for (bool rejectAll : {false, true}) {
    // Keep separate files: connector caches assume immutable file contents.
    auto file = TempFilePath::create();
    holes_ = rejectAll; // min/max overlap even when no values survive.
    auto input = scanData(8193, 0);
    auto type = asRowType(input->type());
    writeScanFile(file->getPath(), input);
    PlanBuilder builder(pool());
    builder.startTableScan()
        .connectorId(kCudfHiveConnectorId)
        .outputType(type)
        .dataColumns(type)
        .assignments(HiveConnectorTestBase::allRegularColumns(type))
        .subfieldFilters(
            {"l_quantity between cast(20 as integer) and cast(30 as integer)"})
        .endTableScan();
    auto rawScan = std::dynamic_pointer_cast<const core::TableScanNode>(
        builder.planNode());
    auto original = finishPlan(builder, "sum", 1);
    std::unordered_map<std::string, std::string> settings{
        {kAstSumPrototype, "true"},
        {kAstScanPrototype, "true"},
        {kAstFilterPrototype, "false"},
        {cudf_velox::test::kEncodedScanPrototype, "false"}};
    auto ctx = core::QueryCtx::Builder()
                   .queryConfig(core::QueryConfig(settings))
                   .build();
    auto lowered = cudf_velox::test::lowerAstScan(original, *ctx, pool());
    ASSERT_NE(lowered, original);
    while (!lowered->sources().empty())
      lowered = lowered->sources()[0];
    auto aggregateScan =
        std::dynamic_pointer_cast<const core::TableScanNode>(lowered);
    for (auto scan : {rawScan, aggregateScan}) {
      for (int rowGroups : {2, 0}) {
        const config::ConfigBase properties{
            std::unordered_map<std::string, std::string>{
                {"cudf.test.row_group_batch_size", std::to_string(rowGroups)},
                {CudfHiveConfig::kMaxChunkReadLimitSession, "1"}}};
        auto connectorCtx = makeConnectorQueryCtx(&properties);
        auto source = ConnectorRegistry::tryGet(kCudfHiveConnectorId)
                          ->createDataSource(
                              scan->outputType(),
                              scan->tableHandle(),
                              scan->assignments(),
                              connectorCtx.get());
        source->addSplit(makeCudfHiveConnectorSplit(file->getPath()));
        ContinueFuture future = ContinueFuture::makeEmpty();
        uint64_t previous = 0, outputRows = 0;
        int progress = 0;
        while (true) {
          auto batch = source->next(1000000, future);
          ASSERT_TRUE(batch.has_value());
          auto raw = source->getCompletedRows();
          EXPECT_GE(raw, previous);
          EXPECT_LE(raw, input->size());
          if (raw > previous)
            ++progress;
          previous = raw;
          if (!*batch)
            break;
          outputRows += (*batch)->size();
        }
        EXPECT_GT(progress, 1);
        EXPECT_EQ(source->getCompletedRows(), input->size());
        if (rejectAll)
          EXPECT_EQ(outputRows, 0);
        else
          EXPECT_GT(outputRows, 0);
      }
    }
  }
}
} // namespace
} // namespace facebook::velox::cudf_velox::exec::test
