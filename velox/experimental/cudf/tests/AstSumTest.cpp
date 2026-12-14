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
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/exec/AggregationRegistry.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/PrestoAggregateFunctions.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/tests/AstSumPrototype.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

#include <iostream>

namespace facebook::velox::exec::test {
namespace {
using cudf_velox::test::kAstSumPrototype;

class AstSumTest : public OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    auto& config = cudf_velox::CudfConfig::getInstance();
    config.allowCpuFallback = false;
    config.streamingGroupbyEnabled = false;
    cudf_velox::registerCudf();
    cudf_velox::registerPrestoAggregateFunctions("");
    cudf_velox::test::registerAstSumPrototype();
  }

  void TearDown() override {
    cudf_velox::test::unregisterAstSumPrototype();
    cudf_velox::unregisterCudf();
    cudf_velox::unregisterAggregateFunctions();
    OperatorTestBase::TearDown();
  }

  RowVectorPtr fixture(int rows, int seed = 0, bool sparse = false) {
    return makeRowVector(
        {"l_returnflag", "l_linestatus", "l_extendedprice", "l_discount"},
        {makeFlatVector<StringView>(
             rows,
             [=](auto i) {
               return StringView(
                   sparse                    ? "R"
                       : (i + seed) % 3 == 0 ? "A"
                       : (i + seed) % 3 == 1 ? "N"
                                             : "R");
             }),
         makeFlatVector<StringView>(
             rows,
             [=](auto i) {
               return StringView(sparse || (i + seed) % 2 ? "O" : "F");
             }),
         makeFlatVector<int32_t>(
             rows,
             [=](auto i) { return 90001 + ((i + seed) * 17) % 10000000; }),
         makeFlatVector<int32_t>(
             rows, [=](auto i) { return (i + seed) % 11; })});
  }

  core::PlanNodePtr plan(
      const std::vector<RowVectorPtr>& batches,
      int producers = 1,
      std::string expression =
          "(cast(l_extendedprice as double) / 100.0) * "
          "(1.0 - (cast(l_discount as double) / 100.0))") {
    auto ids = std::make_shared<core::PlanNodeIdGenerator>();
    std::vector<core::PlanNodePtr> partials;
    for (int p = 0; p < producers; ++p) {
      partials.push_back(
          PlanBuilder(ids, pool())
              .values(batches)
              .project(
                  {"l_returnflag",
                   "l_linestatus",
                   expression + " as discounted"})
              .partialAggregation(
                  {"l_returnflag", "l_linestatus"}, {"sum(discounted)"})
              .planNode());
    }
    return PlanBuilder(ids, pool())
        .localPartition({"l_returnflag", "l_linestatus"}, partials)
        .finalAggregation()
        .planNode();
  }

  RowVectorPtr q1Fixture(int rows, int seed = 0) {
    auto first = fixture(rows, seed);
    return makeRowVector(
        {"l_returnflag",
         "l_linestatus",
         "l_extendedprice",
         "l_discount",
         "l_quantity",
         "l_tax"},
        {first->childAt(0),
         first->childAt(1),
         first->childAt(2),
         first->childAt(3),
         makeFlatVector<int32_t>(
             rows, [=](auto i) { return 1 + (i + seed) % 50; }),
         makeFlatVector<int32_t>(
             rows, [=](auto i) { return (i + seed) % 9; })});
  }

  core::PlanNodePtr q1Plan(
      const std::vector<RowVectorPtr>& batches,
      int producers = 1) {
    auto ids = std::make_shared<core::PlanNodeIdGenerator>();
    std::vector<core::PlanNodePtr> partials;
    for (int p = 0; p < producers; ++p) {
      partials.push_back(
          PlanBuilder(ids, pool())
              .values(batches)
              .project(
                  {"l_returnflag",
                   "l_linestatus",
                   "cast(l_quantity as double) AS l_quantity",
                   "cast(l_extendedprice as double) / 100.0 AS l_extendedprice",
                   "cast(l_discount as double) / 100.0 AS l_discount",
                   "cast(l_tax as double) / 100.0 AS l_tax"})
              .project(
                  {"l_returnflag",
                   "l_linestatus",
                   "l_quantity",
                   "l_extendedprice",
                   "l_extendedprice * (1.0 - l_discount) AS l_sum_disc_price",
                   "l_extendedprice * (1.0 - l_discount) * (1.0 + l_tax) AS l_sum_charge",
                   "l_discount"})
              .partialAggregation(
                  {"l_returnflag", "l_linestatus"},
                  {"sum(l_quantity)",
                   "sum(l_extendedprice)",
                   "sum(l_sum_disc_price)",
                   "sum(l_sum_charge)",
                   "avg(l_quantity)",
                   "avg(l_extendedprice)",
                   "avg(l_discount)",
                   "count(0)"})
              .planNode());
    }
    return PlanBuilder(ids, pool())
        .localPartition({}, partials)
        .finalAggregation()
        .planNode();
  }

  TaskPtr check(const core::PlanNodePtr& node, int drivers = 1) {
    auto cpu = AssertQueryBuilder(node)
                   .config(cudf_velox::CudfConfig::kCudfEnabled, false)
                   .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, true)
                   .maxDrivers(drivers)
                   .copyResults(pool());
    auto ordinary = AssertQueryBuilder(node)
                        .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, 1)
                        .maxDrivers(drivers)
                        .copyResults(pool());
    EXPECT_TRUE(assertEqualResults({cpu}, {ordinary}));
    TaskPtr task;
    auto fused = AssertQueryBuilder(node)
                     .config(kAstSumPrototype, true)
                     .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, 1)
                     .maxDrivers(drivers)
                     .copyResults(pool(), task);
    EXPECT_TRUE(assertEqualResults({cpu}, {fused}));
    int partialOperators = 0;
    int finalOperators = 0;
    int localPartitions = 0;
    for (const auto& pipeline : task->taskStats().pipelineStats) {
      for (const auto& op : pipeline.operatorStats) {
        EXPECT_NE(op.operatorType, "CudfFilterProject");
        if (op.operatorType == "CudfAstSumPartial") {
          ++partialOperators;
        } else if (op.operatorType == "CudfGroupbyFINAL") {
          ++finalOperators;
        } else if (op.operatorType == "CudfLocalPartition") {
          ++localPartitions;
        }
      }
    }
    EXPECT_GT(partialOperators, 0);
    EXPECT_GT(finalOperators, 0);
    EXPECT_GT(localPartitions, 0);
    return task;
  }
};

TEST_F(AstSumTest, scaledExpressionAndExchange) {
  // Distinct producers emit the same keys. The existing final SUM must merge
  // their partials. Nonuniform batches also exercise rebinding the AST inputs.
  auto task =
      check(plan({fixture(1), fixture(8193, 13), fixture(257, 7)}, 3), 4);
  int batches = 0;
  int programs = 0;
  for (const auto& pipeline : task->taskStats().pipelineStats) {
    for (const auto& op : pipeline.operatorStats) {
      if (op.operatorType == "CudfAstSumPartial") {
        batches += op.runtimeStats.at("astSumInputRows").count;
        programs += op.runtimeStats.at("astSumPrograms").sum;
      }
    }
  }
  EXPECT_EQ(batches, 9);
  EXPECT_EQ(programs, 3);
}

TEST_F(AstSumTest, absentGroupsAndEmptyInput) {
  check(plan({fixture(37, 0, true), fixture(1, 9, true)}));
  check(plan({fixture(0)}));
}

TEST_F(AstSumTest, expressionBindingsAreNotHardcoded) {
  check(plan(
      {fixture(4097)},
      1,
      "(1.0 - cast(l_discount as double) / 100.0) * "
      "(cast(l_extendedprice as double) / 100.0) + 7.25"));
}

TEST_F(AstSumTest, reductionDoesNotAllocateProductColumn) {
  constexpr int rows = 1 << 20;
  auto task = check(plan({fixture(rows)}));
  bool measured = false;
  for (const auto& pipeline : task->taskStats().pipelineStats) {
    for (const auto& op : pipeline.operatorStats) {
      if (op.operatorType == "CudfAstSumPartial") {
        const auto peak = op.runtimeStats.at("astSumReductionPeakBytes").max;
        EXPECT_LT(peak, int64_t(rows) * sizeof(double));
        EXPECT_EQ(op.runtimeStats.at("astSumPartialRows").sum, 6);
        EXPECT_EQ(op.runtimeStats.at("astSumInputRows").sum, rows);
        std::cout << "AST_SUM_ALLOCATION_CHECK rows=" << rows
                  << " product_column_bytes=" << int64_t(rows) * sizeof(double)
                  << " reduction_peak_bytes=" << peak << " partial_rows=6\n";
        measured = true;
      }
    }
  }
  EXPECT_TRUE(measured);
}

TEST_F(AstSumTest, completeQ1WithProjectionChain) {
  auto task = check(
      q1Plan({q1Fixture(1), q1Fixture(8193, 13), q1Fixture(257, 7)}, 3), 4);
  int batches = 0;
  int programs = 0;
  for (const auto& pipeline : task->taskStats().pipelineStats) {
    for (const auto& op : pipeline.operatorStats) {
      if (op.operatorType == "CudfAstSumPartial") {
        batches += op.runtimeStats.at("astSumInputRows").count;
        programs += op.runtimeStats.at("astSumPrograms").sum;
        EXPECT_EQ(op.runtimeStats.at("astSumExpressions").min, 5);
        EXPECT_EQ(op.runtimeStats.at("astSumProjectionNodes").min, 2);
      }
    }
  }
  EXPECT_EQ(batches, 9);
  EXPECT_EQ(programs, 3);
  check(q1Plan({q1Fixture(0)}));
  check(q1Plan({q1Fixture(1)}));
}

TEST_F(AstSumTest, completeQ1MillionRows) {
  check(q1Plan({q1Fixture(1 << 20)}));
}

TEST_F(AstSumTest, boundedGpuPartials) {
  std::vector<RowVectorPtr> batches;
  for (int i = 0; i < 130; ++i)
    batches.push_back(q1Fixture(13, i));
  auto task = check(q1Plan(batches));
  bool checked = false;
  for (const auto& pipeline : task->taskStats().pipelineStats) {
    for (const auto& op : pipeline.operatorStats) {
      if (op.operatorType == "CudfAstSumPartial") {
        EXPECT_EQ(op.runtimeStats.at("astSumBufferedStates").max, 64);
        EXPECT_EQ(op.runtimeStats.at("astSumStateMergeNanos").count, 3);
        EXPECT_EQ(op.runtimeStats.at("astSumPartialRows").sum, 6);
        checked = true;
      }
    }
  }
  EXPECT_TRUE(checked);
}

TEST_F(AstSumTest, rejectsUnexpectedKeysAndNulls) {
  auto badKey = fixture(5);
  badKey->childAt(0)->asFlatVector<StringView>()->set(0, StringView("X"));
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan({badKey}))
          .config(kAstSumPrototype, true)
          .copyResults(pool()),
      "Reduction UDF evaluation failed at row 0");
  auto nullable = fixture(5);
  nullable->childAt(2)->setNull(0, true);
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan({nullable}))
          .config(kAstSumPrototype, true)
          .copyResults(pool()),
      "AST SUM prototype requires non-null inputs");
}
} // namespace
} // namespace facebook::velox::exec::test
