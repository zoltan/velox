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
/* SPDX-License-Identifier: Apache-2.0 */
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnector.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveDataSource.h"
#include "velox/experimental/cudf/connectors/hive/CudfScanAggregation.h"
#include "velox/experimental/cudf/exec/CudfFilterProject.h"
#include "velox/experimental/cudf/exec/CudfGroupby.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/expression/AstExpression.h"
#include "velox/experimental/cudf/tests/AstSumPrototype.h"

#include "velox/connectors/ConnectorRegistry.h"
#include "velox/exec/Task.h"
#include "velox/expression/Expr.h"

#include <unordered_set>

namespace facebook::velox::cudf_velox::test {
namespace {
// Reuse Velox's typed-expression copying, retaining casts, constants and order.
// rewriteInputNames only renames explicit ROW field accesses; replacing a field
// by a full projection expression needs this small recursive substitution.
core::TypedExprPtr substitute(
    const core::TypedExprPtr& expression,
    const core::ProjectNode& project) {
  if (auto field = std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(
          expression)) {
    VELOX_CHECK(
        field->isInputColumn(), "Nested fields are outside this prototype");
    auto replacement = project.projections().at(
        project.outputType()->getChildIdx(field->name()));
    VELOX_CHECK(expression->type()->equivalent(*replacement->type()));
    return replacement;
  }
  if (expression->inputs().empty()) {
    return expression;
  }
  std::vector<core::TypedExprPtr> inputs;
  for (const auto& input : expression->inputs()) {
    inputs.push_back(substitute(input, project));
  }
  return expression->withInputs(std::move(inputs));
}

using connector::hive::CudfScanAggregateSpec;
struct Program : CudfScanAggregateSpec {
  std::vector<std::shared_ptr<const core::ProjectNode>> projects;
  explicit Program(const core::AggregationNode& aggregate) {
    auto source = aggregate.sources()[0];
    while (auto project =
               std::dynamic_pointer_cast<const core::ProjectNode>(source)) {
      projects.push_back(project);
      source = project->sources()[0];
    }
    VELOX_CHECK(!projects.empty());
    projectionCount = projects.size();
    // A FilterProject can own a preceding FilterNode too. Do not erase it.
    VELOX_CHECK(
        !std::dynamic_pointer_cast<const core::FilterNode>(source),
        "Prototype does not replace a combined filter/project");
    inputType = source->outputType();
    auto inlineProjects = [&](core::TypedExprPtr expression) {
      for (const auto& project : projects) {
        expression = substitute(expression, *project);
      }
      return expression;
    };
    VELOX_CHECK_EQ(aggregate.groupingKeys().size(), 2);
    for (int i = 0; i < 2; ++i) {
      auto key = std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(
          inlineProjects(aggregate.groupingKeys()[i]));
      VELOX_CHECK_NOT_NULL(key);
      VELOX_CHECK(key->type()->isVarchar());
      keyIndices[i] = inputType->getChildIdx(key->name());
    }
    for (const auto& aggregateOutput : aggregate.aggregates()) {
      VELOX_CHECK(
          !aggregateOutput.distinct && !aggregateOutput.mask &&
              aggregateOutput.sortingKeys.empty(),
          "Prototype only supports unmasked, unsorted SUM/AVG/COUNT");
      const auto& call = aggregateOutput.call;
      const auto& kind = call->name();
      if (kind == "count") {
        VELOX_CHECK_LE(call->inputs().size(), 1);
        if (!call->inputs().empty()) {
          auto value = std::dynamic_pointer_cast<const core::ConstantTypedExpr>(
              inlineProjects(call->inputs()[0]));
          VELOX_CHECK(
              value && !value->isNull(),
              "Prototype supports COUNT(*) or COUNT(non-null constant)");
        }
        outputs.push_back({kind, 0});
        continue;
      }
      VELOX_CHECK(kind == "sum" || kind == "avg");
      VELOX_CHECK_EQ(call->inputs().size(), 1);
      auto expression = inlineProjects(call->inputs()[0]);
      VELOX_CHECK(
          expression->type()->isDouble(),
          "Prototype SUM/AVG inputs must be DOUBLE");
      size_t index = 0;
      while (index < expressions.size() &&
             !(*expressions[index] == *expression)) {
        ++index;
      }
      if (index == expressions.size()) {
        expressions.push_back(std::move(expression));
      }
      outputs.push_back({kind, index});
    }
    VELOX_CHECK(
        !expressions.empty(), "Prototype requires at least one SUM or AVG");
    // All inputs are checked non-null at runtime. Under that restriction SUM
    // and AVG may share sums, and all AVG/COUNT/presence fields share a count.
  }
};

class AstSumPartial : public CudfOperatorBase {
 public:
  AstSumPartial(
      int32_t id,
      exec::DriverCtx* ctx,
      std::shared_ptr<const core::AggregationNode> aggregate,
      Program program)
      : CudfOperatorBase(
            id,
            ctx,
            aggregate->outputType(),
            aggregate->id(),
            "CudfAstSumPartial"),
        state_(
            connector::hive::makeScanAggregation(
                pool(),
                aggregate->outputType(),
                std::move(program),
                [this](const std::string& name, RuntimeCounter value) {
                  addRuntimeStat(name, value);
                })) {}

  bool needsInput() const override {
    return !noMoreInput_;
  }
  bool isFinished() override {
    return state_->finished();
  }
  exec::BlockingReason isBlocked(ContinueFuture*) override {
    return exec::BlockingReason::kNotBlocked;
  }

 protected:
  void doAddInput(RowVectorPtr input) override {
    state_->consume(std::move(input));
  }
  RowVectorPtr doGetOutput() override {
    return noMoreInput_ ? state_->finish() : nullptr;
  }
  void doClose() override {
    state_->clear();
    CudfOperatorBase::doClose();
  }

 private:
  std::unique_ptr<connector::hive::CudfScanAggregation> state_;
};

bool numericAst(const core::TypedExprPtr& expression) {
  if (!ASTExpression::canEvaluate(expression))
    return false;
  auto type = expression->type();
  if (type->isDecimal() ||
      (type->kind() != TypeKind::INTEGER && type->kind() != TypeKind::BIGINT &&
       type->kind() != TypeKind::DOUBLE))
    return false;
  if (expression->isFieldAccessKind())
    return true;
  if (auto constant = std::dynamic_pointer_cast<const core::ConstantTypedExpr>(
          expression)) {
    if (constant->isNull())
      return false;
  }
  return std::all_of(
      expression->inputs().begin(), expression->inputs().end(), numericAst);
}

bool onlyInputFields(const core::TypedExprPtr& expression) {
  if (auto field = std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(
          expression)) {
    return field->isInputColumn();
  }
  return std::all_of(
      expression->inputs().begin(),
      expression->inputs().end(),
      onlyInputFields);
}

void collectInputNames(
    const core::TypedExprPtr& expr,
    std::unordered_set<std::string>& names) {
  if (auto field =
          std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(expr)) {
    names.insert(field->name());
    return;
  }
  for (const auto& input : expr->inputs())
    collectInputNames(input, names);
}

// This execution rewrite does not do general dead-expression elimination.
// Keep unused computed projections observable: even an unused expression can
// throw. Only direct field forwarding and literal constants may be dropped.
bool preservesProjectionEvaluation(
    const core::AggregationNode& aggregate,
    const std::vector<std::shared_ptr<const core::ProjectNode>>& projects) {
  std::unordered_set<std::string> used;
  for (const auto& key : aggregate.groupingKeys())
    collectInputNames(key, used);
  for (const auto& a : aggregate.aggregates())
    collectInputNames(a.call, used);
  for (const auto& project : projects) {
    std::unordered_set<std::string> inputs;
    for (size_t i = 0; i < project->projections().size(); ++i) {
      const auto& expr = project->projections()[i];
      if (used.contains(project->outputType()->nameOf(i))) {
        collectInputNames(expr, inputs);
      } else if (
          !expr->isFieldAccessKind() &&
          !std::dynamic_pointer_cast<const core::ConstantTypedExpr>(expr)) {
        return false;
      }
    }
    used = std::move(inputs);
  }
  return true;
}

// Decline unsupported plans before replacing any operators. This opt-in
// specialization still requires non-null inputs and the declared Q1 key domain.
std::optional<Program> supportedProgram(
    const core::AggregationNode& aggregate) {
  auto source = aggregate.sources()[0];
  std::vector<std::shared_ptr<const core::ProjectNode>> projects;
  while (auto project =
             std::dynamic_pointer_cast<const core::ProjectNode>(source)) {
    if (!std::all_of(
            project->projections().begin(),
            project->projections().end(),
            onlyInputFields))
      return std::nullopt;
    projects.push_back(project);
    source = project->sources()[0];
  }
  if (projects.empty() ||
      std::dynamic_pointer_cast<const core::FilterNode>(source) ||
      aggregate.groupingKeys().size() != 2)
    return std::nullopt;
  if (!preservesProjectionEvaluation(aggregate, projects))
    return std::nullopt;
  auto expand = [&](core::TypedExprPtr expression) {
    for (const auto& project : projects)
      expression = substitute(expression, *project);
    return expression;
  };
  for (int i = 0; i < 2; ++i) {
    auto field = std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(
        expand(aggregate.groupingKeys()[i]));
    if (!field || !field->isInputColumn() || !field->type()->isVarchar() ||
        field->name() != (i == 0 ? "l_returnflag" : "l_linestatus"))
      return std::nullopt;
  }
  bool hasSum = false;
  for (const auto& a : aggregate.aggregates()) {
    if (a.distinct || a.mask || !a.sortingKeys.empty())
      return std::nullopt;
    const auto& call = a.call;
    if (call->name() == "count") {
      if (call->inputs().size() > 1)
        return std::nullopt;
      if (!call->inputs().empty()) {
        auto value = std::dynamic_pointer_cast<const core::ConstantTypedExpr>(
            expand(call->inputs()[0]));
        if (!value || value->isNull())
          return std::nullopt;
      }
    } else {
      if ((call->name() != "sum" && call->name() != "avg") ||
          call->inputs().size() != 1)
        return std::nullopt;
      auto expression = expand(call->inputs()[0]);
      if (!expression->type()->isDouble() || !numericAst(expression))
        return std::nullopt;
      hasSum = true;
    }
  }
  if (!hasSum)
    return std::nullopt;
  return Program(aggregate);
}

} // namespace

namespace {
bool canDeferPredicate(
    const core::TableScanNode& scan,
    const velox::connector::hive::HiveTableHandle& table) {
  using HiveColumn = velox::connector::hive::HiveColumnHandle;
  if (table.remainingFilter() || table.subfieldFilters().empty())
    return false;
  for (const auto& [field, filter] : table.subfieldFilters()) {
    if (field.path().size() != 1 ||
        !scan.outputType()->containsChild(field.baseName()) ||
        filter->testNull() ||
        filter->kind() != common::FilterKind::kBigintRange)
      return false;
    auto type = scan.outputType()->findChild(field.baseName());
    if (type->isDecimal() ||
        (type->kind() != TypeKind::INTEGER && type->kind() != TypeKind::BIGINT))
      return false;
  }
  return true;
}
core::PlanNodePtr lowerNode(
    const core::PlanNodePtr& node,
    core::QueryCtx& ctx,
    memory::MemoryPool* pool) {
  using namespace connector::hive;
  using HiveTable = velox::connector::hive::HiveTableHandle;
  using HiveColumn = velox::connector::hive::HiveColumnHandle;
  const auto& config = ctx.queryConfig();
  if (auto agg = std::dynamic_pointer_cast<const core::AggregationNode>(node);
      agg && agg->step() == core::AggregationNode::Step::kPartial) {
    auto program = supportedProgram(*agg);
    if (!program)
      return node;
    auto scan = std::dynamic_pointer_cast<const core::TableScanNode>(
        program->projects.back()->sources()[0]);
    if (!scan)
      return node;
    auto table =
        std::dynamic_pointer_cast<const HiveTable>(scan->tableHandle());
    if (!table || typeid(*table) != typeid(HiveTable) ||
        table->remainingFilter() || table->sampleRate() != 1)
      return node;
    auto source =
        velox::connector::ConnectorRegistry::tryGet(ctx, table->connectorId());
    if (!std::dynamic_pointer_cast<CudfHiveConnector>(source))
      return node;
    // Declared specialization: only directly mapped ordinary columns.
    for (const auto& name : scan->outputType()->names()) {
      auto it = scan->assignments().find(name);
      if (it == scan->assignments().end())
        return node;
      auto col = std::dynamic_pointer_cast<const HiveColumn>(it->second);
      if (!col || col->name() != name ||
          col->columnType() != HiveColumn::ColumnType::kRegular ||
          !col->extractions().empty())
        return node;
    }
    const config::ConfigBase empty({});
    const auto* props = ctx.connectorSessionProperties(table->connectorId());
    auto connectorCtx =
        velox::connector::ConnectorQueryCtx::Builder()
            .operatorPool(pool)
            .sessionProperties(props ? props : &empty)
            .expressionEvaluator(
                std::make_unique<exec::SimpleExpressionEvaluator>(&ctx, pool))
            .build();
    if (CudfHiveDataSource::cannotReadReason(
            scan->outputType(), table, *connectorCtx))
      return node;
    // If predicates cannot move into the consumer, retain the entire original
    // plan. Ordinary decoded control remains available through AstSumPartial.
    if (!table->subfieldFilters().empty()) {
      if (!canDeferPredicate(*scan, *table))
        return node;
      if (config.get<bool>(kAstFilterPrototype, false) ||
          config.get<bool>(kEncodedScanPrototype, false))
        program->filterHandle = table;
    }
    program->encoded = config.get<bool>(kEncodedScanPrototype, false);
    program->settings = {
        {core::QueryConfig::kLegacyCast,
         config.isLegacyCast() ? "true" : "false"},
        {core::QueryConfig::kAdjustTimestampToTimezone,
         config.adjustTimestampToTimezone() ? "true" : "false"}};
    if (!config.sessionTimezone().empty())
      program->settings[core::QueryConfig::kSessionTimezone] =
          config.sessionTimezone();
    velox::connector::ColumnHandleMap bindings;
    for (const auto& name : agg->outputType()->names())
      bindings.emplace(name, std::make_shared<CudfAggregateOutputHandle>(name));
    auto handle = std::make_shared<CudfAggregateTableHandle>(
        table, scan->assignments(), agg->outputType(), std::move(*program));
    return std::make_shared<core::TableScanNode>(
        scan->id(), agg->outputType(), std::move(handle), std::move(bindings));
  }
  // Rebuild only known ancestors. Unknown shapes are declined as a whole.
  if (auto p = std::dynamic_pointer_cast<const core::AggregationNode>(node)) {
    auto child = lowerNode(p->sources()[0], ctx, pool);
    return child == p->sources()[0]
        ? node
        : core::AggregationNode::Builder(*p).source(child).build();
  }
  if (auto p = std::dynamic_pointer_cast<const core::OrderByNode>(node)) {
    auto child = lowerNode(p->sources()[0], ctx, pool);
    return child == p->sources()[0]
        ? node
        : core::OrderByNode::Builder(*p).source(child).build();
  }
  if (auto p =
          std::dynamic_pointer_cast<const core::LocalPartitionNode>(node)) {
    if (p->sources().size() != 1)
      return node;
    auto child = lowerNode(p->sources()[0], ctx, pool);
    return child == p->sources()[0]
        ? node
        : core::LocalPartitionNode::Builder(*p).sources({child}).build();
  }
  if (auto p = std::dynamic_pointer_cast<const core::ProjectNode>(node)) {
    auto child = lowerNode(p->sources()[0], ctx, pool);
    return child == p->sources()[0]
        ? node
        : core::ProjectNode::Builder(*p).source(child).build();
  }
  return node;
}
} // namespace

core::PlanNodePtr lowerAstScan(
    const core::PlanNodePtr& plan,
    core::QueryCtx& ctx,
    memory::MemoryPool* pool) {
  const auto& config = ctx.queryConfig();
  if (!config.get<bool>(kAstSumPrototype, false) ||
      !config.get<bool>(kAstScanPrototype, false) ||
      !config.get<bool>(
          CudfConfig::kCudfEnabled, CudfConfig::getInstance().enabled) ||
      config.queryTraceEnabled() || !cudfIsRegistered())
    return plan;
  return lowerNode(plan, ctx, pool);
}

void registerAstSumPrototype() {
  connector::hive::CudfAggregateTableHandle::registerSerDe();
  auto& adapters = exec::DriverFactory::adapters;
  auto original =
      std::find_if(adapters.begin(), adapters.end(), [](const auto& adapter) {
        return adapter.label == "cuDF";
      });
  VELOX_CHECK(original != adapters.end(), "Register cuDF before the prototype");
  adapters.insert(
      adapters.begin(),
      {kAstSumPrototype,
       {},
       [convert = original->adapt](
           const exec::DriverFactory& factory, exec::Driver& driver) {
         const auto& config =
             driver.driverCtx()->task->queryCtx()->queryConfig();
         if (!config.get<bool>(kAstSumPrototype, false))
           return false;
         const bool converted = convert(factory, driver);
         auto operators = driver.operators();
         for (int i = 1; i < operators.size(); ++i) {
           if (!dynamic_cast<CudfGroupby*>(operators[i]))
             continue;
           for (const auto& node : factory.planNodes) {
             if (node->id() != operators[i]->planNodeId())
               continue;
             auto aggregate =
                 std::dynamic_pointer_cast<const core::AggregationNode>(node);
             if (!aggregate ||
                 aggregate->step() != core::AggregationNode::Step::kPartial)
               continue;
             auto supported = supportedProgram(*aggregate);
             if (!supported)
               continue;
             auto program = std::move(*supported);
             const int begin = i - program.projects.size();
             if (begin < 0)
               continue;
             bool matchingOperators = true;
             for (int j = 0; j < program.projects.size(); ++j) {
               if (!dynamic_cast<CudfFilterProject*>(operators[i - 1 - j]) ||
                   program.projects[j]->id() !=
                       operators[i - 1 - j]->planNodeId()) {
                 matchingOperators = false;
                 break;
               }
             }
             if (!matchingOperators)
               continue;
             std::vector<std::unique_ptr<exec::Operator>> replacement;
             program.settings = config.rawConfigsCopy();
             replacement.push_back(
                 std::make_unique<AstSumPartial>(
                     begin, driver.driverCtx(), aggregate, std::move(program)));
             auto replaced = factory.replaceOperators(
                 driver, begin, i + 1, std::move(replacement));
             return true;
           }
         }
         return converted;
       }});
}

void unregisterAstSumPrototype() {
  std::erase_if(exec::DriverFactory::adapters, [](const auto& adapter) {
    return adapter.label == kAstSumPrototype;
  });
}
} // namespace facebook::velox::cudf_velox::test
