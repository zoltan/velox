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
#include "velox/experimental/cudf/connectors/hive/CudfScanAggregation.h"

namespace facebook::velox::cudf_velox::connector::hive {
using namespace velox::connector;
folly::dynamic CudfAggregateOutputHandle::serialize() const {
  auto obj = serializeBase("CudfAggregateOutputHandle");
  obj["slot"] = name_;
  return obj;
}
std::shared_ptr<CudfAggregateOutputHandle> CudfAggregateOutputHandle::create(
    const folly::dynamic& obj) {
  return std::make_shared<CudfAggregateOutputHandle>(obj["slot"].asString());
}
CudfAggregateTableHandle::CudfAggregateTableHandle(
    std::shared_ptr<const velox::connector::hive::HiveTableHandle> table,
    ColumnHandleMap assignments,
    RowTypePtr type,
    CudfScanAggregateSpec program)
    : ConnectorTableHandle(table->connectorId()),
      rawTable(std::move(table)),
      rawAssignments(std::move(assignments)),
      outputType(std::move(type)),
      spec(std::move(program)) {
  VELOX_USER_CHECK(
      !spec.filterHandle || spec.filterHandle == rawTable,
      "Consumer predicate must use the raw table handle");
  VELOX_USER_CHECK_NOT_NULL(spec.inputType);
  VELOX_USER_CHECK_EQ(outputType->size(), spec.outputs.size() + 2);
  VELOX_USER_CHECK(!spec.expressions.empty());
  for (int k = 0; k < 2; ++k) {
    VELOX_USER_CHECK_GE(spec.keyIndices[k], 0);
    VELOX_USER_CHECK_LT(spec.keyIndices[k], spec.inputType->size());
    VELOX_USER_CHECK(spec.inputType->childAt(spec.keyIndices[k])->isVarchar());
    VELOX_USER_CHECK(outputType->childAt(k)->isVarchar());
  }
  for (size_t i = 0; i < spec.outputs.size(); ++i) {
    const auto& o = spec.outputs[i];
    VELOX_USER_CHECK(o.kind == "sum" || o.kind == "avg" || o.kind == "count");
    VELOX_USER_CHECK_LT(o.sumIndex, spec.expressions.size());
    const auto& type = outputType->childAt(i + 2);
    VELOX_USER_CHECK(
        o.kind == "sum" ? type->isDouble()
            : o.kind == "count"
            ? type->isBigint()
            : (type->isRow() && type->size() == 2 &&
               type->childAt(0)->isDouble() && type->childAt(1)->isBigint()));
  }
}
std::string CudfAggregateTableHandle::toString() const {
  return fmt::format(
      "{}; cuDF pushed partial aggregation: {} sums, {} outputs, predicate={}, encoded={}",
      rawTable->toString(),
      spec.expressions.size(),
      spec.outputs.size(),
      bool(spec.filterHandle),
      spec.encoded);
}
void CudfAggregateTableHandle::validateOutput(
    const RowTypePtr& type,
    const ColumnHandleMap& assignments) const {
  VELOX_USER_CHECK(
      *outputType == *type, "Incompatible aggregate scan output schema");
  VELOX_USER_CHECK_EQ(assignments.size(), outputType->size());
  for (const auto& name : outputType->names()) {
    auto it = assignments.find(name);
    VELOX_USER_CHECK(
        it != assignments.end() &&
            dynamic_cast<const CudfAggregateOutputHandle*>(it->second.get()) &&
            it->second->name() == name,
        "Missing aggregate output binding: {}",
        name);
  }
}
void CudfAggregateTableHandle::validateSettings(
    const core::QueryConfig& config) const {
  // Restrict comparisons to semantic settings consumed by this numeric AST.
  core::QueryConfig snapshot(spec.settings);
  VELOX_USER_CHECK_EQ(
      config.isLegacyCast(),
      snapshot.isLegacyCast(),
      "Aggregate scan semantic settings changed after lowering");
  VELOX_USER_CHECK_EQ(config.sessionTimezone(), snapshot.sessionTimezone());
  VELOX_USER_CHECK_EQ(
      config.adjustTimestampToTimezone(), snapshot.adjustTimestampToTimezone());
}
folly::dynamic CudfAggregateTableHandle::serialize() const {
  auto o = serializeBase("CudfAggregateTableHandle");
  o["version"] = 1;
  o["rawTable"] = rawTable->serialize();
  o["inputType"] = spec.inputType->serialize();
  o["outputType"] = outputType->serialize();
  o["rawAssignments"] = folly::dynamic::object();
  for (const auto& [n, h] : rawAssignments)
    o["rawAssignments"][n] = h->serialize();
  o["expressions"] = folly::dynamic::array();
  for (const auto& e : spec.expressions)
    o["expressions"].push_back(e->serialize());
  o["outputs"] = folly::dynamic::array();
  for (const auto& a : spec.outputs)
    o["outputs"].push_back(
        folly::dynamic::object("kind", a.kind)("sum", int64_t(a.sumIndex)));
  o["keys"] = folly::dynamic::array(spec.keyIndices[0], spec.keyIndices[1]);
  o["projectionCount"] = int64_t(spec.projectionCount);
  o["deferPredicate"] = bool(spec.filterHandle);
  o["encoded"] = spec.encoded;
  o["settings"] = folly::dynamic::object();
  for (const auto& [k, v] : spec.settings)
    o["settings"][k] = v;
  return o;
}
std::shared_ptr<CudfAggregateTableHandle> CudfAggregateTableHandle::create(
    const folly::dynamic& o,
    void* context) {
  VELOX_USER_CHECK_EQ(
      o["version"].asInt(),
      1,
      "Unsupported cuDF aggregate specification version");
  auto table =
      ISerializable::deserialize<velox::connector::hive::HiveTableHandle>(
          o["rawTable"], context);
  ColumnHandleMap assignments;
  for (const auto& [k, v] : o["rawAssignments"].items())
    assignments.emplace(
        k.asString(), ISerializable::deserialize<ColumnHandle>(v, context));
  CudfScanAggregateSpec spec;
  spec.inputType = ISerializable::deserialize<RowType>(o["inputType"], context);
  spec.expressions = ISerializable::deserialize<std::vector<core::ITypedExpr>>(
      o["expressions"], context);
  for (const auto& a : o["outputs"])
    spec.outputs.push_back({a["kind"].asString(), size_t(a["sum"].asInt())});
  VELOX_USER_CHECK_EQ(o["keys"].size(), 2);
  for (int i = 0; i < 2; ++i)
    spec.keyIndices[i] = o["keys"][i].asInt();
  spec.projectionCount = o["projectionCount"].asInt();
  if (o["deferPredicate"].asBool())
    spec.filterHandle = table;
  spec.encoded = o["encoded"].asBool();
  for (const auto& [k, v] : o["settings"].items())
    spec.settings.emplace(k.asString(), v.asString());
  return std::make_shared<CudfAggregateTableHandle>(
      std::move(table),
      std::move(assignments),
      ISerializable::deserialize<RowType>(o["outputType"], context),
      std::move(spec));
}
void CudfAggregateTableHandle::registerSerDe() {
  DeserializationRegistryForSharedPtr().Register(
      "CudfAggregateOutputHandle", CudfAggregateOutputHandle::create);
  DeserializationWithContextRegistryForSharedPtr().Register(
      "CudfAggregateTableHandle", create);
}
CudfResolvedScan resolveCudfScan(
    const RowTypePtr& type,
    const ConnectorTableHandlePtr& table) {
  auto aggregate =
      std::dynamic_pointer_cast<const CudfAggregateTableHandle>(table);
  if (!aggregate)
    return {type, table, nullptr};
  VELOX_USER_CHECK(
      *type == *aggregate->outputType,
      "Incompatible aggregate scan output schema");
  return {aggregate->spec.inputType, aggregate->rawTable, aggregate};
}
#ifndef VELOX_CUDF_AST_SUM_PROTOTYPE
std::unique_ptr<CudfScanAggregation> makeScanAggregation(
    memory::MemoryPool*,
    RowTypePtr,
    CudfScanAggregateSpec,
    CudfScanAggregation::StatSink) {
  VELOX_UNSUPPORTED("cuDF scan aggregation backend is not built");
}
#endif
} // namespace facebook::velox::cudf_velox::connector::hive
