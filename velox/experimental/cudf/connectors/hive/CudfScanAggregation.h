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
#pragma once
#include "velox/experimental/cudf/connectors/hive/CudfEncodedConsumer.h"

#include "velox/connectors/hive/TableHandle.h"
#include "velox/core/QueryConfig.h"

namespace facebook::velox::cudf_velox::connector::hive {

// Declarative, versioned Q1 specialization. No driver, compiled code or device
// pointers are stored in the plan. The declared group domain is ANR x FO.
struct CudfScanAggregateSpec {
  struct Output {
    std::string kind;
    size_t sumIndex;
  };
  RowTypePtr inputType;
  std::vector<core::TypedExprPtr> expressions;
  std::vector<Output> outputs;
  std::array<int, 2> keyIndices{};
  size_t projectionCount{0};
  // When present, must be the same handle as
  // CudfAggregateTableHandle::rawTable. Serde stores predicate ownership, not a
  // second independent predicate.
  std::shared_ptr<const velox::connector::hive::HiveTableHandle> filterHandle;
  std::unordered_map<std::string, std::string> settings;
  bool encoded{false};
};

class CudfAggregateOutputHandle final : public velox::connector::ColumnHandle {
 public:
  explicit CudfAggregateOutputHandle(std::string name)
      : name_(std::move(name)) {}
  const std::string& name() const override {
    return name_;
  }
  folly::dynamic serialize() const override;
  static std::shared_ptr<CudfAggregateOutputHandle> create(
      const folly::dynamic& obj);

 private:
  std::string name_;
};

class CudfAggregateTableHandle final
    : public velox::connector::ConnectorTableHandle {
 public:
  CudfAggregateTableHandle(
      std::shared_ptr<const velox::connector::hive::HiveTableHandle> rawTable,
      velox::connector::ColumnHandleMap rawAssignments,
      RowTypePtr outputType,
      CudfScanAggregateSpec spec);
  const std::string& name() const override {
    return rawTable->name();
  }
  std::string toString() const override;
  folly::dynamic serialize() const override;
  static std::shared_ptr<CudfAggregateTableHandle> create(
      const folly::dynamic& obj,
      void* context);
  static void registerSerDe();
  void validateOutput(
      const RowTypePtr& type,
      const velox::connector::ColumnHandleMap& assignments) const;
  void validateSettings(const core::QueryConfig& config) const;

  const std::shared_ptr<const velox::connector::hive::HiveTableHandle> rawTable;
  const velox::connector::ColumnHandleMap rawAssignments;
  const RowTypePtr outputType;
  const CudfScanAggregateSpec spec;
};

// Shared unwrapping for capability checks, adapters and reader construction.
struct CudfResolvedScan {
  RowTypePtr rawType;
  velox::connector::ConnectorTableHandlePtr rawTable;
  std::shared_ptr<const CudfAggregateTableHandle> aggregate;
};
CudfResolvedScan resolveCudfScan(
    const RowTypePtr& outputType,
    const velox::connector::ConnectorTableHandlePtr& table);

class CudfScanAggregation {
 public:
  using StatSink = std::function<void(const std::string&, RuntimeCounter)>;
  virtual ~CudfScanAggregation() = default;
  virtual bool finished() const = 0;
  virtual std::shared_ptr<const CudfEncodedConsumer> encodedConsumer() = 0;
  virtual void consume(RowVectorPtr input) = 0;
  virtual void consumeEncoded(
      std::unique_ptr<cudf::table> states,
      uint64_t rows,
      cuda::stream_ref stream) = 0;
  virtual RowVectorPtr finish() = 0;
  virtual void resetSplit() = 0;
  virtual void clear() = 0;
};
std::unique_ptr<CudfScanAggregation> makeScanAggregation(
    memory::MemoryPool* pool,
    RowTypePtr outputType,
    CudfScanAggregateSpec spec,
    CudfScanAggregation::StatSink stats);
} // namespace facebook::velox::cudf_velox::connector::hive
