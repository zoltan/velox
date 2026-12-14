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
#pragma once
#include "velox/core/PlanNode.h"
#include "velox/core/QueryCtx.h"

namespace facebook::velox::cudf_velox::test {

// Opt-in test/benchmark proof of AST/reduction composition. Requires the cuDF
// scalar UDF reduction fork and its private row-IR header.
inline constexpr char kAstSumPrototype[] = "cudf.test.ast_sum_prototype";
inline constexpr char kAstScanPrototype[] = "cudf.test.ast_scan_prototype";
inline constexpr char kAstFilterPrototype[] = "cudf.test.ast_filter_prototype";
inline constexpr char kEncodedScanPrototype[] =
    "cudf.test.encoded_scan_prototype";
// Caller supplies effective query/session settings and query-scoped registry.
core::PlanNodePtr lowerAstScan(
    const core::PlanNodePtr& plan,
    core::QueryCtx& ctx,
    memory::MemoryPool* pool);
void registerAstSumPrototype();
void unregisterAstSumPrototype();

} // namespace facebook::velox::cudf_velox::test
