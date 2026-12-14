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
#include "velox/experimental/cudf/vector/CudfVector.h"

#include <cudf/io/experimental/hybrid_scan_multifile.hpp>

#include <span>

namespace facebook::velox::cudf_velox::connector::hive {
// A stateless compiled consumer: safe to share when preloaded splits move
// drivers. It completes reads of borrowed pages before returning; only GPU
// partials escape.
class CudfEncodedConsumer {
 public:
  virtual ~CudfEncodedConsumer() = default;
  virtual std::unique_ptr<cudf::table> consume(
      std::span<const cudf::io::parquet::experimental::encoded_page_view> pages,
      std::span<const std::string> columnNames,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const = 0;
  virtual RowTypePtr stateType() const = 0;
};

} // namespace facebook::velox::cudf_velox::connector::hive
