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
#include "velox/experimental/cudf/connectors/hive/EncodedScan.h"
#include "velox/experimental/cudf/connectors/hive/EncodedScanAbi.h"

#include "jit/cache.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/udf.hpp>

#include <rmm/device_buffer.hpp>

#include <array>
#include <fstream>
#include <map>
#include <mutex>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {
constexpr std::array<const char*, 7> names{
    "l_quantity",
    "l_extendedprice",
    "l_discount",
    "l_tax",
    "l_returnflag",
    "l_linestatus",
    "l_shipdate"};
class EncodedConsumer final : public connector::hive::CudfEncodedConsumer {
 public:
  EncodedConsumer(const std::string& source, int sums) : sums_(sums) {
    VELOX_CHECK_GT(sums, 0);
    VELOX_CHECK_LE(sums, 5);
    static std::once_flag initialized;
    std::call_once(initialized, [] { rtcx::initialize(); });
    std::ifstream file(VELOX_ENCODED_DECODER_FATBIN, std::ios::binary);
    VELOX_CHECK(file.good(), "Missing encoded decoder fragment");
    std::string fatbin{std::istreambuf_iterator<char>(file), {}};
    auto ir = cudf::compile_cuda_to_lto_ir(source.c_str(), {}, {}, {}, false);
    std::array<rtcx::memory_fragment, 2> fragments{
        {{.data =
              {reinterpret_cast<uint8_t const*>(fatbin.data()), fatbin.size()},
          .type = rtcx::binary_type::FATBIN,
          .name = nullptr},
         {.data = ir.view().data,
          .type = rtcx::binary_type::LTO_IR,
          .name = nullptr}}};
    kernel_ = std::make_unique<cudf::kernel>(
        cudf::get_lto_linked_kernel("velox_encoded_scan", {}, fragments));
    std::vector<std::string> fields;
    std::vector<TypePtr> types;
    for (int g = 0; g < 6; ++g)
      for (int s = 0; s <= sums_; ++s) {
        fields.push_back("state" + std::to_string(fields.size()));
        types.push_back(s == sums_ ? TypePtr(BIGINT()) : TypePtr(DOUBLE()));
      }
    type_ = ROW(std::move(fields), std::move(types));
  }
  RowTypePtr stateType() const override {
    return type_;
  }
  std::unique_ptr<cudf::table> consume(
      std::span<const cudf::io::parquet::experimental::encoded_page_view> pages,
      std::span<const std::string> columnNames,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    if (columnNames.size() != 7 || pages.empty())
      return nullptr;
    std::array<int, 7> mapping;
    for (int i = 0; i < 7; ++i) {
      auto it = std::find(names.begin(), names.end(), columnNames[i]);
      if (it == names.end())
        return nullptr;
      mapping[i] = it - names.begin();
    }
    std::map<uint64_t, std::array<EncodedScanPage, 7>> tiles;
    for (auto const& p : pages) {
      if (p.column < 0 || p.column >= 7 || p.rows <= 0)
        return nullptr;
      int col = mapping[p.column];
      bool flag = col == 4 || col == 5;
      if (flag) {
        if (p.decoded_type != cudf::type_id::STRING)
          return nullptr;
        if (p.physical_type != 6 || (p.encoding != 8 && p.encoding != 2) ||
            !p.dictionary || p.dictionary_entries < 1 ||
            p.dictionary_entries > 16)
          return nullptr;
      } else if (
          p.physical_type != 1 || p.encoding != 5 ||
          (p.decoded_type != cudf::type_id::INT32 &&
           p.decoded_type != cudf::type_id::TIMESTAMP_DAYS))
        return nullptr;
      auto& out = tiles[p.row_start][col];
      if (out.data)
        return nullptr;
      out = {
          p.data,
          p.data + p.bytes,
          p.dictionary,
          p.dictionary ? p.dictionary + p.dictionary_bytes : nullptr,
          p.rows,
          p.dictionary_entries};
    }
    std::vector<EncodedScanPage> aligned;
    for (auto const& [start, tile] : tiles) {
      for (auto const& p : tile)
        if (!p.data || p.rows != tile[0].rows)
          return nullptr;
      aligned.insert(aligned.end(), tile.begin(), tile.end());
    }
    // Every layout check precedes the first aggregate update; fallback is
    // atomic.
    rmm::device_buffer devicePages(
        aligned.data(), aligned.size() * sizeof(EncodedScanPage), stream, mr);
    int error = 0;
    rmm::device_buffer errorBuffer(&error, sizeof(error), stream, mr);
    EncodedScanOutputs output{};
    output.sums = sums_;
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (int g = 0; g < 6; ++g)
      for (int s = 0; s <= sums_; ++s) {
        auto col = cudf::make_numeric_column(
            cudf::data_type{
                s == sums_ ? cudf::type_id::INT64 : cudf::type_id::FLOAT64},
            tiles.size(),
            cudf::mask_state::UNALLOCATED,
            stream,
            mr);
        output.columns[columns.size()] =
            static_cast<uint64_t*>(col->mutable_view().head());
        columns.push_back(std::move(col));
      }
    auto* ptr = static_cast<const EncodedScanPage*>(devicePages.data());
    auto* err = static_cast<int*>(errorBuffer.data());
    unsigned count = tiles.size();
    kernel_->launch_with(
        {count, 1, 1}, {256, 1, 1}, 0, stream, ptr, count, output, err);
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        &error, err, sizeof(error), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    VELOX_CHECK_EQ(error, 0, "Fused encoded-page consumer failed");
    return std::make_unique<cudf::table>(std::move(columns));
  }

 private:
  int sums_;
  RowTypePtr type_;
  std::unique_ptr<cudf::kernel> kernel_;
};
} // namespace
std::shared_ptr<const connector::hive::CudfEncodedConsumer> makeEncodedConsumer(
    const std::string& callbacks,
    int sums) {
  return std::make_shared<EncodedConsumer>(callbacks, sums);
}
} // namespace facebook::velox::cudf_velox::connector::hive
