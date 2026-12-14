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
#include "velox/experimental/cudf/connectors/hive/EncodedScan.h"
#include "velox/experimental/cudf/expression/AstExpression.h"
#include "velox/experimental/cudf/expression/SubfieldFiltersToAst.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

// The only private cuDF dependency in this experiment.
#include "velox/experimental/cudf/exec/DebugUtil.h"
#include "velox/experimental/cudf/exec/GpuResources.h"

#include "jit/row_ir.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/udf.hpp>

#include <array>
#include <chrono>
#include <sstream>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {
using IR = cudf::detail::row_ir::transform_args;
constexpr int kGroups = 6;
using Clock = std::chrono::steady_clock;

int64_t elapsedNanos(Clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             Clock::now() - start)
      .count();
}

// Reduction callbacks use physical unsigned representations, whereas the AST
// row function uses logical values. Bit-cast across this ABI boundary.
std::pair<std::string, std::string> argumentTypes(cudf::data_type type) {
  switch (type.id()) {
    case cudf::type_id::INT32:
      return {"uint32_t", "int32_t"};
    case cudf::type_id::TIMESTAMP_DAYS:
      return {"uint32_t", "cudf::timestamp_D"};
    case cudf::type_id::INT64:
      return {"uint64_t", "int64_t"};
    case cudf::type_id::FLOAT64:
      return {"uint64_t", "double"};
    default:
      VELOX_UNSUPPORTED(
          "AST prototype supports INT32, INT64 and DOUBLE expressions");
  }
}

std::string fields(const std::string& prefix, bool pointers, int count) {
  std::string result;
  for (int i = 0; i < count; ++i) {
    if (i)
      result += ",";
    result += "uint64_t" + std::string(pointers ? "* " : " ") + prefix +
        std::to_string(i);
  }
  return result;
}

std::string callbacks(const IR& ir) {
  const int sums = ir.outputs.size();
  const int width = sums + 1;
  const int fieldCount = width * kGroups;
  std::ostringstream code;
  code << "#include <cudf/detail/row_ir/opcode.hpp>\n"
          "#include <cudf/strings/string_view.cuh>\n"
          "#include <cuda/std/bit>\n#include <cuda/std/cstdint>\n"
          "using cuda::std::uint64_t; using cuda::std::uint32_t;\n"
          "using cuda::std::int64_t; using cuda::std::int32_t;\n"
          "using cudf::errc;\n"
       << ir.udf << "\n";
  code << "extern \"C\" __device__ errc init(" << fields("s", true, fieldCount)
       << ") {";
  for (int i = 0; i < fieldCount; ++i)
    code << "*s" << i << "=0;";
  code << "return errc::SUCCESS;}\n";
  code << "extern \"C\" __device__ errc update("
       << fields("s", true, fieldCount)
       << ",cudf::string_view rf,cudf::string_view ls";
  for (size_t i = 0; i < ir.inputs.size(); ++i) {
    auto type = std::visit(
        [](auto const& input) { return input.type(); }, ir.inputs[i]);
    code << "," << argumentTypes(type).first << " a" << i;
  }
  code
      << ") {\n"
         "if(rf.size_bytes()!=1 || ls.size_bytes()!=1) return errc::USER_RESERVED_BEGIN;\n"
         "int r=rf.data()[0]=='A'?0:rf.data()[0]=='N'?1:rf.data()[0]=='R'?2:-1;\n"
         "int l=ls.data()[0]=='F'?0:ls.data()[0]=='O'?1:-1;\n"
         "if(r<0 || l<0) return errc::USER_RESERVED_BEGIN;\n";
  for (int i = 0; i < sums; ++i)
    code << "double value" << i << "{};";
  code << "auto status=" << ir.udf_expression << "(";
  for (int i = 0; i < sums; ++i)
    code << (i ? "," : "") << "&value" << i;
  for (size_t i = 0; i < ir.inputs.size(); ++i) {
    auto type = std::visit(
        [](auto const& input) { return input.type(); }, ir.inputs[i]);
    code << ",cuda::std::bit_cast<" << argumentTypes(type).second << ">(a" << i
         << ")";
  }
  code << "); if(status!=errc::SUCCESS) return status;\nswitch(2*r+l){";
  for (int g = 0; g < kGroups; ++g) {
    code << "case " << g << ":";
    for (int i = 0; i < sums; ++i) {
      const int field = g * width + i;
      code
          << "*s" << field
          << "=cuda::std::bit_cast<uint64_t>(__dadd_rn(cuda::std::bit_cast<double>(*s"
          << field << "),value" << i << "));";
    }
    code << "++*s" << g * width + sums << ";break;";
  }
  code << "} return errc::SUCCESS;}\n";
  code << "extern \"C\" __device__ errc merge(" << fields("s", true, fieldCount)
       << "," << fields("v", false, fieldCount) << ") {";
  for (int g = 0; g < kGroups; ++g) {
    for (int i = 0; i < sums; ++i) {
      const int field = g * width + i;
      code
          << "*s" << field
          << "=cuda::std::bit_cast<uint64_t>(__dadd_rn(cuda::std::bit_cast<double>(*s"
          << field << "),cuda::std::bit_cast<double>(v" << field << ")));";
    }
    code << "*s" << g * width + sums << "+=v" << g * width + sums << ";";
  }
  code << "return errc::SUCCESS;}\n";
  code << "extern \"C\" __device__ errc finish("
       << fields("o", true, fieldCount) << "," << fields("s", false, fieldCount)
       << ") {";
  for (int i = 0; i < fieldCount; ++i)
    code << "*o" << i << "=s" << i << ";";
  code << "return errc::SUCCESS;}\n";
  return code.str();
}

std::string filterCallback(const IR& ir) {
  const bool nullable = ir.is_null_aware == cudf::null_aware::YES;
  std::ostringstream code;
  code << "#include <cuda/std/optional>\n"
       << ir.udf
       << "\nextern \"C\" __device__ cudf::errc row_filter(bool* selected";
  for (size_t i = 0; i < ir.inputs.size(); ++i) {
    auto type = std::visit(
        [](const auto& input) { return input.type(); }, ir.inputs[i]);
    code << "," << argumentTypes(type).first << " f" << i;
  }
  code << "){";
  // NULL_LOGICAL_AND uses the nullable AST ABI even for non-null inputs.
  // This prototype rejects input nulls; wrap valid inputs and apply SQL filter
  // semantics to a possibly-null predicate result.
  if (nullable)
    code << "cuda::std::optional<bool> result;";
  code << "auto status=" << ir.udf_expression
       << (nullable ? "(&result" : "(selected");
  for (size_t i = 0; i < ir.inputs.size(); ++i) {
    auto type = std::visit(
        [](const auto& input) { return input.type(); }, ir.inputs[i]);
    const auto logical = argumentTypes(type).second;
    code << ",";
    if (nullable)
      code << "cuda::std::optional<" << logical << ">{";
    code << "cuda::std::bit_cast<" << logical << ">(f" << i << ")";
    if (nullable)
      code << "}";
  }
  code << ");";
  if (nullable)
    code << "*selected=result.value_or(false);";
  code << "return status;}\n";
  return code.str();
}

constexpr std::array<const char*, 7> encodedNames{
    "l_quantity",
    "l_extendedprice",
    "l_discount",
    "l_tax",
    "l_returnflag",
    "l_linestatus",
    "l_shipdate"};

// Adapt the same cuDF-generated row functions to values resident in a decoder
// tile. Literal bits are embedded; no scalar or driver-owned buffers escape.
std::string encodedArguments(
    const IR& ir,
    const RowTypePtr& schema,
    cuda::stream_ref stream) {
  std::ostringstream source;
  for (size_t i = 0; i < ir.inputs.size(); ++i) {
    auto type =
        std::visit([](const auto& v) { return v.type(); }, ir.inputs[i]);
    auto [physical, logical] = argumentTypes(type);
    source << ",";
    bool nullable = ir.is_null_aware == cudf::null_aware::YES;
    if (nullable)
      source << "cuda::std::optional<" << logical << ">{";
    source << "cuda::std::bit_cast<" << logical << ">(" << physical << "{";
    if (ir.input_column_indices[i]) {
      auto name = schema->nameOf(*ir.input_column_indices[i]);
      auto it = std::find(encodedNames.begin(), encodedNames.end(), name);
      VELOX_CHECK(it != encodedNames.end());
      source << "static_cast<" << physical << ">(row["
             << (it - encodedNames.begin()) << "])";
    } else {
      auto scalar = std::get<cudf::scalar_column_view>(ir.inputs[i]);
      uint64_t bits = 0;
      CUDF_CUDA_TRY(cudaMemcpyAsync(
          &bits,
          scalar.head(),
          physical == "uint32_t" ? 4 : 8,
          cudaMemcpyDeviceToHost,
          stream.get()));
      stream.sync();
      source << bits << "ULL";
    }
    source << "})";
    if (nullable)
      source << "}";
  }
  return source.str();
}
std::string encodedCallbacks(
    const IR& expressions,
    const IR& predicate,
    const RowTypePtr& schema,
    cuda::stream_ref stream) {
  std::ostringstream source;
  source
      << "#include <cudf/detail/row_ir/opcode.hpp>\n#include <cuda/std/bit>\n#include <cuda/std/optional>\n#include <cuda/std/cstdint>\n"
         "using cuda::std::int32_t;using cuda::std::int64_t;using cuda::std::uint32_t;using cuda::std::uint64_t;\n";
  source << expressions.udf << "\n" << predicate.udf << "\n";
  source
      << "extern \"C\" __device__ cudf::errc encoded_filter(bool* selected,int32_t const* row){";
  bool nullable = predicate.is_null_aware == cudf::null_aware::YES;
  if (nullable)
    source << "cuda::std::optional<bool> value;";
  source << "auto status=" << predicate.udf_expression
         << (nullable ? "(&value" : "(selected")
         << encodedArguments(predicate, schema, stream) << ");";
  if (nullable)
    source << "*selected=value.value_or(false);";
  source
      << "return status;}\nextern \"C\" __device__ cudf::errc encoded_update(double* sums,int32_t const* row){";
  for (size_t i = 0; i < expressions.outputs.size(); ++i)
    source << "double v" << i << "{};";
  source << "auto status=" << expressions.udf_expression << "(";
  for (size_t i = 0; i < expressions.outputs.size(); ++i)
    source << (i ? "," : "") << "&v" << i;
  source << encodedArguments(expressions, schema, stream)
         << ");if(status!=cudf::errc::SUCCESS)return status;";
  for (size_t i = 0; i < expressions.outputs.size(); ++i)
    source << "sums[" << i << "]=__dadd_rn(sums[" << i << "],v" << i << ");";
  source << "return status;}\n";
  return source.str();
}

class AstAggregateState final : public CudfScanAggregation {
 public:
  AstAggregateState(
      memory::MemoryPool* pool,
      RowTypePtr outputType,
      CudfScanAggregateSpec program,
      StatSink stats)
      : pool_(pool),
        outputType_(std::move(outputType)),
        program_(std::move(program)),
        config_(program_.settings),
        stats_(std::move(stats)),
        reduceStats_(*mr_) {}

  bool finished() const {
    return finished_;
  }

  std::shared_ptr<const connector::hive::CudfEncodedConsumer>
  encodedConsumer() {
    if (encoded_)
      return encoded_;
    if (!program_.encoded || !program_.filterHandle ||
        program_.inputType->size() != 7 || program_.expressions.size() > 5 ||
        program_.inputType->nameOf(program_.keyIndices[0]) != "l_returnflag" ||
        program_.inputType->nameOf(program_.keyIndices[1]) != "l_linestatus")
      return nullptr;
    std::vector<cudf::column_view> schema;
    for (size_t i = 0; i < 7; ++i) {
      auto name = program_.inputType->nameOf(i);
      auto it = std::find(encodedNames.begin(), encodedNames.end(), name);
      if (it == encodedNames.end())
        return nullptr;
      int index = it - encodedNames.begin();
      auto type = program_.inputType->childAt(i);
      if (index == 4 || index == 5) {
        if (type->kind() != TypeKind::VARCHAR)
          return nullptr;
      } else if (type->kind() != TypeKind::INTEGER || type->isDecimal())
        return nullptr;
      auto dtype = index == 4 || index == 5
          ? cudf::type_id::STRING
          : (type->isDate() ? cudf::type_id::TIMESTAMP_DAYS
                            : cudf::type_id::INT32);
      schema.emplace_back(cudf::data_type{dtype}, 0, nullptr, nullptr, 0);
    }
    auto stream = cudfGlobalStreamPool().get_stream();
    ensureCudaContextForThread();
    compile(cudf::table_view(schema), stream);
    auto result = makeEncodedConsumer(
        encodedCallbacks(*ir_, *filterIr_, program_.inputType, stream),
        program_.expressions.size());
    encodedRequested_ = true;
    addRuntimeStat("astEncodedPrograms", RuntimeCounter(1));
    encoded_ = result;
    return result;
  }

  void consume(RowVectorPtr input) {
    auto gpu = std::dynamic_pointer_cast<CudfVector>(input);
    VELOX_CHECK_NOT_NULL(gpu);
    const auto table = gpu->getTableView();
    const auto stream = gpu->stream();
    const auto mr = get_output_mr();
    if (encodedRequested_)
      addRuntimeStat("astEncodedFallbackBatches", RuntimeCounter(1));
    for (auto col : table) {
      VELOX_CHECK(
          !col.has_nulls(), "AST SUM prototype requires non-null inputs");
    }
    for (auto i : program_.keyIndices) {
      const auto column = table.column(i);
      const bool dictionary = column.type().id() == cudf::type_id::DICTIONARY32;
      const auto valueType = dictionary
          ? cudf::dictionary_column_view(column).keys().type()
          : column.type();
      VELOX_CHECK(
          valueType.id() == cudf::type_id::STRING,
          "Prototype group keys must be strings or string dictionaries");
      addRuntimeStat(
          dictionary ? "astSumDictionaryKeyColumns" : "astSumStringKeyColumns",
          RuntimeCounter(1));
    }
    if (table.num_rows() == 0)
      return;
    if (!ir_)
      compile(table, stream);
    std::vector<cudf::reduce_input> inputs{
        table.column(program_.keyIndices[0]),
        table.column(program_.keyIndices[1])};
    for (size_t i = 0; i < ir_->inputs.size(); ++i) {
      if (ir_->input_column_indices[i])
        inputs.emplace_back(table.column(*ir_->input_column_indices[i]));
      else
        inputs.emplace_back(std::get<cudf::scalar_column_view>(ir_->inputs[i]));
    }
    std::vector<cudf::reduce_input> filterInputs;
    if (filterIr_) {
      for (size_t i = 0; i < filterIr_->inputs.size(); ++i) {
        if (filterIr_->input_column_indices[i])
          filterInputs.emplace_back(
              table.column(*filterIr_->input_column_indices[i]));
        else
          filterInputs.emplace_back(
              std::get<cudf::scalar_column_view>(filterIr_->inputs[i]));
      }
      addRuntimeStat(
          "astSumPredicateInputRows", RuntimeCounter(table.num_rows()));
    }
    std::array<cudf::lto_fragment, 1> fragments{compiled_->view()};
    const cudf::reduce_udf op{
        .fragments = fragments,
        .init = "init",
        .update = "update",
        .merge = "merge",
        .finalize = "finish",
        .filter = filterIr_ ? "row_filter" : ""};
    std::vector<cudf::data_type> types;
    const int sums = program_.expressions.size();
    const int width = sums + 1;
    for (int g = 0; g < kGroups; ++g) {
      for (int i = 0; i < sums; ++i)
        types.emplace_back(cudf::type_id::FLOAT64);
      types.emplace_back(cudf::type_id::INT64);
    }
    auto start = Clock::now();
    auto reduced = cudf::reduce(
        op,
        inputs,
        types,
        types,
        filterInputs,
        stream,
        cudf::memory_resources{reduceStats_, reduceStats_});
    addRuntimeStat("astSumReduceNanos", RuntimeCounter(elapsedNanos(start)));
    addRuntimeStat(
        "astSumReductionPeakBytes",
        RuntimeCounter(reduceStats_.get_bytes_counter().peak));
    addRuntimeStat("astSumInputRows", RuntimeCounter(table.num_rows()));
    addRuntimeStat(
        "astSumExpressionOutputBytes",
        RuntimeCounter(int64_t(table.num_rows()) * sizeof(double) * sums));
    // reduce() completes before returning. These compact states can be read
    // on another stream, and decoded input ownership can now be released.
    partials_.push_back(std::make_unique<cudf::table>(std::move(reduced)));
    addRuntimeStat("astSumBufferedStates", RuntimeCounter(partials_.size()));
    if (partials_.size() == 64)
      mergePartials(stream);
  }

  RowVectorPtr finish() {
    if (finished_)
      return nullptr;
    finished_ = true;
    if (partials_.empty())
      return nullptr;
    const auto stream = cudfGlobalStreamPool().get_stream();
    const auto mr = get_output_mr();
    mergePartials(stream);
    const auto reduced = partials_.front()->view();
    const int sums = program_.expressions.size();
    const int width = sums + 1;
    auto start = Clock::now();
    // Transpose the tiny scalar state into six keyed rows using cuDF
    // primitives.
    std::vector<std::unique_ptr<cudf::column>> stateColumns;
    for (int i = 0; i < width; ++i) {
      std::vector<cudf::column_view> views;
      for (int g = 0; g < kGroups; ++g)
        views.push_back(reduced.column(g * width + i));
      stateColumns.push_back(cudf::concatenate(views, stream, mr));
    }
    auto copy = [&](int index) {
      return std::make_unique<cudf::column>(
          stateColumns[index]->view(), stream, mr);
    };
    std::vector<std::unique_ptr<cudf::column>> outputColumns;
    for (int k = 0; k < 2; ++k)
      outputColumns.push_back(
          std::make_unique<cudf::column>(keys_[k]->view(), stream, mr));
    for (const auto& output : program_.outputs) {
      if (output.kind == "count") {
        outputColumns.push_back(copy(sums));
      } else if (output.kind == "sum") {
        outputColumns.push_back(copy(output.sumIndex));
      } else {
        std::vector<std::unique_ptr<cudf::column>> children;
        children.push_back(copy(output.sumIndex));
        children.push_back(copy(sums));
        outputColumns.push_back(
            cudf::make_structs_column(
                kGroups,
                std::move(children),
                0,
                cudf::create_null_mask(
                    kGroups, cudf::mask_state::UNALLOCATED, stream, mr),
                stream,
                mr));
      }
    }
    cudf::numeric_scalar<int64_t> zero(0, true, stream, mr);
    auto present = cudf::binary_operation(
        stateColumns.back()->view(),
        zero,
        cudf::binary_operator::GREATER,
        cudf::data_type{cudf::type_id::BOOL8},
        stream,
        mr);
    auto outputTable = cudf::table(std::move(outputColumns));
    auto result = cudf::apply_retention_mask(
        outputTable.view(), present->view(), stream, mr);
    addRuntimeStat("astSumPartialRows", RuntimeCounter(result->num_rows()));
    const auto rows = result->num_rows();
    // This version isolates compilation/fusion; it does not introduce overlap.
    stream.sync();
    addRuntimeStat("astSumExportNanos", RuntimeCounter(elapsedNanos(start)));
    partials_.clear();
    if (rows == 0)
      return nullptr;
    return std::make_shared<CudfVector>(
        pool(), outputType_, rows, std::move(result), stream);
  }

  void consumeEncoded(
      std::unique_ptr<cudf::table> table,
      uint64_t rows,
      cuda::stream_ref stream) override {
    VELOX_CHECK(compiled_.has_value());
    addRuntimeStat("astEncodedInputRows", RuntimeCounter(rows));
    addRuntimeStat("astEncodedStateRows", RuntimeCounter(table->num_rows()));
    addRuntimeStat("astSumInputRows", RuntimeCounter(rows));
    partials_.push_back(std::move(table));
    mergePartials(stream);
  }
  void resetSplit() override {
    VELOX_CHECK(finished_ || partials_.empty());
    partials_.clear();
    finished_ = false;
  }

  void clear() override {
    partials_.clear();
    keys_ = {};
    ir_.reset();
    filterIr_.reset();
    compiled_.reset();
    tree_ = {};
    filterTree_ = {};
    filterScalars_.clear();
    scalars_.clear();
  }

 private:
  memory::MemoryPool* pool() const {
    return pool_;
  }
  void addRuntimeStat(const std::string& name, RuntimeCounter value) {
    stats_(name, value);
  }

  void mergePartials(cuda::stream_ref stream) {
    if (partials_.empty() ||
        (partials_.size() == 1 && partials_.front()->num_rows() == 1))
      return;
    auto start = Clock::now();
    std::vector<cudf::table_view> views;
    for (const auto& partial : partials_)
      views.push_back(partial->view());
    auto combined = cudf::concatenate(views, stream, get_output_mr());
    std::vector<cudf::reduce_input> inputs;
    std::vector<cudf::data_type> types;
    for (auto column : combined->view()) {
      inputs.emplace_back(column);
      types.push_back(column.type());
    }
    std::array<cudf::lto_fragment, 1> fragments{compiled_->view()};
    const cudf::reduce_udf op{
        .fragments = fragments,
        .init = "init",
        .update = "merge",
        .merge = "merge",
        .finalize = "finish"};
    auto reduced = cudf::reduce(
        op,
        inputs,
        types,
        types,
        {},
        stream,
        cudf::memory_resources{reduceStats_, reduceStats_});
    // Reduction completion orders all reads before releasing old state owners.
    partials_.clear();
    partials_.push_back(std::make_unique<cudf::table>(std::move(reduced)));
    addRuntimeStat(
        "astSumStateMergeNanos", RuntimeCounter(elapsedNanos(start)));
  }

  void compile(cudf::table_view table, cuda::stream_ref stream) {
    auto start = Clock::now();
    std::vector<std::reference_wrapper<const cudf::ast::expression>> roots;
    for (const auto& expression : program_.expressions) {
      roots.emplace_back(createAstTree(
          expression,
          tree_,
          scalars_,
          program_.inputType,
          precomputed_,
          pool(),
          config_));
    }
    VELOX_CHECK(
        precomputed_.empty(), "Prototype requires a fully supported AST");
    getDefaultStreamForCurrentThread().sync();
    std::vector<cudf::column_view> schema;
    for (auto col : table)
      schema.emplace_back(
          col.type(),
          0,
          nullptr,
          nullptr,
          0,
          0,
          std::vector<cudf::column_view>(col.child_begin(), col.child_end()));
    ir_.emplace(
        cudf::detail::row_ir::ast_converter::compute_table(
            cudf::detail::row_ir::target::CUDA,
            roots,
            {},
            cudf::table_view(schema),
            {},
            "velox_aggregate_expressions",
            stream,
            get_output_mr()));
    VELOX_CHECK(ir_->is_null_aware == cudf::null_aware::NO);
    for (const auto& output : ir_->outputs)
      VELOX_CHECK(output.type.id() == cudf::type_id::FLOAT64);
    auto source = callbacks(*ir_);
    if (program_.filterHandle) {
      const auto& predicate = createAstFromSubfieldFilters(
          program_.filterHandle->subfieldFilters(),
          filterTree_,
          filterScalars_,
          program_.inputType);
      // Scalar construction uses the thread's default stream.
      getDefaultStreamForCurrentThread().sync();
      std::array<std::reference_wrapper<const cudf::ast::expression>, 1>
          filters{predicate};
      filterIr_.emplace(
          cudf::detail::row_ir::ast_converter::compute_table(
              cudf::detail::row_ir::target::CUDA,
              filters,
              {},
              cudf::table_view(schema),
              {},
              "velox_scan_predicate",
              stream,
              get_output_mr()));
      VELOX_CHECK(
          filterIr_->outputs.size() == 1 &&
          filterIr_->outputs.front().type.id() == cudf::type_id::BOOL8);
      source += filterCallback(*filterIr_);
      addRuntimeStat("astSumPredicatePrograms", RuntimeCounter(1));
    }
    compiled_.emplace(
        cudf::compile_cuda_to_lto_ir(source.c_str(), {}, {}, {}, false));
    for (int k = 0; k < 2; ++k) {
      std::vector<std::unique_ptr<cudf::column>> owners;
      std::vector<cudf::column_view> views;
      for (int g = 0; g < kGroups; ++g) {
        const char flag = k == 0 ? "ANR"[g / 2] : "FO"[g % 2];
        cudf::string_scalar value(
            std::string(1, flag), true, stream, get_output_mr());
        owners.push_back(
            cudf::make_column_from_scalar(value, 1, stream, get_output_mr()));
        views.push_back(owners.back()->view());
      }
      keys_[k] = cudf::concatenate(views, stream, get_output_mr());
    }
    stream
        .sync(); // Owned constants and keys may be consumed on another stream.
    addRuntimeStat("astSumPrograms", RuntimeCounter(1));
    addRuntimeStat(
        "astSumExpressions", RuntimeCounter(program_.expressions.size()));
    addRuntimeStat(
        "astSumProjectionNodes", RuntimeCounter(program_.projectionCount));
    addRuntimeStat("astSumCompileNanos", RuntimeCounter(elapsedNanos(start)));
  }

  memory::MemoryPool* pool_;
  const RowTypePtr outputType_;
  CudfScanAggregateSpec program_;
  const core::QueryConfig config_;
  StatSink stats_;
  std::shared_ptr<const CudfEncodedConsumer> encoded_;
  cudf::ast::tree tree_;
  std::vector<std::unique_ptr<cudf::scalar>> scalars_;
  std::vector<PrecomputeInstruction> precomputed_;
  std::optional<IR> ir_;
  std::optional<IR> filterIr_;
  cudf::ast::tree filterTree_;
  std::vector<std::unique_ptr<cudf::scalar>> filterScalars_;
  std::optional<cudf::compiled_fragment> compiled_;
  std::array<std::unique_ptr<cudf::column>, 2> keys_;
  // Resource outlives every retained state allocation (including on errors).
  rmm::mr::statistics_resource_adaptor reduceStats_;
  std::vector<std::unique_ptr<cudf::table>> partials_;
  bool finished_{false};
  bool encodedRequested_{false};
};

} // namespace
std::unique_ptr<CudfScanAggregation> makeScanAggregation(
    memory::MemoryPool* pool,
    RowTypePtr outputType,
    CudfScanAggregateSpec spec,
    CudfScanAggregation::StatSink stats) {
  return std::make_unique<AstAggregateState>(
      pool, std::move(outputType), std::move(spec), std::move(stats));
}
} // namespace facebook::velox::cudf_velox::connector::hive
