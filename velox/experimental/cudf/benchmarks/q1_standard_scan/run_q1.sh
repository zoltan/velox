#!/usr/bin/env bash
# Copyright (c) Facebook, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
set -euo pipefail
if (($# < 2)); then
  echo "Usage: $0 BUILD_DIRECTORY DATA_DIRECTORY [extra benchmark flags...]" >&2
  exit 2
fi
build=$(realpath "$1")
data=$(realpath "$2")
shift 2
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export LIBCUDF_PARQUET_NZ_MAP=${LIBCUDF_PARQUET_NZ_MAP:-1}
exec "$build/velox/experimental/cudf/benchmarks/velox_cudf_tpch_benchmark" \
  --data_path="$data" --data_format=parquet --run_query_verbose=1 \
  --num_drivers=4 --num_io_threads=8 --num_repeats=7 --cache_gb=48 \
  --velox_cudf_table_scan=true \
  --cudf_chunk_read_limit=1073741824 --cudf_pass_read_limit=0 \
  --cudf_properties="$script_dir/cudf.properties" \
  --include_custom_stats=true --include_results=true \
  --cudf_buffered_input_stats=true --benchmark_json_stats=true \
  --tpch_q1_scaled_int_input=true --cudf_ast_aggregate_prototype=true \
  --cudf_ast_filter_prototype=true --cudf_encoded_scan_prototype=true \
  --cudf_ast_scan_prototype=true --cudf_row_group_batch_size=64 \
  --cudf_dictionary_output=true "$@"
