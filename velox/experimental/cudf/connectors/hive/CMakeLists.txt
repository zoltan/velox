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

add_library(
  velox_cudf_hive_connector
  CudfAggregateTableHandle.cpp
  BufferedInputDataSource.cpp
  CudfHiveConfig.cpp
  CudfHiveConnector.cpp
  CudfHiveConnectorSplit.cpp
  CudfHiveDataSink.cpp
  CudfHiveDataSource.cpp
  CudfHiveTableHandle.cpp
  CudfSplitReader.cpp
  CudfSplitReaderByteFetch.cpp
)

target_link_libraries(
  velox_cudf_hive_connector
  PRIVATE velox_common_io velox_dwio_common velox_hive_connector
  PUBLIC cudf::cudf nvtx3::nvtx3-cpp velox_cudf_expression
)

if(VELOX_ENABLE_ABFS)
  target_link_libraries(velox_cudf_hive_connector PRIVATE velox_abfs)
endif()

add_subdirectory(iceberg)

if(VELOX_CUDF_BUILD_AST_SUM_PROTOTYPE)
  add_library(velox_encoded_decoder OBJECT EncodedScan.cu)
  set_target_properties(
    velox_encoded_decoder
    PROPERTIES CUDA_FATBIN_COMPILATION ON CUDA_STANDARD 20 CUDA_ARCHITECTURES OFF
  )
  target_include_directories(velox_encoded_decoder PRIVATE ${CUDF_SOURCE_DIR}/src)
  target_compile_options(
    velox_encoded_decoder
    PRIVATE --generate-code=arch=compute_75,code=lto_75 --fmad=false --expt-extended-lambda
  )
  target_link_libraries(velox_encoded_decoder PRIVATE cudf::cudf)
  add_custom_target(
    velox_encoded_fragment
    COMMAND
      ${CMAKE_COMMAND} -E copy $<TARGET_OBJECTS:velox_encoded_decoder>
      ${CMAKE_CURRENT_BINARY_DIR}/encoded_decoder.fatbin
    DEPENDS velox_encoded_decoder
    COMMAND_EXPAND_LISTS
  )
  target_sources(velox_cudf_hive_connector PRIVATE CudfScanAggregation.cpp EncodedScan.cpp)
  add_dependencies(velox_cudf_hive_connector velox_encoded_fragment)
  target_compile_definitions(
    velox_cudf_hive_connector
    PRIVATE
      VELOX_CUDF_AST_SUM_PROTOTYPE
      VELOX_ENCODED_DECODER_FATBIN="${CMAKE_CURRENT_BINARY_DIR}/encoded_decoder.fatbin"
  )
  target_link_libraries(velox_cudf_hive_connector PRIVATE rtcx::rtcx)
  target_include_directories(velox_cudf_hive_connector PRIVATE ${CUDF_SOURCE_DIR}/src)
endif()
