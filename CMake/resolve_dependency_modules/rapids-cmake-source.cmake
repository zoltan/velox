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

include_guard(GLOBAL)

# RAPIDS-CMake 27.02 provides rapids_cmake_target_sources required by cuDF.
set(VELOX_rapids_cmake_VERSION 27.02)
set(VELOX_rapids_cmake_COMMIT 976e0a0d68ea3de59878636f4e9e8bcbd90f2cc0)
set(
  VELOX_rapids_cmake_BUILD_SHA256_CHECKSUM
  fae345ce27b598c609dd82b80791feee5053c42da6c051e1e11e5b0a2e40ad0b
)
set(
  VELOX_rapids_cmake_SOURCE_URL
  "https://github.com/rapidsai/rapids-cmake/archive/${VELOX_rapids_cmake_COMMIT}.tar.gz"
)
velox_resolve_dependency_url(rapids_cmake)

FetchContent_Declare(
  rapids-cmake
  URL ${VELOX_rapids_cmake_SOURCE_URL}
  URL_HASH ${VELOX_rapids_cmake_BUILD_SHA256_CHECKSUM}
  UPDATE_DISCONNECTED 1
)
