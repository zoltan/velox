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

#pragma once

// Reject accidental use of cuDF's default stream at compile time.
// The cuDF 26.12 memory_resources constructor calls
// get_current_device_resource_ref() for temporary allocations even with an
// explicit output resource. Rejecting that getter would reject valid calls.
// Pass both resources when they differ. ScopedCudfMemoryResources routes
// implicit temporaries to the active query.

#include "velox/experimental/cudf/CudfDefaultStreamOverload.h"

#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

namespace cudf {

#if defined(__GNUC__) && !defined(__clang__)

__attribute__((
    error("cudf default stream argument used. Pass stream explicitly."),
    noinline)) cuda::stream_ref const get_default_stream();

#endif

} // namespace cudf

namespace facebook::velox::cudf_velox {

/// Returns the memory resource designated for temporary allocations.
rmm::device_async_resource_ref get_temp_mr();

} // namespace facebook::velox::cudf_velox
