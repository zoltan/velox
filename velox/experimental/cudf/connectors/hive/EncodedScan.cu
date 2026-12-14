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
// Coordinated tile consumer adapted from the existing Q1 encoded-page
// prototype. Delta unpack/prefix sums and RLE index expansion reuse cuDF device
// helpers.
#include "EncodedScanAbi.h"
#include "io/parquet/delta_binary.cuh"

#include <cudf/errc.hpp>

#include <cuda/std/bit>
#define ENCODED_CUDF_DELTA
struct Cursor {
  uint8_t const *p, *end;
  bool bad{};
  __device__ uint8_t byte() {
    if (p >= end) {
      bad = true;
      return 0;
    }
    return *p++;
  }
  __device__ uint64_t var() {
    uint64_t v = 0;
    for (int i = 0; i < 10; ++i) {
      unsigned b = byte();
      v |= uint64_t(b & 127) << (7 * i);
      if (!(b & 128))
        return v;
    }
    bad = true;
    return 0;
  }
  __device__ int64_t zig() {
    auto u = var();
    return int64_t((u >> 1) ^ uint64_t(-int64_t(u & 1)));
  }
  __device__ void advance(uint64_t n) {
    if (n > uint64_t(end - p)) {
      bad = true;
      p = end;
    } else
      p += n;
  }
};
__device__ void fail(int* e, int code) {
  atomicCAS(e, 0, code);
}
struct Flags {
  Cursor c;
  unsigned width{}, left{}, position{};
  uint8_t const* packed{};
  uint32_t repeated{};
  bool bits{};
  __device__ void init(EncodedScanPage p, int* bad) {
    c = {p.data, p.end};
    width = c.byte();
    left = 0;
    position = 0;
    if (c.bad || width > 4)
      atomicExch(bad, 1);
  }
  __device__ void prepare(int* bad) {
    if (!left) {
#ifdef ENCODED_CUDF_DELTA
      if (c.p >= c.end) {
        c.bad = true;
        atomicExch(bad, 1);
        return;
      }
      auto h = cudf::io::parquet::detail::get_vlq32(c.p, c.end);
#else
      auto h = c.var();
#endif
      bits = h & 1;
      left = (h >> 1) * (bits ? 8 : 1);
      position = 0;
      if (!left || left > (1u << 30)) {
        c.bad = true;
        atomicExch(bad, 1);
        return;
      }
      if (bits) {
        packed = c.p;
        c.advance((uint64_t(left) * width + 7) / 8);
      } else {
        packed = c.p;
        repeated = 0;
        for (unsigned j = 0; j < (width + 7) / 8; ++j)
          repeated |= unsigned(c.byte()) << (8 * j);
      }
    }
    if (c.bad)
      atomicExch(bad, 1);
  }
};

extern "C" __device__ cudf::errc encoded_filter(bool*, int32_t const*);
extern "C" __device__ cudf::errc encoded_update(double*, int32_t const*);
extern "C" __global__ void cudf_kernel_entry(
    EncodedScanPage const* pages,
    unsigned count,
    EncodedScanOutputs output,
    int* error) {
  unsigned page = blockIdx.x;
  if (page >= count)
    return;
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  auto tile = cooperative_groups::tiled_partition<32>(
      cooperative_groups::this_thread_block());
  __shared__ cudf::io::parquet::detail::delta_binary_decoder delta[5];
  __shared__ Flags flags[2];
  __shared__ uint8_t dictionary[2][16];
  __shared__ uint8_t keys[2][32];
  __shared__ int bad;
  if (!threadIdx.x)
    bad = 0;
  __syncthreads();
  int cols[5] = {0, 1, 2, 3, 6};
  int n = pages[page * 7].rows;
  if (warp < 5 && !lane) {
    auto p = pages[page * 7 + cols[warp]];
    delta[warp].init_binary_block(p.data, p.end);
    if (delta[warp].error || delta[warp].value_count != unsigned(n))
      atomicExch(&bad, 1);
  }
  if ((warp == 5 || warp == 6) && !lane) {
    int f = warp - 5;
    auto p = pages[page * 7 + 4 + f];
    flags[f].init(p, &bad);
    Cursor c{p.dictionary, p.dictionaryEnd};
    for (int k = 0; k < 16; ++k)
      dictionary[f][k] = 255;
    for (int k = 0; k < p.entries; ++k) {
      uint32_t len = 0;
      for (int b = 0; b < 4; ++b)
        len |= unsigned(c.byte()) << (8 * b);
      if (len != 1) {
        atomicExch(&bad, 1);
        break;
      }
      char v = c.byte();
      dictionary[f][k] = f == 0 ? (v == 'A'       ? 0
                                       : v == 'N' ? 1
                                       : v == 'R' ? 2
                                                  : 255)
                                : (v == 'F'       ? 0
                                       : v == 'O' ? 1
                                                  : 255);
    }
    if (c.bad || c.p != c.end)
      atomicExch(&bad, 1);
  }
  __syncthreads();
  if (bad) {
    if (!threadIdx.x)
      atomicCAS(error, 0, 1);
    return;
  }
  double sums[5]{};
  uint64_t matched = 0;
  for (int row = 0; row < n; row += (row == 0 ? 1 : 32)) {
    int size = row == 0 ? 1 : min(32, n - row);
    if (warp < 5) {
      if (row)
        delta[warp].decode_next_pass(tile);
      tile.sync();
      if (!lane && delta[warp].error)
        atomicExch(&bad, 1);
    }
    if (warp == 5 || warp == 6) {
      int f = warp - 5, done = 0;
      while (done < size) {
        if (!lane)
          flags[f].prepare(&bad);
        __syncwarp();
        unsigned take = min(flags[f].left, unsigned(size - done));
        if (flags[f].c.bad || !take)
          break;
        auto const& r = flags[f];
        if (r.width)
          cudf::io::parquet::detail::decode<uint8_t, 32>(
              keys[f],
              r.bits ? 1 : 0,
              r.packed,
              r.c.end,
              done - int(r.position),
              r.position,
              take,
              r.width,
              lane);
        else if (unsigned(lane) < take)
          keys[f][done + lane] = 0;
        __syncwarp();
        if (unsigned(lane) < take) {
          auto idx = keys[f][done + lane];
          keys[f][done + lane] = idx < 16 ? dictionary[f][idx] : 255;
        }
        __syncwarp();
        if (!lane) {
          flags[f].left -= take;
          flags[f].position += take;
        }
        __syncwarp();
        done += take;
      }
    }
    __syncthreads();
    if (bad) {
      if (!threadIdx.x)
        atomicCAS(error, 0, 2);
      return;
    }
    if (warp < 6 && lane < size) {
      int32_t values[7]{};
      for (int c = 0; c < 5; ++c)
        values[cols[c]] = int32_t(delta[c].value_at(row + lane));
      bool selected = false;
      if (encoded_filter(&selected, values) != cudf::errc::SUCCESS)
        atomicCAS(error, 0, 3);
      unsigned rf = keys[0][lane], ls = keys[1][lane];
      if (selected && (rf > 2 || ls > 1))
        atomicCAS(error, 0, 4);
      if (selected && rf * 2 + ls == unsigned(warp)) {
        if (encoded_update(sums, values) != cudf::errc::SUCCESS)
          atomicCAS(error, 0, 5);
        ++matched;
      }
    }
    __syncthreads();
  }
  if (warp < 6) {
    for (int d = 16; d; d /= 2) {
      for (int s = 0; s < 5; ++s)
        sums[s] += __shfl_down_sync(0xffffffff, sums[s], d);
      matched += __shfl_down_sync(0xffffffff, matched, d);
    }
    if (!lane) {
      for (int s = 0; s < output.sums; ++s)
        output.columns[warp * (output.sums + 1) + s][page] =
            cuda::std::bit_cast<uint64_t>(sums[s]);
      output.columns[warp * (output.sums + 1) + output.sums][page] = matched;
    }
  }
}
