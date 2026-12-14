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
#include <stdint.h>
struct EncodedScanPage {
  uint8_t const* data;
  uint8_t const* end;
  uint8_t const* dictionary;
  uint8_t const* dictionaryEnd;
  int rows;
  int entries;
};
struct EncodedScanOutputs {
  uint64_t* columns[36];
  int sums;
};
