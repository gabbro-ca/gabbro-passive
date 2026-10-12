/* the cuda probe the device story's seam takes in a cuda build.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, September 2026.
 *
 * Copyright 2026 The gabbro authors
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
 *
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 The gabbro authors
 * Provenance: original work.
 */

/* the count of visible cuda devices, which is what the launcher
 * installs into gbcli_device_probe under GB_WITH_CUDA (the core's
 * docs/design/gpu-device-story.md). the runtime honors
 * CUDA_VISIBLE_DEVICES on its own, which is how the pool's leases
 * reach the tool; nothing here enumerates around it. */

#include <cuda_runtime.h>

extern "C" int gb_cuda_probe(const char **reason)
{
    int         n   = 0;
    cudaError_t err = cudaGetDeviceCount(&n);

    if (err == cudaErrorNoDevice || (err == cudaSuccess && n < 1)) {
        (void)cudaGetLastError();
        *reason = "no cuda device found";
        return 0;
    }
    if (err != cudaSuccess) {
        /* the runtime's own words: a driver too old for this runtime,
         * or an insufficient one, is not "no device" (the review of
         * 2026-10-10, G15) */
        (void)cudaGetLastError();
        *reason = cudaGetErrorString(err);
        return 0;
    }
    return n;
}
