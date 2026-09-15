/* the xcorr tool: the plan both backends run.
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

/* the two-backend shape of docs/specs/xcorr-v1.md sect. 1 and the
 * device story: main.c parses, validates, builds the decon reference,
 * fills the involution, and writes the output; a backend does the
 * stack over windows and nothing else. the cpu backend is the
 * reference and the fallback; the cuda backend is dispatch and memory
 * movement around the same arithmetic in float32.
 *
 * the accumulator layout, one linear rule shared by every stage:
 * ((block * nm + master) * nr + receiver) * nfreq + frequency, the
 * output's axis order (1 = frequency or lag, 2 = receiver, 3 = master,
 * 4 = block). a backend receives it as interleaved doubles (re, im),
 * which is the layout of a C99 double complex array, so the cpu
 * backend and main.c use it as one and the cuda backend, compiled as
 * C++, writes the pairs. */

#ifndef GB_XCORR_H
#define GB_XCORR_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "gb/file.h"

#ifdef __cplusplus
extern "C" {
#endif

/* fills one window, every component, into slab: component c's
 * spectra sit at slab + c * nfreq * nr, receiver-major, frequency
 * fastest. windows are requested in order, 0 to nwin - 1, once each.
 * returns 0, or -1 after recording the failure in ctx. */
typedef int (*xcorr_reader)(void *ctx, int w, gb_complex *slab);

typedef struct {
    int            ncomp;      /* components per station: 1, 3, or 4 */
    int            nfreq;      /* frequencies per spectrum */
    int            nr;         /* receivers */
    int            nwin;       /* windows in the stack */
    int            nm;         /* masters */
    const int32_t *masters;    /* [nm] receiver index of each master */
    int            rotate;     /* rotate horizontals per pair */
    int            decon;      /* divide by the master's power */
    int            sym_on;     /* compute r >= m only; main.c fills */
    int            rms;        /* fill the convergence curve */
    double         eps;        /* decon water level, dimensionless */
    double         dth;        /* [rad] added to every pair azimuth */
    const float   *coords;     /* [2 * nr] x, y per receiver, or NULL */
    const double  *pref;       /* [ncomp * nfreq] mean master power */
    int            ngpu;       /* cuda: devices to use, 0 = all visible */
    xcorr_reader   read;
    void          *ctx;
} xcorr_plan;

/* the pair azimuth (spec sect. 3): atan2 of receiver minus master,
 * counterclockwise from east, plus dtheta. */
static inline double xcorr_pair_angle(const xcorr_plan *p, int m, int r)
{
    return atan2((double)p->coords[2 * r + 1] - p->coords[2 * m + 1],
                 (double)p->coords[2 * r]     - p->coords[2 * m]) + p->dth;
}

/* the involution's sign: (-1)^h with h the count of horizontal
 * components in the block, only under rotation (the station swap
 * turns the pair azimuth by 180 degrees; spec sect. 4). */
static inline double xcorr_swap_sign(int rotate, int ci, int cj)
{
    int h;

    if (!rotate) return 1.0;
    h = (ci < 2) + (cj < 2);
    return (h % 2 == 0) ? 1.0 : -1.0;
}

/* the stack. acc is [nblocks][nm][nr][nfreq] interleaved (re, im),
 * zeroed by the caller; rmscurve is [nwin] when p->rms, else NULL.
 * returns 0, or -1 with msg filled (a reader failure says so in msg
 * and leaves the detail in p->ctx). */
int xcorr_cpu_run(const xcorr_plan *p, double *acc, float *rmscurve,
                  char *msg, size_t msgn);

#ifdef GB_WITH_CUDA
int xcorr_cuda_run(const xcorr_plan *p, double *acc, float *rmscurve,
                   char *msg, size_t msgn);
#endif

#ifdef __cplusplus
}
#endif

#endif
