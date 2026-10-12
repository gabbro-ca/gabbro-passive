/* the xcorr tool: the plan both backends run.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, September 2026.
 * Updated October 2026.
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
 * places every row of the product (and the rows the involution
 * fills), and writes the output; a backend does the stack over
 * windows for one batch of masters and nothing else. the cpu backend
 * is the reference and the fallback; the cuda backend is dispatch
 * and memory movement around the same arithmetic in float32.
 *
 * the batches (spec sect. 7, the 2026-09-17 addendum): the masters
 * are cut into contiguous batches sized to what the backend's memory
 * holds, each batch one pass over every window, and no host buffer
 * ever holds the whole stack. a backend hands each finished row,
 * (block, master) over [nr][nfreq], to main.c through the sink as
 * interleaved doubles (re, im), which is the layout of a C99 double
 * complex array, so the cpu backend passes its rows through and the
 * cuda backend, compiled as C++, widens its float32 rows into it. */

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
 * fastest. windows are requested in order, 0 to nwin - 1, once per
 * pass; a request for window 0 opens a pass, and a second pass
 * rewinds the inputs. returns 0, or -1 after recording the failure
 * in ctx. */
typedef int (*xcorr_reader)(void *ctx, int w, gb_complex *slab);

/* takes one finished row of the stack: block b, master slot mi
 * (into the plan's masters), the row [nr][nfreq] interleaved (re,
 * im). under the shortcut the receivers below the master are unset.
 * returns 0, or -1 after recording the failure in ctx. */
typedef int (*xcorr_sink)(void *ctx, int b, int mi, const double *row);

/* the per-window normalization (spec sect. 3): the raw product, the
 * product over the master's power (deconvolution), or the product
 * over both amplitude spectra (per-window whitening). */
enum {
    XCORR_NORM_NONE   = 0,
    XCORR_NORM_DECON  = 1,
    XCORR_NORM_WHITEN = 2
};

typedef struct {
    int            ncomp;      /* components per station: 1, 3, or 4 */
    int            nfreq;      /* frequencies per spectrum */
    int            nr;         /* receivers */
    int            nwin;       /* windows in the stack */
    int            nm;         /* masters */
    const int32_t *masters;    /* [nm] receiver index of each master */
    int            rotate;     /* rotate horizontals per pair */
    int            norm;       /* XCORR_NORM_*, the per-window division */
    int            sym_on;     /* compute r >= m only; main.c fills */
    int            rms;        /* fill the convergence partials */
    double         eps;        /* water level of norm, dimensionless */
    double         dth;        /* [rad] added to every pair azimuth */
    const float   *coords;     /* [2 * nr] x, y per receiver, or NULL */
    const double  *pref;       /* [ncomp * nfreq] mean master power,
                                * the water level's reference of both
                                * normalizations; NULL under none */
    int            ngpu;       /* cuda: devices to use, 0 = all visible */
    int64_t        budget;     /* host bytes the backend may hold */
    int            wbatch;     /* cuda: the window batch its capacity
                                * call sized, 0 before it; its run holds
                                * to it and main.c records it */
    xcorr_reader   read;
    void          *ctx;
    xcorr_sink     emit;
    void          *ectx;
    double        *ss;         /* [nwin] rms partials, summed across
                                * batches and devices, when rms */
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

/* the masters one batch holds: for the cpu backend within the
 * plan's host budget, for the cuda backend within the devices' free
 * memory (the host budget bounds its pinned window buffers). at
 * least one, or -1 with msg filled. */
int xcorr_cpu_capacity(const xcorr_plan *p, char *msg, size_t msgn);

/* the stack over one batch: masters m0 to m0 + nb - 1 of the plan,
 * one pass over every window, each finished row through p->emit,
 * the rms partials added into p->ss. returns 0, or -1 with msg
 * filled (a reader or sink failure says so in msg and leaves the
 * detail in its ctx). */
int xcorr_cpu_run(const xcorr_plan *p, int m0, int nb,
                  char *msg, size_t msgn);

#ifdef GB_WITH_CUDA
/* the cuda capacity also fills p->wbatch, the window batch it sized */
int xcorr_cuda_capacity(xcorr_plan *p, char *msg, size_t msgn);
int xcorr_cuda_run(const xcorr_plan *p, int m0, int nb,
                   char *msg, size_t msgn);
#endif

#ifdef __cplusplus
}
#endif

#endif
