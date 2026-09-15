/* the xcorr tool: the cuda backend of the stack.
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
 * Algorithm:  Girard (2019), UWA PhD thesis,
 *             doi:10.26182/5d1ad35f77f01;
 *             Girard and Shragge (2020), Geophysical Prospecting
 *             68(1):293-312, doi:10.1111/1365-2478.12794;
 *             Girard (2020), Geophysical Prospecting 68,
 *             doi:10.1111/1365-2478.12792;
 *             Girard, Shragge and Olofsson (2023), Geophysics
 *             88(1):B21-B32, doi:10.1190/geo2021-0732.1;
 *             after Issa, Lumley and Pevzner (2017), GJI 209:1622.
 */

/* dispatch and memory movement around the cpu backend's arithmetic,
 * in float32 on the device (spec sect. 6 and 7). the carried
 * requirements: every window is read once by main.c's reader into a
 * pinned host buffer and broadcast to every device, double-buffered
 * against the copies; masters are partitioned by balanced pair count
 * (greedy, longest remaining row first); under the shortcut a device
 * computes only the pairs r >= m and main.c fills the rest by the
 * involution; the RMS diagnostic is reduced per device and summed on
 * the host at the end.
 *
 * windows travel in batches: a thread owns one (pair, frequency),
 * sums the batch in registers, and touches its accumulators once per
 * batch rather than once per window. the batch length depends on the
 * shape alone, never on the device count, so ngpu=1 and ngpu=2 run
 * identical arithmetic per element (the spec's rtol 1e-6 between
 * them). the RMS curve needs the running norm after every window, so
 * rms=y sets the batch to one window.
 *
 * deferred, per the handover: the pread plus POSIX_FADV_DONTNEED
 * streaming read (the reader is main.c's, over the core's file
 * layer), and a per-device inverse FFT for domain=time (the host
 * transform runs once after the stack, shared with the cpu path). */

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xcorr.h"

#define BATCH_WINDOWS  16                    /* windows per transfer  */
#define BATCH_BYTES    (256u << 20)          /* cap on one host slab  */
#define THREADS        128                   /* per block, along f    */
#define MAX_GRID_Y     65535

/* one device's share of the plan and its memory. */
struct dev_state {
    int           id;
    cudaStream_t  stream;
    cudaEvent_t   copied[2];         /* h2d of host buffer k is done  */
    float2       *win[2];            /* [nb][ncomp][nr][nfreq]        */
    float2       *acc;               /* [nblocks][nm_dev][nr][nfreq]  */
    int2         *pairs;             /* [npair] (local master, r)     */
    int          *mrecv;             /* [nm_dev] receiver of master   */
    float2       *rot;               /* [npair] (cos, sin) per pair   */
    float        *pref;              /* [ncomp * nfreq]               */
    double       *ss;                /* [nwin] rms partials           */
    int          *mi_of;             /* host: [nm_dev] global slot    */
    int           nm_dev, npair;
};

struct run_state {
    dev_state  *dev;
    int         ndev;
    float2     *host[2];             /* pinned, [nb][ncomp][nr][nfreq] */
    float2     *stage;               /* host, one device's acc         */
    double     *sshost;              /* host, [nwin]                   */
    float      *pref32;              /* host, [ncomp * nfreq]          */
    int2       *pairs;               /* host scratch, [nm * nr]        */
    float2     *rot;                 /* host scratch, [nm * nr]        */
    int        *mrecv;               /* host scratch, [nm]             */
};

#define CK(call) do {                                                  \
        cudaError_t err_ = (call);                                     \
        if (err_ != cudaSuccess) {                                     \
            snprintf(msg, msgn, "cuda: %s", cudaGetErrorString(err_)); \
            return -1;                                                 \
        }                                                              \
    } while (0)

/* ---- device code ---------------------------------------------- */

__device__ __forceinline__ float2 cmul_conj(float2 a, float2 b)
{
    /* a * conj(b) */
    return make_float2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
}

/* the stack over one batch of windows. a thread owns one pair and
 * one frequency, sums the batch in registers, and adds once to the
 * accumulator. NC is the component count, so the register arrays
 * are sized at compile time. */
template <int NC>
__global__ void stack_kernel(const float2 *__restrict__ win, int nb,
                             int nfreq, int nr,
                             const int2  *__restrict__ pairs, int npair,
                             const int   *__restrict__ mrecv,
                             const float2 *__restrict__ rot, int rotate,
                             int decon, float eps,
                             const float *__restrict__ pref,
                             int nm_dev, float2 *__restrict__ acc)
{
    const int    f    = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const size_t slab = (size_t)nr * (size_t)nfreq;
    int          pi;

    if (f >= nfreq) return;
    for (pi = (int)blockIdx.y; pi < npair; pi += (int)gridDim.y) {
        const int2 pr  = pairs[pi];
        const int  mi  = pr.x;
        const int  r   = pr.y;
        const int  m   = mrecv[mi];
        float      cth = 1.0f, sth = 0.0f;
        float2     sum[NC * NC];
        int        w, c, i, j;

        if (rotate) { cth = rot[pi].x; sth = rot[pi].y; }
        for (i = 0; i < NC * NC; i++) sum[i] = make_float2(0.0f, 0.0f);

        for (w = 0; w < nb; w++) {
            const float2 *base = win + (size_t)w * NC * slab;
            float2 xm[NC], xr[NC];

            for (c = 0; c < NC; c++) {
                xm[c] = base[c * slab + (size_t)m * nfreq + f];
                xr[c] = base[c * slab + (size_t)r * nfreq + f];
            }
            if (rotate && NC >= 3) {
                /* R = E cos + N sin, T = N cos - E sin, both stations
                 * with the same pair angle (spec sect. 3). */
                const float2 n = xm[0], e = xm[1];
                const float2 nn = xr[0], ee = xr[1];

                xm[0] = make_float2(e.x * cth + n.x * sth,
                                    e.y * cth + n.y * sth);
                xm[1] = make_float2(n.x * cth - e.x * sth,
                                    n.y * cth - e.y * sth);
                xr[0] = make_float2(ee.x * cth + nn.x * sth,
                                    ee.y * cth + nn.y * sth);
                xr[1] = make_float2(nn.x * cth - ee.x * sth,
                                    nn.y * cth - ee.y * sth);
            }
            for (i = 0; i < NC; i++) {
                float inv = 1.0f;

                if (decon) {
                    const float pw = xm[i].x * xm[i].x + xm[i].y * xm[i].y;

                    inv = 1.0f / (pw + eps * pref[i * nfreq + f]);
                }
                for (j = 0; j < NC; j++) {
                    float2 v = cmul_conj(xm[i], xr[j]);

                    sum[i * NC + j].x += v.x * inv;
                    sum[i * NC + j].y += v.y * inv;
                }
            }
        }
        for (i = 0; i < NC * NC; i++) {
            float2 *dst = acc + (((size_t)i * nm_dev + mi) * nr + r) * nfreq + f;

            dst->x += sum[i].x;
            dst->y += sum[i].y;
        }
    }
}

/* the RMS partial after window w: the squared norm of the ZZ (or
 * single) block over this device's pairs, off-diagonal pairs twice
 * under the shortcut (they mirror the missing half in magnitude),
 * reduced in double into ss[w]. */
__global__ void rms_kernel(const float2 *__restrict__ acc, int zb,
                           int nfreq, int nr, const int2 *__restrict__ pairs,
                           int npair, const int *__restrict__ mrecv,
                           int sym_on, int nm_dev, double *ss)
{
    __shared__ double part[THREADS];
    const int f = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    double    s = 0.0;
    int       pi, stride;

    for (pi = (int)blockIdx.y; pi < npair; pi += (int)gridDim.y) {
        const int2 pr = pairs[pi];

        if (f < nfreq) {
            const float2 v = acc[(((size_t)zb * nm_dev + pr.x) * nr + pr.y)
                                 * nfreq + f];
            const double vv = (double)v.x * v.x + (double)v.y * v.y;

            s += (sym_on && pr.y != mrecv[pr.x]) ? 2.0 * vv : vv;
        }
    }
    part[threadIdx.x] = s;
    __syncthreads();
    for (stride = THREADS / 2; stride > 0; stride /= 2) {
        if ((int)threadIdx.x < stride)
            part[threadIdx.x] += part[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(ss, part[0]);
}

/* ---- host code ------------------------------------------------ */

/* masters to devices by balanced summed row length (spec sect. 7):
 * rows sorted longest first, each to the least loaded device. the
 * row of master m is nr - m under the shortcut, nr otherwise. */
static void partition(const xcorr_plan *p, int ndev, int *owner)
{
    int    *order = (int *)malloc((size_t)p->nm * sizeof *order);
    int64_t load[64];
    int     k, d, mi;

    for (mi = 0; mi < p->nm; mi++) order[mi] = mi;
    /* insertion sort by row length, descending, stable */
    for (k = 1; k < p->nm; k++) {
        int cur = order[k], j = k - 1;
        int64_t lc = p->sym_on ? p->nr - p->masters[cur] : p->nr;

        while (j >= 0) {
            int64_t lj = p->sym_on ? p->nr - p->masters[order[j]] : p->nr;

            if (lj >= lc) break;
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = cur;
    }
    for (d = 0; d < ndev; d++) load[d] = 0;
    for (k = 0; k < p->nm; k++) {
        int     mi  = order[k];
        int     best = 0;
        int64_t row = p->sym_on ? p->nr - p->masters[mi] : p->nr;

        for (d = 1; d < ndev; d++) if (load[d] < load[best]) best = d;
        owner[mi]   = best;
        load[best] += row;
    }
    free(order);
}

static void teardown(run_state *rs)
{
    int d, k;

    for (d = 0; d < rs->ndev; d++) {
        dev_state *ds = &rs->dev[d];

        if (cudaSetDevice(ds->id) != cudaSuccess) continue;
        if (ds->stream) cudaStreamSynchronize(ds->stream);
        for (k = 0; k < 2; k++) {
            if (ds->win[k])    cudaFree(ds->win[k]);
            if (ds->copied[k]) cudaEventDestroy(ds->copied[k]);
        }
        if (ds->acc)   cudaFree(ds->acc);
        if (ds->pairs) cudaFree(ds->pairs);
        if (ds->mrecv) cudaFree(ds->mrecv);
        if (ds->rot)   cudaFree(ds->rot);
        if (ds->pref)  cudaFree(ds->pref);
        if (ds->ss)    cudaFree(ds->ss);
        if (ds->stream) cudaStreamDestroy(ds->stream);
        free(ds->mi_of);
    }
    for (k = 0; k < 2; k++) if (rs->host[k]) cudaFreeHost(rs->host[k]);
    free(rs->dev);
    free(rs->stage);
    free(rs->sshost);
    free(rs->pref32);
    free(rs->pairs);
    free(rs->rot);
    free(rs->mrecv);
    (void)cudaGetLastError();
}

template <int NC>
static void launch(const dev_state *ds, const xcorr_plan *p, int nb,
                   float eps, dim3 grid)
{
    stack_kernel<NC><<<grid, THREADS, 0, ds->stream>>>(
        ds->win[0], nb, p->nfreq, p->nr, ds->pairs, ds->npair, ds->mrecv,
        ds->rot, p->rotate, p->decon, eps, ds->pref, ds->nm_dev, ds->acc);
}

static int run(const xcorr_plan *p, run_state *rs, double *accd,
               float *rmscurve, char *msg, size_t msgn)
{
    const int     ncomp   = p->ncomp;
    const int     nfreq   = p->nfreq;
    const int     nr      = p->nr;
    const int     nblocks = ncomp * ncomp;
    const size_t  slab    = (size_t)nr * nfreq;          /* per component */
    const size_t  wsize   = slab * (size_t)ncomp;        /* per window    */
    const float   eps     = (float)p->eps;
    int          *owner   = NULL;
    int           nvis = 0, ndev, nb = 0, nbatch, d, k, mi, r, c, f, w;
    dim3          grid;

    CK(cudaGetDeviceCount(&nvis));
    if (nvis < 1) {
        snprintf(msg, msgn, "no cuda device found");
        return -1;
    }
    if (p->ngpu < 0 || p->ngpu > nvis) {
        snprintf(msg, msgn, "ngpu=%d but %d cuda device%s visible",
                 p->ngpu, nvis, nvis == 1 ? " is" : "s are");
        return -1;
    }
    ndev = p->ngpu == 0 ? nvis : p->ngpu;
    if (ndev > 64) ndev = 64;
    if (ndev > p->nm) ndev = p->nm;

    /* the batch: shape-dependent only (see the file comment). */
    nbatch = p->nwin < BATCH_WINDOWS ? p->nwin : BATCH_WINDOWS;
    while (nbatch > 1 && (size_t)nbatch * wsize * sizeof(float2) > BATCH_BYTES)
        nbatch--;
    if (p->rms) nbatch = 1;

    rs->ndev = ndev;
    rs->dev  = (dev_state *)calloc((size_t)ndev, sizeof *rs->dev);
    owner    = (int *)malloc((size_t)p->nm * sizeof *owner);
    rs->pairs  = (int2 *)malloc((size_t)p->nm * nr * sizeof *rs->pairs);
    rs->rot    = (float2 *)malloc((size_t)p->nm * nr * sizeof *rs->rot);
    rs->mrecv  = (int *)malloc((size_t)p->nm * sizeof *rs->mrecv);
    rs->pref32 = (float *)calloc((size_t)ncomp * nfreq, sizeof *rs->pref32);
    rs->sshost = (double *)calloc((size_t)p->nwin, sizeof *rs->sshost);
    if (rs->dev == NULL || owner == NULL || rs->pairs == NULL ||
        rs->rot == NULL || rs->mrecv == NULL || rs->pref32 == NULL ||
        rs->sshost == NULL) {
        free(owner);
        snprintf(msg, msgn, "out of memory");
        return -1;
    }
    if (p->decon)
        for (c = 0; c < ncomp * nfreq; c++)
            rs->pref32[c] = (float)p->pref[c];
    partition(p, ndev, owner);

    for (k = 0; k < 2; k++)
        CK(cudaHostAlloc((void **)&rs->host[k],
                         (size_t)nbatch * wsize * sizeof(float2),
                         cudaHostAllocDefault));

    /* per device: its masters, its pair list, its rotation table,
     * its accumulator, its window buffers. */
    for (d = 0; d < ndev; d++) {
        dev_state *ds = &rs->dev[d];
        size_t     stage_n;

        ds->id = d;
        CK(cudaSetDevice(d));
        CK(cudaStreamCreate(&ds->stream));
        for (k = 0; k < 2; k++) {
            CK(cudaEventCreateWithFlags(&ds->copied[k],
                                        cudaEventDisableTiming));
            CK(cudaMalloc((void **)&ds->win[k],
                          (size_t)nbatch * wsize * sizeof(float2)));
        }
        ds->nm_dev = 0;
        for (mi = 0; mi < p->nm; mi++) if (owner[mi] == d) ds->nm_dev++;
        ds->mi_of = (int *)malloc((size_t)ds->nm_dev * sizeof *ds->mi_of);
        if (ds->mi_of == NULL) {
            free(owner);
            snprintf(msg, msgn, "out of memory");
            return -1;
        }
        k = 0;
        ds->npair = 0;
        for (mi = 0; mi < p->nm; mi++) {
            const int m = p->masters[mi];

            if (owner[mi] != d) continue;
            ds->mi_of[k] = mi;
            for (r = p->sym_on ? m : 0; r < nr; r++) {
                rs->pairs[ds->npair] = make_int2(k, r);
                if (p->rotate) {
                    const double th = xcorr_pair_angle(p, m, r);

                    rs->rot[ds->npair] = make_float2((float)cos(th),
                                                     (float)sin(th));
                }
                ds->npair++;
            }
            k++;
        }
        stage_n = (size_t)nblocks * ds->nm_dev * slab;
        CK(cudaMalloc((void **)&ds->acc, stage_n * sizeof(float2)));
        CK(cudaMemset(ds->acc, 0, stage_n * sizeof(float2)));
        CK(cudaMalloc((void **)&ds->pairs, (size_t)ds->npair * sizeof(int2)));
        CK(cudaMemcpy(ds->pairs, rs->pairs, (size_t)ds->npair * sizeof(int2),
                      cudaMemcpyHostToDevice));
        for (k = 0; k < ds->nm_dev; k++)
            rs->mrecv[k] = p->masters[ds->mi_of[k]];
        CK(cudaMalloc((void **)&ds->mrecv, (size_t)ds->nm_dev * sizeof(int)));
        CK(cudaMemcpy(ds->mrecv, rs->mrecv, (size_t)ds->nm_dev * sizeof(int),
                      cudaMemcpyHostToDevice));
        if (p->rotate) {
            CK(cudaMalloc((void **)&ds->rot, (size_t)ds->npair * sizeof(float2)));
            CK(cudaMemcpy(ds->rot, rs->rot, (size_t)ds->npair * sizeof(float2),
                          cudaMemcpyHostToDevice));
        }
        if (p->decon) {
            CK(cudaMalloc((void **)&ds->pref, (size_t)ncomp * nfreq * sizeof(float)));
            CK(cudaMemcpy(ds->pref, rs->pref32,
                          (size_t)ncomp * nfreq * sizeof(float),
                          cudaMemcpyHostToDevice));
        }
        if (p->rms) {
            CK(cudaMalloc((void **)&ds->ss, (size_t)p->nwin * sizeof(double)));
            CK(cudaMemset(ds->ss, 0, (size_t)p->nwin * sizeof(double)));
        }
    }
    free(owner);
    owner = NULL;

    grid.x = (unsigned)((nfreq + THREADS - 1) / THREADS);
    grid.z = 1;

    /* the stream of batches: read once into the free host buffer,
     * broadcast to every device, launch; the event on each device
     * guards the host buffer's reuse two batches later. */
    for (w = 0, k = 0; w < p->nwin; w += nb, k++) {
        float2 *hb = rs->host[k & 1];
        int     i;

        nb = p->nwin - w < nbatch ? p->nwin - w : nbatch;
        for (d = 0; d < ndev; d++) {
            CK(cudaSetDevice(rs->dev[d].id));
            CK(cudaEventSynchronize(rs->dev[d].copied[k & 1]));
        }
        for (i = 0; i < nb; i++) {
            if (p->read(p->ctx, w + i, (gb_complex *)(hb + (size_t)i * wsize)) != 0) {
                snprintf(msg, msgn, "reading window %d failed", w + i);
                return -1;
            }
        }
        for (d = 0; d < ndev; d++) {
            dev_state *ds = &rs->dev[d];
            dev_state  view;

            CK(cudaSetDevice(ds->id));
            CK(cudaMemcpyAsync(ds->win[k & 1], hb,
                               (size_t)nb * wsize * sizeof(float2),
                               cudaMemcpyHostToDevice, ds->stream));
            CK(cudaEventRecord(ds->copied[k & 1], ds->stream));
            grid.y = (unsigned)(ds->npair < MAX_GRID_Y ? ds->npair : MAX_GRID_Y);
            view = *ds;
            view.win[0] = ds->win[k & 1];
            if (ncomp == 1)      launch<1>(&view, p, nb, eps, grid);
            else if (ncomp == 3) launch<3>(&view, p, nb, eps, grid);
            else                 launch<4>(&view, p, nb, eps, grid);
            CK(cudaGetLastError());
            if (p->rms) {
                const int zc = ncomp == 1 ? 0 : 2;

                rms_kernel<<<grid, THREADS, 0, ds->stream>>>(
                    ds->acc, zc * ncomp + zc, nfreq, nr, ds->pairs, ds->npair,
                    ds->mrecv, p->sym_on, ds->nm_dev, ds->ss + w);
                CK(cudaGetLastError());
            }
        }
    }

    /* gather: each device's float32 accumulator widens into the host
     * double complex volume at its masters' slots; the rms partials
     * sum across devices. */
    for (d = 0; d < ndev; d++) {
        dev_state *ds = &rs->dev[d];
        size_t     stage_n = (size_t)nblocks * ds->nm_dev * slab;
        int        b;

        CK(cudaSetDevice(ds->id));
        CK(cudaStreamSynchronize(ds->stream));
        free(rs->stage);
        rs->stage = (float2 *)malloc(stage_n * sizeof(float2));
        if (rs->stage == NULL) {
            snprintf(msg, msgn, "out of memory");
            return -1;
        }
        CK(cudaMemcpy(rs->stage, ds->acc, stage_n * sizeof(float2),
                      cudaMemcpyDeviceToHost));
        for (b = 0; b < nblocks; b++) {
            for (k = 0; k < ds->nm_dev; k++) {
                const float2 *src = rs->stage + ((size_t)b * ds->nm_dev + k) * slab;
                double       *dst = accd + 2 * (((size_t)b * p->nm + ds->mi_of[k]) * slab);

                for (r = 0; r < nr; r++) {
                    for (f = 0; f < nfreq; f++) {
                        const size_t at = (size_t)r * nfreq + f;

                        dst[2 * at]     = src[at].x;
                        dst[2 * at + 1] = src[at].y;
                    }
                }
            }
        }
        if (p->rms) {
            double *part = (double *)malloc((size_t)p->nwin * sizeof *part);

            if (part == NULL) {
                snprintf(msg, msgn, "out of memory");
                return -1;
            }
            if (cudaMemcpy(part, ds->ss, (size_t)p->nwin * sizeof(double),
                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                free(part);
                snprintf(msg, msgn, "cuda: copying the rms partials failed");
                return -1;
            }
            for (w = 0; w < p->nwin; w++) rs->sshost[w] += part[w];
            free(part);
        }
    }
    if (p->rms)
        for (w = 0; w < p->nwin; w++)
            rmscurve[w] = (float)(sqrt(rs->sshost[w]) / (double)(w + 1));
    return 0;
}

extern "C" int xcorr_cuda_run(const xcorr_plan *p, double *acc,
                              float *rmscurve, char *msg, size_t msgn)
{
    run_state rs;
    int       rc;

    memset(&rs, 0, sizeof rs);
    rc = run(p, &rs, acc, rmscurve, msg, msgn);
    teardown(&rs);
    return rc;
}
