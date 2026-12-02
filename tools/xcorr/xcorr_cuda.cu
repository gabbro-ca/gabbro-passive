/* the xcorr tool: the cuda backend of the stack.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, September 2026.
 *
 * Copyright 2026 The gabbro authors
 *
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 The gabbro authors
 * Provenance: original work.
 * Algorithm:  Girard (2019), UWA PhD thesis,
 *             doi:10.26182/5d1ad35f77f01;
 *             Girard and Shragge (2020), Geophysical Prospecting
 *             68(1):293-312, doi:10.1111/1365-2478.12794;
 *             Girard and Shragge (2020), Direct migration of ambient
 *             seismic data, Geophysical Prospecting 68(1):270-292,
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
 * (greedy, longest remaining row first) within what each device's
 * memory holds; under the shortcut a device computes only the pairs
 * r >= m and main.c fills the rest by the involution; the RMS
 * diagnostic is reduced per device and summed on the host.
 *
 * the water levels are formed on the host, in double from the double
 * reference as the cpu backend forms them, and reach the device
 * rounded once to float32: formed on the device from float32 powers,
 * the product of two powers left float32's range below powers of
 * about 1e-19, and the water level vanished there (the outside
 * review of 2026-12-01).
 *
 * the batch of masters (spec sect. 7, the 2026-09-17 addendum) is
 * main.c's: this backend says how many masters the devices hold at
 * once, from their free memory less a fifth of headroom, and runs
 * one pass per batch. a device's accumulator is its share of the
 * batch, [nblocks][nm_dev][nr][nfreq] float2, and leaves the card
 * one row at a time, widened to double for the sink; no host buffer
 * holds more than one row of the stack.
 *
 * windows travel in batches: a thread owns one (pair, frequency),
 * sums the batch in registers, and touches its accumulators once per
 * batch rather than once per window. the batch length depends on the
 * shape alone (and on rms=y, which needs the running norm after every
 * window and so sets it to one), never on the device count or the
 * host budget, so ngpu=1 and ngpu=2 run identical arithmetic per
 * element (the spec's rtol 1e-6 between them), and so do two
 * machines; pinned buffers the budget cannot hold are a refusal, not
 * a shorter batch. the one device-dependent case, a card too small
 * for one master beside the batch, drops it to one window, and the
 * batch is recorded in the header (xcorr_cuda_wbatch) so gb repro
 * can tell the two apart.
 *
 * the RMS curve is reduced in a fixed order: per launch every block
 * leaves its partial in its own slot, and one block sums the slots
 * in sequence, so two runs on one card give the same bytes.
 *
 * GB_XCORR_CUDA_CAP=<n> in the environment caps the masters a device
 * holds at n: a debugging hook, so the agreement test can drive the
 * multi-batch, multi-card path on small data (the review of
 * 2026-10-10, G3). a device whose share of a batch is empty, the tail
 * batch of fewer masters than cards, gets no memory and no launch.
 *
 * deferred, per the handover: the pread plus POSIX_FADV_DONTNEED
 * streaming read (the reader is main.c's, over the core's file
 * layer), and a per-device inverse FFT for domain=time (the host
 * transform runs per row in main.c, shared with the cpu path). */

#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xcorr.h"

#define BATCH_WINDOWS  16                    /* windows per transfer  */
#define BATCH_BYTES    (256u << 20)          /* cap on one host slab  */
#define THREADS        128                   /* per block, along f    */
#define MAX_GRID_Y     65535
#define MAX_DEV        64
#define HEADROOM       0.8                   /* of a device's free    */
#define CAP_ENV        "GB_XCORR_CUDA_CAP"   /* debug cap, see above  */

/* the reader fills gb_complex and the device reads float2 from the
 * same bytes (the cast in run) */
static_assert(sizeof(gb_complex) == sizeof(float2),
              "gb_complex and float2 must be one size");
static_assert(alignof(gb_complex) <= alignof(float2),
              "float2 must be at least as aligned as gb_complex");

/* one device's share of the batch and its memory. */
struct dev_state {
    int           id;
    cudaStream_t  stream;
    cudaEvent_t   copied[2];         /* h2d of host buffer k is done  */
    float2       *win[2];            /* [nb][ncomp][nr][nfreq]        */
    float2       *acc;               /* [nblocks][nm_dev][nr][nfreq]  */
    int2         *pairs;             /* [npair] (local master, r)     */
    int          *mrecv;             /* [nm_dev] receiver of master   */
    float2       *rot;               /* [npair] (cos, sin) per pair   */
    float        *wl;                /* [nblocks * nfreq]             */
    double       *ss;                /* [nwin] rms partials           */
    double       *red;               /* [nred] rms slots, one a block */
    int           nm_dev, npair, nred;
};

struct run_state {
    dev_state  *dev;
    int         ndev;
    float2     *host[2];             /* pinned, [nb][ncomp][nr][nfreq] */
    float2     *stage;               /* host, one row [nr][nfreq]      */
    double     *rowd;                /* host, the row widened          */
    double     *part;                /* host, [nwin] one device's ss   */
    float      *wl32;                /* host, [nblocks * nfreq]        */
    int2       *pairs;               /* host scratch, [nb * nr]        */
    float2     *rot;                 /* host scratch, [nb * nr]        */
    int        *mrecv;               /* host scratch, [nb]             */
    int        *owner;               /* host, [nb] device of master    */
    int        *local;               /* host, [nb] slot on its device  */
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
 * are sized at compile time. a denominator of zero adds nothing, the
 * cpu backend's zero-power rule (spec sect. 3). wlt is the host's
 * table of water levels: eps P_i in row i under decon, eps
 * sqrt(P_i P_j) in row i NC + j under whiten. */
template <int NC>
__global__ void stack_kernel(const float2 *__restrict__ win, int nb,
                             int nfreq, int nr,
                             const int2  *__restrict__ pairs, int npair,
                             const int   *__restrict__ mrecv,
                             const float2 *__restrict__ rot, int rotate,
                             int norm, const float *__restrict__ wlt,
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
        float      wl[NC * NC];
        int        w, c, i, j;

        if (rotate) { cth = rot[pi].x; sth = rot[pi].y; }
        for (i = 0; i < NC * NC; i++) {
            sum[i] = make_float2(0.0f, 0.0f);
            wl[i]  = 0.0f;
        }
        /* the whitening water level per block, eps times the root of
         * the mean master powers' product (spec sect. 3): window
         * independent, so once per thread. */
        if (norm == XCORR_NORM_WHITEN)
            for (i = 0; i < NC * NC; i++)
                wl[i] = wlt[i * nfreq + f];

        for (w = 0; w < nb; w++) {
            const float2 *base = win + (size_t)w * NC * slab;
            float2 xm[NC], xr[NC];

            for (c = 0; c < NC; c++) {
                xm[c] = base[c * slab + (size_t)m * nfreq + f];
                xr[c] = base[c * slab + (size_t)r * nfreq + f];
            }
            if (rotate && NC >= 3) {
                /* R = E cos + N sin, T = E sin - N cos, both stations
                 * with the same pair angle (spec sect. 3). */
                const float2 n = xm[0], e = xm[1];
                const float2 nn = xr[0], ee = xr[1];

                xm[0] = make_float2(e.x * cth + n.x * sth,
                                    e.y * cth + n.y * sth);
                xm[1] = make_float2(e.x * sth - n.x * cth,
                                    e.y * sth - n.y * cth);
                xr[0] = make_float2(ee.x * cth + nn.x * sth,
                                    ee.y * cth + nn.y * sth);
                xr[1] = make_float2(ee.x * sth - nn.x * cth,
                                    ee.y * sth - nn.y * cth);
            }
            for (i = 0; i < NC; i++) {
                float den = 1.0f;
                float am  = 0.0f;

                if (norm == XCORR_NORM_DECON) {
                    const float pw = xm[i].x * xm[i].x + xm[i].y * xm[i].y;

                    den = pw + wlt[i * nfreq + f];
                } else if (norm == XCORR_NORM_WHITEN) {
                    am = sqrtf(xm[i].x * xm[i].x + xm[i].y * xm[i].y);
                }
                for (j = 0; j < NC; j++) {
                    float2 v = cmul_conj(xm[i], xr[j]);

                    if (norm == XCORR_NORM_WHITEN) {
                        const float ar = sqrtf(xr[j].x * xr[j].x +
                                               xr[j].y * xr[j].y);

                        den = am * ar + wl[i * NC + j];
                    }
                    /* the quotient, as the host takes it, never a
                     * reciprocal: a denominator subnormal in float32 has
                     * none that is finite, and 0 * inf is a nan; a
                     * zero-power bin adds nothing */
                    if (den > 0.0f) {
                        sum[i * NC + j].x += v.x / den;
                        sum[i * NC + j].y += v.y / den;
                    }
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
 * reduced in double; every block leaves its partial in its own slot
 * of red, and rms_reduce_kernel sums the slots in a fixed order. */
__global__ void rms_kernel(const float2 *__restrict__ acc, int zb,
                           int nfreq, int nr, const int2 *__restrict__ pairs,
                           int npair, const int *__restrict__ mrecv,
                           int sym_on, int nm_dev, double *__restrict__ red)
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
    if (threadIdx.x == 0) red[blockIdx.y * gridDim.x + blockIdx.x] = part[0];
}

/* the n slots of one launch into ss[w]: one block, every thread over
 * a fixed stride, then the tree, so the order never changes between
 * runs (the review of 2026-10-10, G8). */
__global__ void rms_reduce_kernel(const double *__restrict__ red, int n,
                                  double *ss)
{
    __shared__ double part[THREADS];
    double    s = 0.0;
    int       i, stride;

    for (i = (int)threadIdx.x; i < n; i += THREADS) s += red[i];
    part[threadIdx.x] = s;
    __syncthreads();
    for (stride = THREADS / 2; stride > 0; stride /= 2) {
        if ((int)threadIdx.x < stride)
            part[threadIdx.x] += part[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) *ss = part[0];
}

/* ---- host code: the probe ------------------------------------- */

/* the launcher's probe, src/cli/cuda_probe.cu: the visible cards */
extern "C" int gb_cuda_probe(const char **reason);

/* the probe main.c installs before it selects the device (the
 * outside review of 2026-12-01): the cards the launcher's probe
 * counts, or none when this build holds no image of the kernels
 * above that device 0 can run, which cudaFuncGetAttributes answers
 * before any output exists (a launch would answer only after).
 * device=auto then takes the cpu with the core's notice, and
 * device=cuda refuses; both name the card and the architecture the
 * build lacks. */
extern "C" int xcorr_cuda_probe(const char **reason)
{
    static char        why[400];
    const void        *fn[] = { (const void *)stack_kernel<1>,
                                (const void *)stack_kernel<3>,
                                (const void *)stack_kernel<4>,
                                (const void *)rms_kernel,
                                (const void *)rms_reduce_kernel };
    cudaFuncAttributes at;
    cudaDeviceProp     dp;
    cudaError_t        err;
    int                n = gb_cuda_probe(reason), k;

    if (n < 1) return 0;
    err = cudaSetDevice(0);
    for (k = 0; err == cudaSuccess && k < (int)(sizeof fn / sizeof *fn); k++)
        err = cudaFuncGetAttributes(&at, fn[k]);
    if (err == cudaSuccess) return n;
    (void)cudaGetLastError();
    if ((err == cudaErrorNoKernelImageForDevice ||
         err == cudaErrorInvalidDeviceFunction) &&
        cudaGetDeviceProperties(&dp, 0) == cudaSuccess)
        snprintf(why, sizeof why, "cuda device 0, a %s, is sm_%d%d and this "
                 "build holds no kernel image for it; rebuild with %d%d in "
                 "CUDA_ARCH", dp.name, dp.major, dp.minor, dp.major, dp.minor);
    else
        snprintf(why, sizeof why, "%s", cudaGetErrorString(err));
    *reason = why;
    return 0;
}

/* ---- host code: sizing ---------------------------------------- */

/* the devices in use: every visible one, or ngpu= of them, never
 * more than the masters. */
static int device_count(const xcorr_plan *p, int *ndev,
                        char *msg, size_t msgn)
{
    int nvis = 0;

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
    *ndev = p->ngpu == 0 ? nvis : p->ngpu;
    /* the cap is said once per run, not once per master batch (the
     * 2026-10-15 review, N12) */
    if (*ndev > MAX_DEV) {
        static int said = 0;

        if (!said)
            fprintf(stderr, "xcorr: %d cuda devices %s; using the first "
                    "%d, the most the cuda backend drives\n", *ndev,
                    p->ngpu == 0 ? "are visible" : "asked for by ngpu=",
                    MAX_DEV);
        said  = 1;
        *ndev = MAX_DEV;
    }
    if (*ndev > p->nm)   *ndev = p->nm;
    return 0;
}

/* the window batch: the shape alone (see the file comment), one
 * window under rms=y. */
static int window_batch(const xcorr_plan *p)
{
    const size_t wsize = (size_t)p->nr * p->nfreq * (size_t)p->ncomp;
    int          nbatch;

    nbatch = p->nwin < BATCH_WINDOWS ? p->nwin : BATCH_WINDOWS;
    while (nbatch > 1 && (size_t)nbatch * wsize * sizeof(float2) > BATCH_BYTES)
        nbatch--;
    if (p->rms) nbatch = 1;
    return nbatch;
}

/* the two pinned host buffers of a batch, the backend's one host
 * cost that scales with the shape. */
static int64_t pinned_bytes(const xcorr_plan *p, int nbatch)
{
    const int64_t wsize = (int64_t)p->nr * p->nfreq * p->ncomp;

    return 2 * (int64_t)nbatch * wsize * (int64_t)sizeof(float2);
}

/* the debug cap on a device's masters, CAP_ENV, or 0 for none. */
static int debug_cap(void)
{
    const char *s = getenv(CAP_ENV);
    long        v;

    if (s == NULL || *s == '\0') return 0;
    v = strtol(s, NULL, 10);
    return v > 0 && v <= INT_MAX ? (int)v : 0;
}

/* a device's bytes: per master the accumulator rows, the pair list,
 * and the rotation table; fixed, the two window buffers and the
 * small tables. */
static int64_t master_bytes(const xcorr_plan *p)
{
    const int64_t row = (int64_t)p->nr * p->nfreq;

    return (int64_t)p->ncomp * p->ncomp * row * (int64_t)sizeof(float2) +
           (int64_t)p->nr * (int64_t)(sizeof(int2) + sizeof(float2)) +
           (int64_t)sizeof(int);
}

static int64_t fixed_bytes(const xcorr_plan *p, int nbatch)
{
    const int64_t wsize = (int64_t)p->nr * p->nfreq * p->ncomp;

    return 2 * (int64_t)nbatch * wsize * (int64_t)sizeof(float2) +
           (int64_t)p->ncomp * p->ncomp * p->nfreq * (int64_t)sizeof(float) +
           (int64_t)p->nwin * (int64_t)sizeof(double);
}

/* masters device d holds beside the window buffers, from its free
 * memory less the headroom; zero when not even one. */
static int device_cap(const xcorr_plan *p, int d, int nbatch, int *cap,
                      char *msg, size_t msgn)
{
    size_t  freeb = 0, totalb = 0;
    int64_t usable;

    CK(cudaSetDevice(d));
    CK(cudaMemGetInfo(&freeb, &totalb));
    usable = (int64_t)((double)freeb * HEADROOM) - fixed_bytes(p, nbatch);
    *cap   = usable > 0 ? (int)(usable / master_bytes(p)) : 0;
    if (*cap > p->nm) *cap = p->nm;
    if (debug_cap() > 0 && *cap > debug_cap()) *cap = debug_cap();
    return 0;
}

/* the plan the batch runs under: the devices, the window batch,
 * and each device's capacity. a device that cannot hold one master
 * beside the window batch gets the batch dropped to one window for
 * every device (the arithmetic stays the same across devices), and
 * a device that still cannot is the failure named. */
static int size_up(const xcorr_plan *p, int *ndev, int *nbatch, int *cap,
                   char *msg, size_t msgn)
{
    int d, tries;

    if (device_count(p, ndev, msg, msgn) != 0) return -1;
    *nbatch = window_batch(p);
    if (pinned_bytes(p, *nbatch) > p->budget / 2) {
        snprintf(msg, msgn, "the cuda backend's pinned window buffers "
                 "(%.1f GB) need more than half of what mem= leaves; "
                 "raise mem=", (double)pinned_bytes(p, *nbatch) / 1073741824.0);
        return -1;
    }
    for (tries = 0; tries < 2; tries++) {
        int short_dev = -1;

        for (d = 0; d < *ndev; d++) {
            if (device_cap(p, d, *nbatch, &cap[d], msg, msgn) != 0) return -1;
            if (cap[d] < 1 && short_dev < 0) short_dev = d;
        }
        if (short_dev < 0) return 0;
        if (*nbatch == 1) {
            snprintf(msg, msgn, "cuda device %d cannot hold one master's "
                     "rows (%.1f GB) beside one window", short_dev,
                     (double)master_bytes(p) / 1073741824.0);
            return -1;
        }
        *nbatch = 1;
    }
    return 0;
}

extern "C" int xcorr_cuda_capacity(xcorr_plan *p, char *msg, size_t msgn)
{
    int     cap[MAX_DEV];
    int     ndev, nbatch, d;
    int64_t total = 0;

    if (size_up(p, &ndev, &nbatch, cap, msg, msgn) != 0) return -1;
    p->wbatch = nbatch;
    for (d = 0; d < ndev; d++) total += cap[d];
    if (total > p->nm) total = p->nm;
    return (int)total;
}

/* ---- host code: the batch ------------------------------------- */

/* masters to devices by balanced summed row length (spec sect. 7):
 * rows sorted longest first, each to the least loaded device with
 * room for it. the row of master m is nr - m under the shortcut, nr
 * otherwise. */
static int partition(const xcorr_plan *p, int m0, int nb, int ndev,
                     const int *cap, int *owner, int *local,
                     char *msg, size_t msgn)
{
    int    *order = (int *)malloc((size_t)nb * sizeof *order);
    int64_t load[MAX_DEV];
    int     count[MAX_DEV];
    int     k, d;

    if (order == NULL) {
        snprintf(msg, msgn, "out of memory");
        return -1;
    }
    for (k = 0; k < nb; k++) order[k] = k;
    /* insertion sort by row length, descending, stable */
    for (k = 1; k < nb; k++) {
        int cur = order[k], j = k - 1;
        int64_t lc = p->sym_on ? p->nr - p->masters[m0 + cur] : p->nr;

        while (j >= 0) {
            int64_t lj = p->sym_on ? p->nr - p->masters[m0 + order[j]] : p->nr;

            if (lj >= lc) break;
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = cur;
    }
    for (d = 0; d < ndev; d++) { load[d] = 0; count[d] = 0; }
    for (k = 0; k < nb; k++) {
        int     cur  = order[k];
        int     best = -1;
        int64_t row  = p->sym_on ? p->nr - p->masters[m0 + cur] : p->nr;

        for (d = 0; d < ndev; d++)
            if (count[d] < cap[d] && (best < 0 || load[d] < load[best]))
                best = d;
        if (best < 0) {
            free(order);
            snprintf(msg, msgn, "the devices' free memory shrank since "
                     "the batch was sized");
            return -1;
        }
        owner[cur]   = best;
        local[cur]   = count[best];
        load[best]  += row;
        count[best] += 1;
    }
    free(order);
    return 0;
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
        if (ds->wl)    cudaFree(ds->wl);
        if (ds->ss)    cudaFree(ds->ss);
        if (ds->red)   cudaFree(ds->red);
        if (ds->stream) cudaStreamDestroy(ds->stream);
    }
    for (k = 0; k < 2; k++) if (rs->host[k]) cudaFreeHost(rs->host[k]);
    free(rs->dev);
    free(rs->stage);
    free(rs->rowd);
    free(rs->part);
    free(rs->wl32);
    free(rs->pairs);
    free(rs->rot);
    free(rs->mrecv);
    free(rs->owner);
    free(rs->local);
    (void)cudaGetLastError();
}

template <int NC>
static void launch(const dev_state *ds, const xcorr_plan *p, int nb,
                   dim3 grid)
{
    stack_kernel<NC><<<grid, THREADS, 0, ds->stream>>>(
        ds->win[0], nb, p->nfreq, p->nr, ds->pairs, ds->npair, ds->mrecv,
        ds->rot, p->rotate, p->norm, ds->wl, ds->nm_dev, ds->acc);
}

static int run(const xcorr_plan *p, run_state *rs, int m0, int nbm,
               char *msg, size_t msgn)
{
    const int     ncomp   = p->ncomp;
    const int     nfreq   = p->nfreq;
    const int     nr      = p->nr;
    const int     nblocks = ncomp * ncomp;
    const size_t  slab    = (size_t)nr * nfreq;          /* per component */
    const size_t  wsize   = slab * (size_t)ncomp;        /* per window    */
    int           cap[MAX_DEV];
    int           ndev, nb = 0, nbatch, d, k, r, c, f, w, b;
    dim3          grid;

    if (size_up(p, &ndev, &nbatch, cap, msg, msgn) != 0) return -1;
    if (p->wbatch > 0 && nbatch != p->wbatch) {
        snprintf(msg, msgn, "the window batch is %d now and was %d when the "
                 "header recorded it; a device's free memory shrank since",
                 nbatch, p->wbatch);
        return -1;
    }

    /* teardown walks ndev devices, so the count follows the array */
    rs->dev    = (dev_state *)calloc((size_t)ndev, sizeof *rs->dev);
    rs->ndev   = rs->dev != NULL ? ndev : 0;
    rs->owner  = (int *)malloc((size_t)nbm * sizeof *rs->owner);
    rs->local  = (int *)malloc((size_t)nbm * sizeof *rs->local);
    rs->pairs  = (int2 *)malloc((size_t)nbm * nr * sizeof *rs->pairs);
    rs->rot    = (float2 *)malloc((size_t)nbm * nr * sizeof *rs->rot);
    rs->mrecv  = (int *)malloc((size_t)nbm * sizeof *rs->mrecv);
    rs->wl32   = (float *)calloc((size_t)nblocks * nfreq, sizeof *rs->wl32);
    rs->stage  = (float2 *)malloc(slab * sizeof *rs->stage);
    rs->rowd   = (double *)malloc(2 * slab * sizeof *rs->rowd);
    rs->part   = (double *)malloc((size_t)p->nwin * sizeof *rs->part);
    if (rs->dev == NULL || rs->owner == NULL || rs->local == NULL ||
        rs->pairs == NULL || rs->rot == NULL || rs->mrecv == NULL ||
        rs->wl32 == NULL || rs->stage == NULL || rs->rowd == NULL ||
        rs->part == NULL) {
        snprintf(msg, msgn, "out of memory");
        return -1;
    }
    /* the water levels as the cpu backend forms them, in double from
     * the double reference, rounded once to float32: eps P_i under
     * decon, eps sqrt(P_i P_j) under whiten (spec sect. 3) */
    if (p->norm == XCORR_NORM_DECON)
        for (c = 0; c < ncomp * nfreq; c++)
            rs->wl32[c] = (float)(p->eps * p->pref[c]);
    else if (p->norm == XCORR_NORM_WHITEN)
        for (b = 0; b < nblocks; b++)
            for (f = 0; f < nfreq; f++)
                rs->wl32[b * nfreq + f] = (float)(p->eps *
                    sqrt(p->pref[(b / ncomp) * nfreq + f] *
                         p->pref[(b % ncomp) * nfreq + f]));
    if (partition(p, m0, nbm, ndev, cap, rs->owner, rs->local,
                  msg, msgn) != 0)
        return -1;

    for (k = 0; k < 2; k++)
        CK(cudaHostAlloc((void **)&rs->host[k],
                         (size_t)nbatch * wsize * sizeof(float2),
                         cudaHostAllocDefault));

    grid.x = (unsigned)((nfreq + THREADS - 1) / THREADS);
    grid.z = 1;

    /* per device: its masters, its pair list, its rotation table,
     * its accumulator, its window buffers. a device with no master in
     * this batch (the tail batch, fewer masters than cards) gets no
     * memory and no launch. */
    for (d = 0; d < ndev; d++) {
        dev_state *ds = &rs->dev[d];
        size_t     acc_n;
        unsigned   gy;

        ds->id     = d;
        ds->nm_dev = 0;
        ds->npair  = 0;
        for (k = 0; k < nbm; k++) {
            const int m = p->masters[m0 + k];

            if (rs->owner[k] != d) continue;
            rs->mrecv[rs->local[k]] = m;
            ds->nm_dev++;
            for (r = p->sym_on ? m : 0; r < nr; r++) {
                rs->pairs[ds->npair] = make_int2(rs->local[k], r);
                if (p->rotate) {
                    const double th = xcorr_pair_angle(p, m, r);

                    rs->rot[ds->npair] = make_float2((float)cos(th),
                                                     (float)sin(th));
                }
                ds->npair++;
            }
        }
        if (ds->nm_dev == 0) continue;
        CK(cudaSetDevice(d));
        CK(cudaStreamCreate(&ds->stream));
        for (k = 0; k < 2; k++) {
            CK(cudaEventCreateWithFlags(&ds->copied[k],
                                        cudaEventDisableTiming));
            CK(cudaMalloc((void **)&ds->win[k],
                          (size_t)nbatch * wsize * sizeof(float2)));
        }
        acc_n = (size_t)nblocks * ds->nm_dev * slab;
        CK(cudaMalloc((void **)&ds->acc, acc_n * sizeof(float2)));
        CK(cudaMemset(ds->acc, 0, acc_n * sizeof(float2)));
        CK(cudaMalloc((void **)&ds->pairs, (size_t)ds->npair * sizeof(int2)));
        CK(cudaMemcpy(ds->pairs, rs->pairs, (size_t)ds->npair * sizeof(int2),
                      cudaMemcpyHostToDevice));
        CK(cudaMalloc((void **)&ds->mrecv, (size_t)ds->nm_dev * sizeof(int)));
        CK(cudaMemcpy(ds->mrecv, rs->mrecv, (size_t)ds->nm_dev * sizeof(int),
                      cudaMemcpyHostToDevice));
        if (p->rotate) {
            CK(cudaMalloc((void **)&ds->rot, (size_t)ds->npair * sizeof(float2)));
            CK(cudaMemcpy(ds->rot, rs->rot, (size_t)ds->npair * sizeof(float2),
                          cudaMemcpyHostToDevice));
        }
        if (p->norm != XCORR_NORM_NONE) {
            CK(cudaMalloc((void **)&ds->wl, (size_t)nblocks * nfreq * sizeof(float)));
            CK(cudaMemcpy(ds->wl, rs->wl32,
                          (size_t)nblocks * nfreq * sizeof(float),
                          cudaMemcpyHostToDevice));
        }
        if (p->rms) {
            gy       = (unsigned)(ds->npair < MAX_GRID_Y ? ds->npair : MAX_GRID_Y);
            ds->nred = (int)(grid.x * gy);
            CK(cudaMalloc((void **)&ds->ss, (size_t)p->nwin * sizeof(double)));
            CK(cudaMemset(ds->ss, 0, (size_t)p->nwin * sizeof(double)));
            CK(cudaMalloc((void **)&ds->red, (size_t)ds->nred * sizeof(double)));
        }
    }

    /* the stream of batches: read once into the free host buffer,
     * broadcast to every device, launch; the event on each device
     * guards the host buffer's reuse two batches later, and the
     * device buffer's reuse is the stream's own order. */
    for (w = 0, k = 0; w < p->nwin; w += nb, k++) {
        float2 *hb = rs->host[k & 1];
        int     i;

        nb = p->nwin - w < nbatch ? p->nwin - w : nbatch;
        for (d = 0; d < ndev; d++) {
            if (rs->dev[d].npair == 0) continue;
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

            if (ds->npair == 0) continue;
            CK(cudaSetDevice(ds->id));
            CK(cudaMemcpyAsync(ds->win[k & 1], hb,
                               (size_t)nb * wsize * sizeof(float2),
                               cudaMemcpyHostToDevice, ds->stream));
            CK(cudaEventRecord(ds->copied[k & 1], ds->stream));
            grid.y = (unsigned)(ds->npair < MAX_GRID_Y ? ds->npair : MAX_GRID_Y);
            view = *ds;
            view.win[0] = ds->win[k & 1];
            if (ncomp == 1)      launch<1>(&view, p, nb, grid);
            else if (ncomp == 3) launch<3>(&view, p, nb, grid);
            else                 launch<4>(&view, p, nb, grid);
            CK(cudaGetLastError());
            if (p->rms) {
                const int zc = ncomp == 1 ? 0 : 2;

                rms_kernel<<<grid, THREADS, 0, ds->stream>>>(
                    ds->acc, zc * ncomp + zc, nfreq, nr, ds->pairs, ds->npair,
                    ds->mrecv, p->sym_on, ds->nm_dev, ds->red);
                CK(cudaGetLastError());
                rms_reduce_kernel<<<1, THREADS, 0, ds->stream>>>(
                    ds->red, ds->nred, ds->ss + w);
                CK(cudaGetLastError());
            }
        }
    }
    for (d = 0; d < ndev; d++) {
        if (rs->dev[d].npair == 0) continue;
        CK(cudaSetDevice(rs->dev[d].id));
        CK(cudaStreamSynchronize(rs->dev[d].stream));
    }

    /* the rows out, in the output's order (block, then master): each
     * leaves its device as float2, widens on the host, and goes to
     * the sink; the rms partials sum across devices. */
    for (b = 0; b < nblocks; b++) {
        for (k = 0; k < nbm; k++) {
            const dev_state *ds  = &rs->dev[rs->owner[k]];
            const float2    *src = ds->acc +
                ((size_t)b * ds->nm_dev + rs->local[k]) * slab;

            CK(cudaSetDevice(ds->id));
            CK(cudaMemcpy(rs->stage, src, slab * sizeof(float2),
                          cudaMemcpyDeviceToHost));
            for (r = 0; r < nr; r++) {
                for (f = 0; f < nfreq; f++) {
                    const size_t at = (size_t)r * nfreq + f;

                    rs->rowd[2 * at]     = rs->stage[at].x;
                    rs->rowd[2 * at + 1] = rs->stage[at].y;
                }
            }
            if (p->emit(p->ectx, b, m0 + k, rs->rowd) != 0) {
                snprintf(msg, msgn, "placing block %d master %d failed",
                         b, m0 + k);
                return -1;
            }
        }
    }
    if (p->rms) {
        for (d = 0; d < ndev; d++) {
            if (rs->dev[d].npair == 0) continue;
            CK(cudaSetDevice(rs->dev[d].id));
            CK(cudaMemcpy(rs->part, rs->dev[d].ss,
                          (size_t)p->nwin * sizeof(double),
                          cudaMemcpyDeviceToHost));
            for (w = 0; w < p->nwin; w++) p->ss[w] += rs->part[w];
        }
    }
    return 0;
}

extern "C" int xcorr_cuda_run(const xcorr_plan *p, int m0, int nb,
                              char *msg, size_t msgn)
{
    run_state rs;
    int       rc;

    memset(&rs, 0, sizeof rs);
    rc = run(p, &rs, m0, nb, msg, msgn);
    teardown(&rs);
    return rc;
}
