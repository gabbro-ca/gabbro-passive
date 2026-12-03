/* the arraybeam tool's cuda backend: the spectra, the CSDM and the steering sums on the card.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, October 2026.
 *
 * Copyright 2026 The gabbro authors
 *
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 The gabbro authors
 * Provenance: original work.
 * Algorithm:  Bartlett beam after Lacoss, Kelly and Toksoz (1969),
 *             Geophysics 34:21-38, and Rost and Thomas (2002), Rev.
 *             Geophys. 40:1008; Capon (1969), Proc. IEEE 57:1408-1418;
 *             matched field after Bucker (1976), JASA 59:368-373, and
 *             Corciulo and others (2012), Geophysics 77:KS33-KS41;
 *             slowness convention of the core's ADR 0056;
 *             docs/specs/array-beams-v1.md.
 *
 * the device story (core docs/design/gpu-device-story.md): the cpu
 * backend is the reference and this one must agree with it to 1e-4
 * (anchor B8). the card does the per-window transforms (cuFFT D2Z,
 * batched over receivers), the band extraction and whitening, the
 * CSDM accumulation, and the steering sums over the grid
 * (beam_kernel, register-tiled, the phasors stepped by recurrence
 * over the bins); the subarrays, the pair masks, capon's inverse and
 * the peaks are the shared host core of arraybeam_cpu.c. everything
 * is double.
 */
#include <cuda_runtime.h>
#include <cufft.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arraybeam.h"

#define THREADS 256
#define AB_PI   3.14159265358979323846

#define CK(call) do {                                                  \
        cudaError_t err_ = (call);                                     \
        if (err_ != cudaSuccess) {                                     \
            snprintf(msg, msgn, "cuda: %s", cudaGetErrorString(err_)); \
            rc = -1; goto done;                                        \
        }                                                              \
    } while (0)
#define CF(call) do {                                                  \
        cufftResult res_ = (call);                                     \
        if (res_ != CUFFT_SUCCESS) {                                   \
            snprintf(msg, msgn, "cufft: error %d", (int)res_);         \
            rc = -1; goto done;                                        \
        }                                                              \
    } while (0)

/* spec[j][k] = the band bin kmin + k of receiver j's transform,
 * whitened when asked, zero when the receiver is dead */
__global__ void band_kernel(const cufftDoubleComplex *__restrict__ full,
                            const char *__restrict__ live,
                            cufftDoubleComplex *__restrict__ spec,
                            int n2, int nf, int kmin, int nk, int whiten)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int j, k;
    cufftDoubleComplex v;

    if (idx >= (long long)n2 * nk) return;
    j = (int)(idx / nk);
    k = (int)(idx % nk);
    if (!live[j]) { v.x = 0.0; v.y = 0.0; spec[idx] = v; return; }
    v = full[(long long)j * nf + kmin + k];
    if (whiten) {
        double mag = sqrt(v.x * v.x + v.y * v.y);

        if (mag > 0.0) { v.x /= mag; v.y /= mag; }
    }
    spec[idx] = v;
}

/* csdm[k][j][l] += S_j conj(S_l) over the live pairs of one window */
__global__ void csdm_kernel(const cufftDoubleComplex *__restrict__ spec,
                            const char *__restrict__ live,
                            double *__restrict__ csdm, int n2, int nk)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int k, j, l;
    cufftDoubleComplex a, b;

    if (idx >= (long long)nk * n2 * n2) return;
    k = (int)(idx / ((long long)n2 * n2));
    j = (int)((idx / n2) % n2);
    l = (int)(idx % n2);
    if (!live[j] || !live[l]) return;
    a = spec[(long long)j * nk + k];
    b = spec[(long long)l * nk + k];
    csdm[idx * 2]     += a.x * b.x + a.y * b.y;
    csdm[idx * 2 + 1] += a.y * b.x - a.x * b.y;
}

/* csdm[k][j][l] /= cnt[j][l] where the count is positive */
__global__ void norm_kernel(double *__restrict__ csdm, const int *__restrict__ cnt,
                            int n2, int nk)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int n;

    if (idx >= (long long)nk * n2 * n2) return;
    n = cnt[idx % ((long long)n2 * n2)];
    if (n <= 0) return;
    csdm[idx * 2]     /= n;
    csdm[idx * 2 + 1] /= n;
}

/* the quadratic form q_k = Re(e^H m_k e) over the subarray at every
 * bin, for a chunk of grid points. the steering is the plane wave
 * e_a = exp(-2 pi i f_k tau_a) with tau_a = p . dx_a and dx the
 * subarray's offsets from the reference point (plane = 1), or the
 * point source with tau_a = r[g][a] / c_k (plane = 0, dist the
 * distances [g][ns]).
 *
 * a block is 256 grid points (threadIdx.x) and one tile of TILE
 * receivers on the left of the form (blockIdx.y); it walks the
 * tiles on the right and the bins KB at a time, staging each
 * KB by TILE by TILE piece of the matrix in shared memory once for
 * all 256 points, which is what keeps the matrix traffic at one
 * read per block rather than one per grid point (the first kernel
 * streamed 2.6 GB per grid point at Kilauea size and ran at the
 * memory bound, 55 s a beam, however many threads it had). the
 * tile's phasors live in registers and, when the phase is linear in
 * the bin (a plane wave, or a point source under one c), step by one
 * complex multiply per bin; a c(f) table keeps the per-bin sincos.
 * each thread writes its left tile's partial forms to qk
 * ([nta][chunk][nk]); reduce_kernel sums the tiles, weights, and
 * averages over bins. m is zero off the entering pairs, so no mask
 * is read. the launch covers the grid points g0 to ng - 1. */
#define TILE 8
#define KB   16

__global__ void reduce_kernel(const double *__restrict__ qk, const double *__restrict__ w,
                              double *__restrict__ val, int nta, int nk, int capon,
                              long long g0, long long ng)
{
    long long g = g0 + (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long nchunk = ng - g0;
    double    sum = 0.0;
    int       k, t;

    if (g >= ng) return;
    for (k = 0; k < nk; k++) {
        double q = 0.0;

        for (t = 0; t < nta; t++) q += qk[((long long)t * nchunk + (g - g0)) * nk + k];
        if (capon) sum += q > 0.0 ? w[k] / q : 0.0;
        else       sum += w[k] * q;
    }
    val[g] = sum / (double)nk;
}

__global__ void beam_kernel(const double *__restrict__ m, const double *__restrict__ w,
                            const double *__restrict__ dx, const double *__restrict__ dist,
                            const double *__restrict__ cf, double *__restrict__ qk,
                            int ns, int nk, int kmin, double df, int np, double pmax,
                            int plane, int recur, long long g0, long long ng)
{
    __shared__ double tile[KB][TILE][TILE][2];
    long long g      = g0 + (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long nchunk = ng - g0;
    int       ta     = (int)blockIdx.y * TILE;
    int       active = g < ng;
    double    px = 0.0, py = 0.0, dp = 2.0 * pmax / (double)(np - 1), c0;
    double    taua[TILE], ea0r[TILE], ea0i[TILE], sar[TILE], sai[TILE];
    double   *q = qk + ((long long)blockIdx.y * nchunk + (active ? g - g0 : 0)) * nk;
    int       k0, kk, tb, i, j, idx;

    c0 = plane ? 1.0 : cf[0];
    if (active && plane) {
        px = -pmax + (double)(g % np) * dp;
        py = -pmax + (double)(g / np) * dp;
    }
    for (i = 0; i < TILE; i++) {
        int a = ta + i;

        taua[i] = (active && a < ns) ? (plane ? px * dx[2 * a] + py * dx[2 * a + 1]
                                             : dist[g * ns + a]) : 0.0;
    }
    for (k0 = 0; k0 < nk; k0 += KB) {
        int    kb = nk - k0 < KB ? nk - k0 : KB;
        double acc[KB];

        for (kk = 0; kk < KB; kk++) acc[kk] = 0.0;
        if (recur)
            for (i = 0; i < TILE; i++) {
                double ang = -2.0 * AB_PI * df * taua[i] / c0;

                sincos(ang * (kmin + k0), &ea0i[i], &ea0r[i]);
                sincos(ang,               &sai[i],  &sar[i]);
            }
        for (tb = 0; tb < ns; tb += TILE) {
            double taub[TILE];
            double ear[TILE], eai[TILE], ebr[TILE], ebi[TILE], sbr[TILE], sbi[TILE];

            /* the piece of the matrix every thread of the block uses */
            __syncthreads();
            for (idx = (int)threadIdx.x; idx < kb * TILE * TILE; idx += (int)blockDim.x) {
                int kq = idx / (TILE * TILE), ii = (idx / TILE) % TILE, jj = idx % TILE;
                int a = ta + ii, b = tb + jj;
                const double *c = m + (((size_t)(k0 + kq) * ns + a) * ns + b) * 2;

                tile[kq][ii][jj][0] = (a < ns && b < ns) ? c[0] : 0.0;
                tile[kq][ii][jj][1] = (a < ns && b < ns) ? c[1] : 0.0;
            }
            __syncthreads();
            if (!active) continue;
            for (j = 0; j < TILE; j++) {
                int b = tb + j;

                taub[j] = b < ns ? (plane ? px * dx[2 * b] + py * dx[2 * b + 1]
                                          : dist[g * ns + b]) : 0.0;
            }
            if (recur) {
                for (i = 0; i < TILE; i++) { ear[i] = ea0r[i]; eai[i] = ea0i[i]; }
                for (j = 0; j < TILE; j++) {
                    double ang = -2.0 * AB_PI * df * taub[j] / c0;

                    sincos(ang * (kmin + k0), &ebi[j], &ebr[j]);
                    sincos(ang,               &sbi[j], &sbr[j]);
                }
            }
            for (kk = 0; kk < kb; kk++) {
                if (!recur) {
                    double f = (double)(kmin + k0 + kk) * df;

                    for (i = 0; i < TILE; i++)
                        sincos(-2.0 * AB_PI * f * taua[i] / cf[k0 + kk], &eai[i], &ear[i]);
                    for (j = 0; j < TILE; j++)
                        sincos(-2.0 * AB_PI * f * taub[j] / cf[k0 + kk], &ebi[j], &ebr[j]);
                }
                if (w[k0 + kk] != 0.0) {
                    double a2 = 0.0;

                    for (i = 0; i < TILE; i++) {
                        double qr = 0.0, qi = 0.0;

                        for (j = 0; j < TILE; j++) {
                            double cr = tile[kk][i][j][0], ci = tile[kk][i][j][1];

                            /* m_ab e_b */
                            qr += cr * ebr[j] - ci * ebi[j];
                            qi += cr * ebi[j] + ci * ebr[j];
                        }
                        /* Re conj(e_a) (m e)_a */
                        a2 += ear[i] * qr + eai[i] * qi;
                    }
                    acc[kk] += a2;
                }
                if (recur) {
                    for (i = 0; i < TILE; i++) {
                        double u = ear[i] * sar[i] - eai[i] * sai[i];

                        eai[i] = ear[i] * sai[i] + eai[i] * sar[i];
                        ear[i] = u;
                    }
                    for (j = 0; j < TILE; j++) {
                        double u = ebr[j] * sbr[j] - ebi[j] * sbi[j];

                        ebi[j] = ebr[j] * sbi[j] + ebi[j] * sbr[j];
                        ebr[j] = u;
                    }
                }
            }
        }
        if (active)
            for (kk = 0; kk < kb; kk++) q[k0 + kk] = acc[kk];
    }
}

/* the launcher's probe, src/cli/cuda_probe.cu: the visible cards */
extern "C" int gb_cuda_probe(const char **reason);

/* the probe main.c installs before it selects the device (the
 * outside review of 2026-12-01): the cards the launcher's probe
 * counts, or none when this build holds no image of the kernels
 * above that device 0 can run, which cudaFuncGetAttributes answers
 * before any output exists. device=auto then takes the cpu with
 * the core's notice, and device=cuda refuses; both name the card
 * and the architecture the build lacks. */
extern "C" int arraybeam_cuda_probe(const char **reason)
{
    static char        why[400];
    const void        *fn[] = { (const void *)band_kernel,
                                (const void *)csdm_kernel,
                                (const void *)norm_kernel,
                                (const void *)reduce_kernel,
                                (const void *)beam_kernel };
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

extern "C" int arraybeam_cuda_run(const arraybeam_plan *p, float *panel, float *peaks,
                                  float *srcmap, int64_t *nzero, int64_t *nzmap,
                                  int64_t *nfact, char *msg, size_t msgn)
{
    const int n1 = p->n1, n2 = p->n2, nk = p->nk, np = p->np;
    const int nf = n1 / 2 + 1, ng = arraybeam_ngroups(p);
    const long long npts = (long long)np * np;
    const long long nsrc = (long long)p->snx * p->sny;
    const long long nmax = npts > nsrc ? npts : nsrc;
    double             *dtr = NULL, *dcsdm = NULL, *dm = NULL, *dw = NULL;
    double             *ddx = NULL, *ddist = NULL, *dcf = NULL, *dval = NULL, *dqk = NULL;
    cufftDoubleComplex *dfull = NULL, *dspec = NULL;
    char               *dlive = NULL;
    int                *dcnt = NULL;
    double             *csdm = NULL, *m = NULL, *w = NULL, *dx = NULL;
    double             *dist = NULL, *val = NULL, *trd = NULL;
    char               *live = NULL, *mask = NULL;
    int32_t            *cnt = NULL;
    int                *sub = NULL;
    cufftHandle         plan = 0;
    int                 have_plan = 0, g, r, j, l, i, recur_src = 1, chunk = 1, rc = 0;
    size_t              nn = (size_t)n2 * (size_t)n2, nkm = (size_t)nk * nn;
    int                 n[1] = { n1 };
    int64_t             total = (int64_t)ng * (p->nref + (srcmap != NULL)), done = 0;

    *nzero = 0;
    *nzmap = 0;
    *nfact = 0;
    arraybeam_progress(p, 0.0, total);
    csdm = (double *)malloc(nkm * 2 * sizeof *csdm);
    m    = (double *)malloc(nkm * 2 * sizeof *m);
    w    = (double *)malloc((size_t)nk * sizeof *w);
    dx   = (double *)malloc((size_t)n2 * 2 * sizeof *dx);
    dist = (double *)malloc((size_t)nmax * n2 * sizeof *dist);
    val  = (double *)malloc((size_t)nmax * sizeof *val);
    trd  = (double *)malloc((size_t)n2 * n1 * sizeof *trd);
    live = (char *)malloc((size_t)n2);
    mask = (char *)malloc(nn);
    cnt  = (int32_t *)malloc(nn * sizeof *cnt);
    sub  = (int *)malloc((size_t)n2 * sizeof *sub);
    if (csdm == NULL || m == NULL || w == NULL || dx == NULL || dist == NULL ||
        val == NULL || trd == NULL || live == NULL || mask == NULL ||
        cnt == NULL || sub == NULL) {
        snprintf(msg, msgn, "out of memory");
        rc = -1;
        goto done;
    }
    CK(cudaSetDevice(0));
    CK(cudaMalloc(&dtr,   (size_t)n2 * n1 * sizeof *dtr));
    CK(cudaMalloc(&dfull, (size_t)n2 * nf * sizeof *dfull));
    CK(cudaMalloc(&dspec, (size_t)n2 * nk * sizeof *dspec));
    CK(cudaMalloc(&dlive, (size_t)n2));
    CK(cudaMalloc(&dcsdm, nkm * 2 * sizeof *dcsdm));
    CK(cudaMalloc(&dcnt,  nn * sizeof *dcnt));
    CK(cudaMalloc(&dm,    nkm * 2 * sizeof *dm));
    CK(cudaMalloc(&dw,    (size_t)nk * sizeof *dw));
    CK(cudaMalloc(&ddx,   (size_t)n2 * 2 * sizeof *ddx));
    CK(cudaMalloc(&ddist, (size_t)nmax * n2 * sizeof *ddist));
    CK(cudaMalloc(&dcf,   (size_t)nk * sizeof *dcf));
    CK(cudaMalloc(&dval,  (size_t)nmax * sizeof *dval));
    CF(cufftPlanMany(&plan, 1, n, NULL, 1, n1, NULL, 1, nf, CUFFT_D2Z, n2));
    have_plan = 1;
    if (p->cf != NULL) {
        CK(cudaMemcpy(dcf, p->cf, (size_t)nk * sizeof *dcf, cudaMemcpyHostToDevice));
        /* one c for every bin lets the point-source phasors step by
         * recurrence as the plane wave's do */
        for (i = 1; i < nk; i++)
            if (p->cf[i] != p->cf[0]) recur_src = 0;
    }

    /* the chunk of rows per launch: enough (grid point, left tile)
     * threads to fill a card, about 2^18, and the partial-form
     * scratch sized to it */
    {
        int nta_max = (n2 + TILE - 1) / TILE;
        int rowlen  = np > p->snx ? np : p->snx;

        chunk = (int)((262144 + (long long)rowlen * nta_max - 1) / ((long long)rowlen * nta_max));
        if (chunk < 1) chunk = 1;
        CK(cudaMalloc(&dqk, (size_t)chunk * rowlen * nta_max * nk * sizeof *dqk));
    }

    for (g = 0; g < ng; g++) {
        int wlo = p->stack ? 0 : g, whi = p->stack ? p->n3 : g + 1, wi;

        /* the CSDM of the group, accumulated on the card */
        CK(cudaMemset(dcsdm, 0, nkm * 2 * sizeof *dcsdm));
        memset(cnt, 0, nn * sizeof *cnt);
        for (wi = wlo; wi < whi; wi++) {
            const float *win = p->data + (int64_t)wi * n2 * n1;
            long long    tot;

            arraybeam_live(p, wi, live);
            for (j = 0; j < n2; j++)
                for (l = 0; l < n2; l++)
                    cnt[(size_t)j * n2 + l] += live[j] && live[l];
            for (tot = 0; tot < (long long)n2 * n1; tot++) trd[tot] = win[tot];
            CK(cudaMemcpy(dtr, trd, (size_t)n2 * n1 * sizeof *dtr, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dlive, live, (size_t)n2, cudaMemcpyHostToDevice));
            CF(cufftExecD2Z(plan, dtr, dfull));
            tot = (long long)n2 * nk;
            band_kernel<<<(unsigned)((tot + THREADS - 1) / THREADS), THREADS>>>(
                dfull, dlive, dspec, n2, nf, p->kmin, nk, p->whiten);
            CK(cudaGetLastError());
            tot = (long long)nk * n2 * n2;
            csdm_kernel<<<(unsigned)((tot + THREADS - 1) / THREADS), THREADS>>>(
                dspec, dlive, dcsdm, n2, nk);
            CK(cudaGetLastError());
        }
        CK(cudaMemcpy(dcnt, cnt, nn * sizeof *dcnt, cudaMemcpyHostToDevice));
        {
            long long tot = (long long)nk * n2 * n2;

            norm_kernel<<<(unsigned)((tot + THREADS - 1) / THREADS), THREADS>>>(dcsdm, dcnt, n2, nk);
            CK(cudaGetLastError());
        }
        /* the host core builds each subarray's matrix from it */
        CK(cudaMemcpy(csdm, dcsdm, nkm * 2 * sizeof *csdm, cudaMemcpyDeviceToHost));

        for (r = 0; r < p->nref; r++) {
            double  rx = p->refxy[2 * r], ry = p->refxy[2 * r + 1];
            float  *pan = panel + ((int64_t)r * ng + g) * np * np;
            float  *pk  = peaks + ((int64_t)g * p->nref + r) * ARRAYBEAM_PEAK_N;
            int       ns, nlive = 0, a;
            long long s;
            int64_t   npair = 0;

            ns = arraybeam_subarray(p, cnt, rx, ry, sub);
            if (ns < 0) { snprintf(msg, msgn, "out of memory"); rc = -1; goto done; }
            for (i = 0; i < ARRAYBEAM_PEAK_N; i++) pk[i] = 0.0f;
            pk[5] = (float)ns;
            if (ns >= p->nmin)
                npair = arraybeam_matrix(p, csdm, cnt, sub, ns, m, w, mask, &nlive);
            if (npair == -2) { snprintf(msg, msgn, "out of memory"); rc = -1; goto done; }
            if (ns < p->nmin || npair < 1) {
                memset(pan, 0, (size_t)np * np * sizeof *pan);
                if (npair == -1) (*nfact)++;
                else             (*nzero)++;
                arraybeam_progress(p, (double)++done, total);
                continue;
            }
            for (a = 0; a < ns; a++) {
                dx[2 * a]     = p->xy[2 * sub[a]]     - rx;
                dx[2 * a + 1] = p->xy[2 * sub[a] + 1] - ry;
            }
            CK(cudaMemcpy(dm, m, (size_t)nk * ns * ns * 2 * sizeof *dm, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dw, w, (size_t)nk * sizeof *dw, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ddx, dx, (size_t)ns * 2 * sizeof *ddx, cudaMemcpyHostToDevice));
            for (s = 0; s < npts; s += (long long)chunk * np) {
                long long hi = s + (long long)chunk * np < npts ? s + (long long)chunk * np : npts;
                dim3      grid((unsigned)((hi - s + THREADS - 1) / THREADS), (unsigned)((ns + TILE - 1) / TILE));

                beam_kernel<<<grid, THREADS>>>(
                    dm, dw, ddx, ddist, dcf, dqk, ns, nk, p->kmin, p->df, np,
                    p->pmax, 1, 1, s, hi);
                CK(cudaGetLastError());
                reduce_kernel<<<(unsigned)((hi - s + THREADS - 1) / THREADS), THREADS>>>(
                    dqk, dw, dval, (ns + TILE - 1) / TILE, nk, p->est == ARRAYBEAM_CAPON, s, hi);
                CK(cudaGetLastError());
                if (hi < npts) {
                    CK(cudaDeviceSynchronize());
                    arraybeam_progress(p, (double)done + (double)hi / (double)npts, total);
                }
            }
            CK(cudaMemcpy(val, dval, (size_t)npts * sizeof *val, cudaMemcpyDeviceToHost));
            for (s = 0; s < npts; s++) pan[s] = (float)val[s];
            arraybeam_peak(p, pan, pk);
            arraybeam_progress(p, (double)++done, total);
        }
        if (srcmap != NULL) {
            float    *map = srcmap + (int64_t)g * p->sny * p->snx;
            int       ns, nlive = 0, a;
            long long s;
            int64_t   npair = 0;

            ns = arraybeam_whole(p, cnt, sub);
            if (ns >= p->nmin)
                npair = arraybeam_matrix(p, csdm, cnt, sub, ns, m, w, mask, &nlive);
            if (npair == -2) { snprintf(msg, msgn, "out of memory"); rc = -1; goto done; }
            if (ns < p->nmin || npair < 1) {
                memset(map, 0, (size_t)nsrc * sizeof *map);
                if (npair == -1) (*nfact)++;
                else             (*nzmap)++;
                arraybeam_progress(p, (double)++done, total);
                continue;
            }
            for (s = 0; s < nsrc; s++) {
                double sx = p->sox + (double)(s % p->snx) * p->sdx;
                double sy = p->soy + (double)(s / p->snx) * p->sdy;

                for (a = 0; a < ns; a++)
                    dist[s * ns + a] = hypot(p->xy[2 * sub[a]] - sx, p->xy[2 * sub[a] + 1] - sy);
            }
            CK(cudaMemcpy(dm, m, (size_t)nk * ns * ns * 2 * sizeof *dm, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dw, w, (size_t)nk * sizeof *dw, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ddist, dist, (size_t)nsrc * ns * sizeof *ddist, cudaMemcpyHostToDevice));
            for (s = 0; s < nsrc; s += (long long)chunk * p->snx) {
                long long hi = s + (long long)chunk * p->snx < nsrc ? s + (long long)chunk * p->snx : nsrc;
                dim3      grid((unsigned)((hi - s + THREADS - 1) / THREADS), (unsigned)((ns + TILE - 1) / TILE));

                beam_kernel<<<grid, THREADS>>>(
                    dm, dw, ddx, ddist, dcf, dqk, ns, nk, p->kmin, p->df, np,
                    p->pmax, 0, recur_src, s, hi);
                CK(cudaGetLastError());
                reduce_kernel<<<(unsigned)((hi - s + THREADS - 1) / THREADS), THREADS>>>(
                    dqk, dw, dval, (ns + TILE - 1) / TILE, nk, p->est == ARRAYBEAM_CAPON, s, hi);
                CK(cudaGetLastError());
                if (hi < nsrc) {
                    CK(cudaDeviceSynchronize());
                    arraybeam_progress(p, (double)done + (double)hi / (double)nsrc, total);
                }
            }
            CK(cudaMemcpy(val, dval, (size_t)nsrc * sizeof *val, cudaMemcpyDeviceToHost));
            for (s = 0; s < nsrc; s++) map[s] = (float)val[s];
            arraybeam_progress(p, (double)++done, total);
        }
    }

done:
    if (have_plan) cufftDestroy(plan);
    cudaFree(dtr);
    cudaFree(dfull);
    cudaFree(dspec);
    cudaFree(dlive);
    cudaFree(dcsdm);
    cudaFree(dcnt);
    cudaFree(dm);
    cudaFree(dw);
    cudaFree(ddx);
    cudaFree(ddist);
    cudaFree(dcf);
    cudaFree(dval);
    cudaFree(dqk);
    free(csdm);
    free(m);
    free(w);
    free(dx);
    free(dist);
    free(val);
    free(trd);
    free(live);
    free(mask);
    free(cnt);
    free(sub);
    return rc;
}
