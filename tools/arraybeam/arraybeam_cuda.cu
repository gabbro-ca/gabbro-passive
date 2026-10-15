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
 * CSDM accumulation, and the steering sums over the grid; the
 * subarrays, the pair masks, capon's inverse and the peaks are the
 * shared host core of arraybeam_cpu.c. everything is double.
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

/* one grid point per thread: the quadratic form q_k = Re(e^H m_k e)
 * over the subarray at every bin, w_k q_k (bartlett) or w_k / q_k
 * (capon) averaged over bins, into val[g]. the steering is the
 * plane wave e_a = exp(-2 pi i f_k tau_a) with tau_a = p . dx_a and
 * dx the subarray's offsets from the reference point (plane = 1), or
 * the point source with tau_a = r[g][a] / c_k (plane = 0, dist the
 * distances [g][ns]). the phasors step by recurrence over the bins
 * under the plane wave and are evaluated directly under c(f). */
__global__ void beam_kernel(const double *__restrict__ m, const double *__restrict__ w,
                            const char *__restrict__ mask, const double *__restrict__ dx,
                            const double *__restrict__ dist, const double *__restrict__ cf,
                            double *__restrict__ val, int ns, int nk, int kmin,
                            double df, int np, double pmax, int plane, int capon,
                            long long ng)
{
    long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    double    px = 0.0, py = 0.0, dp = 2.0 * pmax / (double)(np - 1), sum = 0.0;
    int       k, a, b;

    if (g >= ng) return;
    if (plane) {
        px = -pmax + (double)(g % np) * dp;
        py = -pmax + (double)(g / np) * dp;
    }
    for (k = 0; k < nk; k++) {
        const double *mk = m + (size_t)k * ns * ns * 2;
        double        f  = (double)(kmin + k) * df, q = 0.0;

        if (!(w[k] != 0.0)) continue;
        for (a = 0; a < ns; a++) {
            double ta  = plane ? px * dx[2 * a] + py * dx[2 * a + 1]
                               : dist[g * ns + a] / cf[k];
            double ear, eai, qr = 0.0, qi = 0.0;

            sincos(-2.0 * AB_PI * f * ta, &eai, &ear);
            for (b = 0; b < ns; b++) {
                const double *c = mk + ((size_t)a * ns + b) * 2;
                double tb, ebr, ebi;

                if (!mask[a * ns + b]) continue;
                tb = plane ? px * dx[2 * b] + py * dx[2 * b + 1]
                           : dist[g * ns + b] / cf[k];
                sincos(-2.0 * AB_PI * f * tb, &ebi, &ebr);
                /* m_ab e_b */
                qr += c[0] * ebr - c[1] * ebi;
                qi += c[0] * ebi + c[1] * ebr;
            }
            /* Re conj(e_a) (m e)_a */
            q += ear * qr + eai * qi;
        }
        if (capon) sum += q > 0.0 ? w[k] / q : 0.0;
        else       sum += w[k] * q;
    }
    val[g] = sum / (double)nk;
}

extern "C" int arraybeam_cuda_run(const arraybeam_plan *p, float *panel, float *peaks,
                                  float *srcmap, int64_t *nzero, char *msg, size_t msgn)
{
    const int n1 = p->n1, n2 = p->n2, nk = p->nk, np = p->np;
    const int nf = n1 / 2 + 1, ng = arraybeam_ngroups(p);
    const long long npts = (long long)np * np;
    const long long nsrc = (long long)p->snx * p->sny;
    const long long nmax = npts > nsrc ? npts : nsrc;
    double             *dtr = NULL, *dcsdm = NULL, *dm = NULL, *dw = NULL;
    double             *ddx = NULL, *ddist = NULL, *dcf = NULL, *dval = NULL;
    cufftDoubleComplex *dfull = NULL, *dspec = NULL;
    char               *dlive = NULL, *dmask = NULL;
    int                *dcnt = NULL;
    double             *csdm = NULL, *m = NULL, *w = NULL, *dx = NULL;
    double             *dist = NULL, *val = NULL, *trd = NULL;
    char               *live = NULL, *mask = NULL;
    int32_t            *cnt = NULL;
    int                *sub = NULL;
    cufftHandle         plan = 0;
    int                 have_plan = 0, g, r, j, l, i, rc = 0;
    size_t              nn = (size_t)n2 * (size_t)n2, nkm = (size_t)nk * nn;
    int                 n[1] = { n1 };

    *nzero = 0;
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
    CK(cudaMalloc(&dmask, nn));
    CK(cudaMalloc(&ddx,   (size_t)n2 * 2 * sizeof *ddx));
    CK(cudaMalloc(&ddist, (size_t)nmax * n2 * sizeof *ddist));
    CK(cudaMalloc(&dcf,   (size_t)nk * sizeof *dcf));
    CK(cudaMalloc(&dval,  (size_t)nmax * sizeof *dval));
    CF(cufftPlanMany(&plan, 1, n, NULL, 1, n1, NULL, 1, nf, CUFFT_D2Z, n2));
    have_plan = 1;
    if (p->cf != NULL)
        CK(cudaMemcpy(dcf, p->cf, (size_t)nk * sizeof *dcf, cudaMemcpyHostToDevice));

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
                (*nzero)++;
                continue;
            }
            for (a = 0; a < ns; a++) {
                dx[2 * a]     = p->xy[2 * sub[a]]     - rx;
                dx[2 * a + 1] = p->xy[2 * sub[a] + 1] - ry;
            }
            CK(cudaMemcpy(dm, m, (size_t)nk * ns * ns * 2 * sizeof *dm, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dw, w, (size_t)nk * sizeof *dw, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dmask, mask, (size_t)ns * ns, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ddx, dx, (size_t)ns * 2 * sizeof *ddx, cudaMemcpyHostToDevice));
            beam_kernel<<<(unsigned)((npts + THREADS - 1) / THREADS), THREADS>>>(
                dm, dw, dmask, ddx, ddist, dcf, dval, ns, nk, p->kmin, p->df, np,
                p->pmax, 1, p->est == ARRAYBEAM_CAPON, npts);
            CK(cudaGetLastError());
            CK(cudaMemcpy(val, dval, (size_t)npts * sizeof *val, cudaMemcpyDeviceToHost));
            for (s = 0; s < npts; s++) pan[s] = (float)val[s];
            arraybeam_peak(p, pan, pk);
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
            CK(cudaMemcpy(dmask, mask, (size_t)ns * ns, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ddist, dist, (size_t)nsrc * ns * sizeof *ddist, cudaMemcpyHostToDevice));
            beam_kernel<<<(unsigned)((nsrc + THREADS - 1) / THREADS), THREADS>>>(
                dm, dw, dmask, ddx, ddist, dcf, dval, ns, nk, p->kmin, p->df, np,
                p->pmax, 0, p->est == ARRAYBEAM_CAPON, nsrc);
            CK(cudaGetLastError());
            CK(cudaMemcpy(val, dval, (size_t)nsrc * sizeof *val, cudaMemcpyDeviceToHost));
            for (s = 0; s < nsrc; s++) map[s] = (float)val[s];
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
    cudaFree(dmask);
    cudaFree(ddx);
    cudaFree(ddist);
    cudaFree(dcf);
    cudaFree(dval);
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
