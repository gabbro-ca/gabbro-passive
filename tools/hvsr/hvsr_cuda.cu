/* the hvsr tool's cuda backend: taper products and cuFFT transforms on the device, the finish shared with the cpu.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, September 2026.
 *
 * Copyright 2026 The gabbro authors
 *
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 The gabbro authors
 * Provenance: derived from O'Connell (2026) through the maintainer's hvsr_DRHO, CC-BY-4.0, see third_party/hvsr/MANIFEST.toml
 * Algorithm:  Thomson (1982), Proc. IEEE 70(9):1055-1096; Percival
 *             and Walden (1993), sect. 7.1; Nakamura (1989), QR RTRI
 *             30(1):25-33; Allen (1978), BSSA 68(5):1521-1532;
 *             Withers and others (1998), BSSA 88(1):95-106; Konno and
 *             Ohmachi (1998), BSSA 88(1):228-241; O'Connell and Girard
 *             (2026), Seismica 5(2), doi:10.26443/seismica.v5i2.3013.
 *             Read in full, the maintainer's own programs (core audit
 *             rule 4, 2026-09-25; docs/specs/hvsr-v1.md): Mhvsr.c,
 *             Mhvsr_gpu.c and Mhvsr_env.c of hvsr_DRHO,
 *             github.com/aaronjgirard/hvsr_DRHO, with its README and
 *             the tool page beside it.
 * Attribution: the method is O'Connell, D. R. H. (2026), HVSR code for
 *             2023 Kilauea horizontal-component signal/noise assessment
 *             of a large three-component nodal array, Zenodo,
 *             doi:10.5281/zenodo.19929263, CC-BY-4.0; not fetched: it
 *             reached this port through hvsr_DRHO.
 * Modified:   stage 1 of the upstream, written anew in C and CUDA; STA/LTA rejection and a plain log-mean replace its CC-AR weighting (NOTICE).
 */
#include <cuda_runtime.h>
#include <cufft.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hvsr.h"

#define THREADS      256
#define BATCH_BYTES  (768u << 20)            /* device working set per batch */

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

/* prod[((comp * nt + it) * nw + w) * n1 + i] = x[comp][w][i] * tap[it][i]
 * for the nb receivers of the batch, receiver-major in front; x is
 * [w][comp][b][i], the order the host copies land in */
__global__ void taper_kernel(const float *__restrict__ x, const double *__restrict__ tap,
                             double *__restrict__ prod, int nb, int nw, int n1, int nt)
{
    long long idx  = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long per  = (long long)3 * nt * nw * n1;          /* per receiver */
    long long tot  = per * nb;

    if (idx >= tot) return;
    int       b    = (int)(idx / per);
    long long rem  = idx % per;
    int       comp = (int)(rem / ((long long)nt * nw * n1));
    rem            = rem % ((long long)nt * nw * n1);
    int       it   = (int)(rem / ((long long)nw * n1));
    rem            = rem % ((long long)nw * n1);
    int       w    = (int)(rem / n1);
    int       i    = (int)(rem % n1);

    double v = (double)x[(((long long)w * 3 + comp) * nb + b) * n1 + i];
    prod[idx] = v * tap[(long long)it * n1 + i];
}

/* hov[(b * nw + w) * nfreq + ic][2]: the geometric mean over tapers of
 * |h1|/|v| and |h2|/|v| at band bin ilo + ic; spec is [b][comp][it][w][nf] */
__global__ void ratio_kernel(const cufftDoubleComplex *__restrict__ spec, double *__restrict__ hov,
                             int nb, int nw, int nf, int nt, int ilo, int nfreq)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tot = (long long)nb * nw * nfreq;

    if (idx >= tot) return;
    int b  = (int)(idx / ((long long)nw * nfreq));
    int r  = (int)(idx % ((long long)nw * nfreq));
    int w  = r / nfreq;
    int ic = r % nfreq;
    int k  = ilo + ic;
    double l1 = 0.0, l2 = 0.0;

    for (int it = 0; it < nt; it++) {
        long long base = (((long long)b * 3) * nt + it) * nw + w;
        cufftDoubleComplex vz = spec[(base) * nf + k];
        cufftDoubleComplex a1 = spec[(base + (long long)nt * nw) * nf + k];
        cufftDoubleComplex a2 = spec[(base + 2LL * nt * nw) * nf + k];
        double mv = sqrt(vz.x * vz.x + vz.y * vz.y);
        double m1 = sqrt(a1.x * a1.x + a1.y * a1.y);
        double m2 = sqrt(a2.x * a2.x + a2.y * a2.y);

        if (mv < 1e-30) mv = 1e-30;
        l1 += log(m1 / mv + 1e-300);
        l2 += log(m2 / mv + 1e-300);
    }
    hov[idx * 2]     = exp(l1 / nt);
    hov[idx * 2 + 1] = exp(l2 / nt);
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
extern "C" int hvsr_cuda_probe(const char **reason)
{
    static char        why[400];
    const void        *fn[] = { (const void *)taper_kernel,
                                (const void *)ratio_kernel };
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

extern "C" int hvsr_cuda_run(const hvsr_plan *p, const double *tapers, float *out,
                             int32_t *kept, char *msg, size_t msgn)
{
    const int n1 = p->n1, n2 = p->n2, n3 = p->n3, nt = p->ntaper;
    const int nf = n1 / 2 + 1, nfreq = p->nfreq, ilo = p->ilo;
    const float *src[3] = { p->z, p->h1, p->h2 };
    float              *dx = NULL;
    double             *dtap = NULL, *dprod = NULL, *dhov = NULL;
    cufftDoubleComplex *dspec = NULL;
    double             *hhov = NULL, *hov = NULL;
    cufftHandle   plan = 0;
    int           have_plan = 0, nb, nbatch, ir, b, w, comp, i, rc = 0;
    size_t        per_in, per_prod, per_spec, per_hov, per_bytes;

    /* receivers per batch: the input, the taper products, the spectra,
     * and the ratios of one receiver, capped by BATCH_BYTES */
    per_in    = (size_t)3 * n3 * n1;
    per_prod  = (size_t)3 * nt * n3 * n1;
    per_spec  = (size_t)3 * nt * n3 * nf;
    per_hov   = (size_t)n3 * nfreq * 2;
    per_bytes = per_in * sizeof(float) + per_prod * sizeof(double)
              + per_spec * sizeof(cufftDoubleComplex) + per_hov * sizeof(double);
    nb = (int)(BATCH_BYTES / per_bytes);
    if (nb < 1) nb = 1;
    if (nb > n2) nb = n2;
    nbatch = 3 * nt * n3;                              /* transforms per receiver */

    CK(cudaSetDevice(0));
    CK(cudaMalloc(&dx,    (size_t)nb * per_in * sizeof *dx));
    CK(cudaMalloc(&dtap,  (size_t)nt * n1 * sizeof *dtap));
    CK(cudaMalloc(&dprod, (size_t)nb * per_prod * sizeof *dprod));
    CK(cudaMalloc(&dspec, (size_t)nb * per_spec * sizeof *dspec));
    CK(cudaMalloc(&dhov,  (size_t)nb * per_hov * sizeof *dhov));
    hhov = (double *)malloc((size_t)nb * per_hov * sizeof *hhov);
    hov  = (double *)malloc(per_hov * sizeof *hov);
    if (hhov == NULL || hov == NULL) {
        snprintf(msg, msgn, "out of memory");
        rc = -1;
        goto done;
    }
    CK(cudaMemcpy(dtap, tapers, (size_t)nt * n1 * sizeof *dtap, cudaMemcpyHostToDevice));
    {
        int n[1] = { n1 };
        CF(cufftPlanMany(&plan, 1, n, NULL, 1, n1, NULL, 1, nf, CUFFT_D2Z, nb * nbatch));
        have_plan = 1;
    }

    for (ir = 0; ir < n2; ir += nb) {
        int cur = (ir + nb <= n2) ? nb : n2 - ir;

        /* gather the batch's windows: the host is [w][ir][i], so the
         * batch's receivers of one window are one run of cur * n1
         * samples, copied per window per component into device
         * [w][comp][b][i]; one copy per window rather than a pitched
         * copy over the receiver axis, whose pitch n2 * n1 floats would
         * pass the device's limit past about 2 GB (the review of
         * 2026-10-10, G13) */
        for (w = 0; w < n3; w++) {
            for (comp = 0; comp < 3; comp++) {
                CK(cudaMemcpy(dx + (((size_t)w * 3 + comp) * cur) * n1,
                              src[comp] + ((size_t)w * n2 + ir) * n1,
                              (size_t)cur * n1 * sizeof(float),
                              cudaMemcpyHostToDevice));
            }
        }
        {
            long long tot = (long long)cur * per_prod;
            int grid = (int)((tot + THREADS - 1) / THREADS);

            taper_kernel<<<grid, THREADS>>>(dx, dtap, dprod, cur, n3, n1, nt);
            CK(cudaGetLastError());
        }
        if (cur == nb) {
            CF(cufftExecD2Z(plan, dprod, dspec));
        } else {
            /* the last, shorter batch gets its own plan */
            cufftHandle tail = 0;
            int n[1] = { n1 };

            CF(cufftPlanMany(&tail, 1, n, NULL, 1, n1, NULL, 1, nf, CUFFT_D2Z, cur * nbatch));
            {
                cufftResult res_ = cufftExecD2Z(tail, dprod, dspec);
                cufftDestroy(tail);
                if (res_ != CUFFT_SUCCESS) {
                    snprintf(msg, msgn, "cufft: error %d", (int)res_);
                    rc = -1;
                    goto done;
                }
            }
        }
        {
            long long tot = (long long)cur * n3 * nfreq;
            int grid = (int)((tot + THREADS - 1) / THREADS);

            ratio_kernel<<<grid, THREADS>>>(dspec, dhov, cur, n3, nf, nt, ilo, nfreq);
            CK(cudaGetLastError());
        }
        CK(cudaMemcpy(hhov, dhov, (size_t)cur * per_hov * sizeof *hhov, cudaMemcpyDeviceToHost));
        for (b = 0; b < cur; b++) {
            const double *hb = hhov + (size_t)b * per_hov;

            for (i = 0; (size_t)i < per_hov; i++) hov[i] = hb[i];
            if (hvsr_finish(p, hov, ir + b, out, kept) != 0) {
                snprintf(msg, msgn, "out of memory, finishing receiver %d",
                         ir + b);
                rc = -1;
                goto done;
            }
        }
    }

done:
    if (have_plan) cufftDestroy(plan);
    cudaFree(dx);
    cudaFree(dtap);
    cudaFree(dprod);
    cudaFree(dspec);
    cudaFree(dhov);
    free(hhov);
    free(hov);
    return rc;
}
