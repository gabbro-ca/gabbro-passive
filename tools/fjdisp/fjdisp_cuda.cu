/* the fjdisp tool's cuda backend: the operator and its gram products on the card, the solve on the host.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, November 2026.
 *
 * Copyright 2026 The gabbro authors
 *
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 The gabbro authors
 * Provenance: derived from fjdisp (Jeffrey Shragge), MIT, see third_party/fjdisp/MANIFEST.toml
 * Algorithm:  frequency-Bessel transform after Wang, Wu and Chen (2019),
 *             JGR Solid Earth 124(4):3708-3723, and Forbriger (2003),
 *             GJI 153(3):719-734; Cauchy-sparse IRLS after Sacchi and
 *             Ulrych (1995), Geophysics 60(4):1169-1177; translated from
 *             Shragge (2026), fjdisp v0.2.4, unpublished;
 *             docs/specs/fjdisp-v1.md.
 * Notice:     the translation carries fjdisp's MIT notice beside the
 *             Apache licence above, as REUSE.toml states for this
 *             directory, NOTICE records, and third_party/fjdisp/LICENSE.txt
 *             carries byte for byte:
 *             Copyright (c) 2026 Jeffrey Shragge, Center for Wave
 *             Phenomena, Colorado School of Mines.
 *             Permission is hereby granted, free of charge, to any
 *             person obtaining a copy of this software and associated
 *             documentation files (the "Software"), to deal in the
 *             Software without restriction, including without
 *             limitation the rights to use, copy, modify, merge,
 *             publish, distribute, sublicense, and/or sell copies of
 *             the Software, and to permit persons to whom the Software
 *             is furnished to do so, subject to the following
 *             conditions: The above copyright notice and this
 *             permission notice shall be included in all copies or
 *             substantial portions of the Software. THE SOFTWARE IS
 *             PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 *             OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
 *             OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 *             NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 *             COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 *             OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT
 *             OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH
 *             THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *             SOFTWARE.
 *
 * the device story (core docs/design/gpu-device-story.md): the cpu
 * backend is the reference and this one must agree with it to 1e-4
 * (anchor F8). the card builds the operator (fjdisp's k_build_L,
 * translated) and forms the products that cost N times the model
 * columns squared: the model-space gram G = Lc^H Lc with R = Lc^H d,
 * and the data-space B = L diag(p) L^H, each by a tiled kernel of
 * our own in double; fjdisp's cublas and cusolver calls are not
 * used. the operator and the products come back to the host, where
 * the shared core solves, so the cholesky, the reweighting and the
 * steering are the cpu's own code.
 */
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fjdisp.h"

#define TILE 16

typedef struct {
    int     N, nm, nc, nb, ncomp, kernel, side;
    double  vmin, dv;
    double *r, *w, *bth;        /* [N], [N], [N][nb] */
    double *L;                  /* [nm][N] complex */
    double *d;                  /* [ncomp][N] complex */
    double *G, *R;              /* [nm][nm], [ncomp][nm] complex */
    double *B;                  /* [N][N] complex, made on first need */
    double *p;                  /* [nm] */
    int    *idx;                /* [nm] */
} cuda_ctx;

#define CK(call) do {                                                  \
        cudaError_t err_ = (call);                                     \
        if (err_ != cudaSuccess) {                                     \
            snprintf(msg, msgn, "cuda: %s", cudaGetErrorString(err_)); \
            return -1;                                                 \
        }                                                              \
    } while (0)

/* L[j + N (ib nc + ic)] = K(omega r_j / c_ic) w_j B[j][ib], zero where aliased */
__global__ void build_kernel(int N, int nc, int nb, double omega, double c0, double dc,
                             int kernel, int side, double kmax,
                             const double *__restrict__ r, const double *__restrict__ w,
                             const double *__restrict__ bth, double *__restrict__ L)
{
    int    ic = blockIdx.y;
    int    j  = blockIdx.x * blockDim.x + threadIdx.x;
    double c, kr, kre = 0.0, kim = 0.0;

    if (j >= N) return;
    c = c0 + ic * dc;
    if (!(kmax > 0.0 && omega / c > kmax)) {
        kr = omega * r[j] / c;
        if (kernel == FJ_KERNEL_BESSEL) {
            kre = j0(kr);
            kim = side == FJ_SIDE_SYM ? 0.0 : -y0(kr);
        } else {
            kre = cos(kr);
            kim = side == FJ_SIDE_SYM ? 0.0 : -sin(kr);
        }
        kre *= w[j];
        kim *= w[j];
    }
    for (int ib = 0; ib < nb; ib++) {
        double b = bth[(size_t)j * nb + ib];
        size_t q = (size_t)j + (size_t)N * (size_t)(ib * nc + ic);

        L[2 * q]     = kre * b;
        L[2 * q + 1] = kim * b;
    }
}

/* C[a + nx b] = sum_j conj(X[j, ix[a]]) Y[j, iy[b]] over j < n: X and
 * Y column major with n rows, ix and iy column maps (NULL for the
 * identity). lower set: only tiles that touch a >= b are formed. */
__global__ void gram_cols(int n, int nx, int ny, const double *__restrict__ X,
                          const int *__restrict__ ix, const double *__restrict__ Y,
                          const int *__restrict__ iy, int lower, double *__restrict__ C)
{
    __shared__ double xs[TILE][TILE][2], ys[TILE][TILE][2];
    int    tx = threadIdx.x, ty = threadIdx.y;
    int    a0 = blockIdx.x * TILE, b0 = blockIdx.y * TILE;
    int    a = a0 + tx, b = b0 + ty;
    double sr = 0.0, si = 0.0;

    if (lower && a0 + TILE - 1 < b0) return;
    for (int j0 = 0; j0 < n; j0 += TILE) {
        /* tx walks the rows on the load, so the reads are coalesced */
        int    jl = j0 + tx, ca = a0 + ty, cb = b0 + ty;
        size_t qx, qy;

        if (jl < n && ca < nx) {
            qx = (size_t)jl + (size_t)n * (size_t)(ix ? ix[ca] : ca);
            xs[tx][ty][0] = X[2 * qx];
            xs[tx][ty][1] = X[2 * qx + 1];
        } else {
            xs[tx][ty][0] = 0.0;
            xs[tx][ty][1] = 0.0;
        }
        if (jl < n && cb < ny) {
            qy = (size_t)jl + (size_t)n * (size_t)(iy ? iy[cb] : cb);
            ys[tx][ty][0] = Y[2 * qy];
            ys[tx][ty][1] = Y[2 * qy + 1];
        } else {
            ys[tx][ty][0] = 0.0;
            ys[tx][ty][1] = 0.0;
        }
        __syncthreads();
        for (int jj = 0; jj < TILE; jj++) {
            double xr = xs[jj][tx][0], xi = xs[jj][tx][1];
            double yr = ys[jj][ty][0], yi = ys[jj][ty][1];

            sr += xr * yr + xi * yi;
            si += xr * yi - xi * yr;
        }
        __syncthreads();
    }
    if (a < nx && b < ny && (!lower || a >= b)) {
        size_t q = (size_t)a + (size_t)nx * (size_t)b;

        C[2 * q]     = sr;
        C[2 * q + 1] = si;
    }
}

/* B[a + n b] = sum_k X[a, k] p_k conj(X[b, k]) over k < nm, a >= b: X
 * column major with n rows */
__global__ void gram_rows(int n, int nm, const double *__restrict__ X,
                          const double *__restrict__ p, double *__restrict__ B)
{
    __shared__ double as[TILE][TILE][2], bs[TILE][TILE][2], ps[TILE];
    int    tx = threadIdx.x, ty = threadIdx.y;
    int    a0 = blockIdx.x * TILE, b0 = blockIdx.y * TILE;
    int    a = a0 + tx, b = b0 + ty;
    double sr = 0.0, si = 0.0;

    if (a0 + TILE - 1 < b0) return;
    for (int k0 = 0; k0 < nm; k0 += TILE) {
        int k = k0 + ty;

        /* tx walks the rows on the load, so the reads are coalesced */
        if (k < nm && a0 + tx < n) {
            size_t q = (size_t)(a0 + tx) + (size_t)n * (size_t)k;

            as[ty][tx][0] = X[2 * q];
            as[ty][tx][1] = X[2 * q + 1];
        } else {
            as[ty][tx][0] = 0.0;
            as[ty][tx][1] = 0.0;
        }
        if (k < nm && b0 + tx < n) {
            size_t q = (size_t)(b0 + tx) + (size_t)n * (size_t)k;

            bs[ty][tx][0] = X[2 * q];
            bs[ty][tx][1] = X[2 * q + 1];
        } else {
            bs[ty][tx][0] = 0.0;
            bs[ty][tx][1] = 0.0;
        }
        if (ty == 0) ps[tx] = (k0 + tx < nm) ? p[k0 + tx] : 0.0;
        __syncthreads();
        for (int kk = 0; kk < TILE; kk++) {
            double ar = as[kk][tx][0], ai = as[kk][tx][1];
            double br = bs[kk][ty][0], bi = -bs[kk][ty][1];   /* conj */
            double pk = ps[kk];

            sr += pk * (ar * br - ai * bi);
            si += pk * (ar * bi + ai * br);
        }
        __syncthreads();
    }
    if (a < n && b < n && a >= b) {
        size_t q = (size_t)a + (size_t)n * (size_t)b;

        B[2 * q]     = sr;
        B[2 * q + 1] = si;
    }
}

static int cu_build(void *ctx, int th, double omega, double kmax, double *L,
                    char *msg, size_t msgn)
{
    cuda_ctx *c = (cuda_ctx *)ctx;
    dim3      grid((unsigned)((c->N + 255) / 256), (unsigned)c->nc);

    (void)th;
    build_kernel<<<grid, 256>>>(c->N, c->nc, c->nb, omega, c->vmin, c->dv, c->kernel,
                                c->side, kmax, c->r, c->w, c->bth, c->L);
    CK(cudaGetLastError());
    CK(cudaMemcpy(L, c->L, 2 * (size_t)c->N * (size_t)c->nm * sizeof(double),
                  cudaMemcpyDeviceToHost));
    return 0;
}

static int cu_gram(void *ctx, int th, const double *L, int nlive, const int *idx,
                   const double *d, int ncomp, double *G, double *R,
                   char *msg, size_t msgn)
{
    cuda_ctx *c = (cuda_ctx *)ctx;
    dim3      blk(TILE, TILE);
    dim3      gg((unsigned)((nlive + TILE - 1) / TILE), (unsigned)((nlive + TILE - 1) / TILE));
    dim3      gr((unsigned)((nlive + TILE - 1) / TILE), (unsigned)((ncomp + TILE - 1) / TILE));

    (void)th; (void)L;
    CK(cudaMemcpy(c->idx, idx, (size_t)nlive * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c->d, d, 2 * (size_t)c->N * (size_t)ncomp * sizeof(double),
                  cudaMemcpyHostToDevice));
    gram_cols<<<gg, blk>>>(c->N, nlive, nlive, c->L, c->idx, c->L, c->idx, 1, c->G);
    CK(cudaGetLastError());
    gram_cols<<<gr, blk>>>(c->N, nlive, ncomp, c->L, c->idx, c->d, NULL, 0, c->R);
    CK(cudaGetLastError());
    CK(cudaMemcpy(G, c->G, 2 * (size_t)nlive * (size_t)nlive * sizeof(double),
                  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(R, c->R, 2 * (size_t)nlive * (size_t)ncomp * sizeof(double),
                  cudaMemcpyDeviceToHost));
    return 0;
}

static int cu_bgram(void *ctx, int th, const double *L, const double *p, double *B,
                    char *msg, size_t msgn)
{
    cuda_ctx *c = (cuda_ctx *)ctx;
    dim3      blk(TILE, TILE);
    dim3      gb((unsigned)((c->N + TILE - 1) / TILE), (unsigned)((c->N + TILE - 1) / TILE));

    (void)th; (void)L;
    if (c->B == NULL)
        CK(cudaMalloc((void **)&c->B, 2 * (size_t)c->N * (size_t)c->N * sizeof(double)));
    CK(cudaMemcpy(c->p, p, (size_t)c->nm * sizeof(double), cudaMemcpyHostToDevice));
    gram_rows<<<gb, blk>>>(c->N, c->nm, c->L, c->p, c->B);
    CK(cudaGetLastError());
    CK(cudaMemcpy(B, c->B, 2 * (size_t)c->N * (size_t)c->N * sizeof(double),
                  cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" void fjdisp_cuda_close(void *ctx)
{
    cuda_ctx *c = (cuda_ctx *)ctx;

    if (c == NULL) return;
    cudaFree(c->r); cudaFree(c->w); cudaFree(c->bth); cudaFree(c->L); cudaFree(c->d);
    cudaFree(c->G); cudaFree(c->R); cudaFree(c->B); cudaFree(c->p); cudaFree(c->idx);
    free(c);
}

extern "C" void *fjdisp_cuda_open(const fjdisp_plan *p, const fjdisp_geom *g,
                                  char *msg, size_t msgn)
{
    cuda_ctx   *c = (cuda_ctx *)calloc(1, sizeof(cuda_ctx));
    size_t      N, nm, nc, freeb = 0, total = 0, need;
    cudaError_t err;

    if (c == NULL) { snprintf(msg, msgn, "out of memory"); return NULL; }
    c->N = g->N; c->nb = g->nb; c->nc = p->nc; c->nm = g->nb * p->nc; c->ncomp = p->ncomp;
    c->kernel = p->kernel; c->side = p->side; c->vmin = p->vmin; c->dv = p->dv;
    N = (size_t)c->N; nm = (size_t)c->nm; nc = (size_t)c->ncomp;
    need = (2 * N * nm + 2 * N * nc + 2 * nm * nm + 2 * nm * nc + nm + 2 * N + N * (size_t)c->nb) *
           sizeof(double) + nm * sizeof(int);
    if (cudaMemGetInfo(&freeb, &total) == cudaSuccess && need > freeb) {
        snprintf(msg, msgn, "the card has %.2f GB free and one master needs %.2f GB "
                 "(the operator and its gram matrix); narrow the velocity grid or "
                 "run device=cpu", (double)freeb / 1073741824.0, (double)need / 1073741824.0);
        free(c);
        return NULL;
    }
    err = cudaMalloc((void **)&c->r, N * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc((void **)&c->w, N * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc((void **)&c->bth, N * (size_t)c->nb * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc((void **)&c->L, 2 * N * nm * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc((void **)&c->d, 2 * N * nc * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc((void **)&c->G, 2 * nm * nm * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc((void **)&c->R, 2 * nm * nc * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc((void **)&c->p, nm * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc((void **)&c->idx, nm * sizeof(int));
    if (err == cudaSuccess) err = cudaMemcpy(c->r, g->r, N * sizeof(double), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(c->w, g->w, N * sizeof(double), cudaMemcpyHostToDevice);
    if (err == cudaSuccess)
        err = cudaMemcpy(c->bth, g->bth, N * (size_t)c->nb * sizeof(double), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        snprintf(msg, msgn, "cuda: %s", cudaGetErrorString(err));
        fjdisp_cuda_close(c);
        return NULL;
    }
    return c;
}

extern "C" void fjdisp_cuda_ops(fjdisp_ops *ops, void *ctx)
{
    ops->ctx      = ctx;
    ops->parallel = 0;
    ops->build    = cu_build;
    ops->gram     = cu_gram;
    ops->bgram    = cu_bgram;
}
