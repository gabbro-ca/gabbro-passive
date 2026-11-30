/* the fjdisp tool's shared core: geometry, limits, spectra, the damped and Cauchy-sparse solves, steering.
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
 */
/* what changed in translation (docs/specs/fjdisp-v1.md sect. 5): the
 * blas and lapack calls (zherk, zgemm, zpotrf, zpotrs, zheev) are
 * replaced by the textbook loops below, with the steering's largest
 * eigenvalue taken by jacobi rotations of the real form of the
 * hermitian matrix; the lag transform is the core's pocketfft in
 * double; errors are returned, never exited on; the principal
 * polarization vector is not carried. the operator, the weights, the
 * iteration order, the stopping rule, the limits and the
 * normalisations are fjdisp's.
 */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "pocketfft/pocketfft.h"
#include "fjdisp.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* re and im of complex element i of an interleaved array */
#define RE(a, i) ((a)[2 * (size_t)(i)])
#define IM(a, i) ((a)[2 * (size_t)(i) + 1])

static void say(char *msg, size_t msgn, const char *what)
{
    snprintf(msg, msgn, "%s", what);
}

/* ---- geometry ----------------------------------------------------------- */

void fjdisp_geom_free(fjdisp_geom *g)
{
    if (g == NULL) return;
    free(g->idx);
    free(g->grp);
    free(g->nmerge);
    free(g->r);
    free(g->az);
    free(g->w);
    free(g->sec);
    free(g->bth);
    free(g->fold);
    free(g);
}

/* the basis at azimuth a (radians) into b[nb] */
static void basis_at(const fjdisp_plan *p, int nb, double a, double *b)
{
    int ib, h, s;

    switch (p->azim) {
    case FJ_AZIM_NONE:
        b[0] = 1.0;
        break;
    case FJ_AZIM_SECTOR:
        for (ib = 0; ib < nb; ib++) b[ib] = 0.0;
        s = (int)floor(a / p->span * p->ntheta);
        if (s >= p->ntheta) s = p->ntheta - 1;
        if (s < 0) s = 0;
        b[s] = 1.0;
        break;
    default:
        ib = 0;
        b[ib++] = 1.0;
        for (h = 1; h <= p->nharm; h++) {
            b[ib++] = cos(2.0 * h * a);
            b[ib++] = sin(2.0 * h * a);
        }
        if (p->odd) { b[ib++] = cos(a); b[ib++] = sin(a); }
        break;
    }
}

fjdisp_geom *fjdisp_geom_new(const fjdisp_plan *p, const double *recs,
                             int imaster, const float *wts,
                             char *msg, size_t msgn)
{
    fjdisp_geom *g;
    int          nr = p->nr, i, j, n, *keep = NULL, *row = NULL;
    double       dx, dy, r, d, dmin, dmax;

    if (imaster < 0 || imaster >= nr) {
        snprintf(msg, msgn, "the master's receiver index %d is outside 0 to %d",
                 imaster, nr - 1);
        return NULL;
    }
    g = calloc(1, sizeof *g);
    keep = malloc((size_t)nr * sizeof *keep);
    row  = malloc((size_t)nr * sizeof *row);
    if (g == NULL || keep == NULL || row == NULL) goto oom;
    g->nr = nr;
    g->xm = recs[2 * imaster];
    g->ym = recs[2 * imaster + 1];
    for (i = 0; i < nr; i++) { keep[i] = 0; row[i] = -1; }

    /* by distance from the master */
    for (i = 0; i < nr; i++) {
        r = hypot(recs[2 * i] - g->xm, recs[2 * i + 1] - g->ym);
        if (r < p->rmin) continue;
        if (p->rmax > 0.0 && r > p->rmax) continue;
        keep[i] = 1;
    }
    /* rows: a receiver within dtol of an earlier kept one joins its row */
    n = 0;
    for (i = 0; i < nr; i++) {
        if (!keep[i]) continue;
        if (p->dedup) {
            for (j = 0; j < i; j++) {
                if (!keep[j] || row[j] < 0) continue;
                d = hypot(recs[2 * i] - recs[2 * j], recs[2 * i + 1] - recs[2 * j + 1]);
                if (d <= p->dtol) { row[i] = row[j]; break; }
            }
            if (row[i] >= 0) continue;
        }
        row[i] = n++;
    }
    g->N = n;
    if (n < 4) {
        snprintf(msg, msgn, "only %d receivers are usable for the master at "
                 "receiver %d (rmin=, rmax= and the merging of coincident "
                 "receivers leave fewer than 4)", n, imaster);
        free(keep); free(row); fjdisp_geom_free(g);
        return NULL;
    }
    g->idx    = malloc((size_t)n * sizeof *g->idx);
    g->nmerge = malloc((size_t)n * sizeof *g->nmerge);
    g->grp    = malloc((size_t)nr * sizeof *g->grp);
    g->r      = malloc((size_t)n * sizeof *g->r);
    g->az     = malloc((size_t)n * sizeof *g->az);
    g->w      = malloc((size_t)n * sizeof *g->w);
    if (!g->idx || !g->nmerge || !g->grp || !g->r || !g->az || !g->w) goto oom;
    for (j = 0; j < n; j++) { g->idx[j] = -1; g->nmerge[j] = 0; }
    for (i = 0; i < nr; i++) {
        g->grp[i] = row[i];
        if (row[i] < 0) continue;
        if (g->idx[row[i]] < 0) g->idx[row[i]] = i;
        g->nmerge[row[i]]++;
    }
    for (j = 0; j < n; j++) {
        i  = g->idx[j];
        dx = recs[2 * i] - g->xm;
        dy = recs[2 * i + 1] - g->ym;
        g->r[j]  = hypot(dx, dy);
        g->az[j] = atan2(dx, dy);                  /* clockwise from north */
        if (g->az[j] < 0.0) g->az[j] += 2.0 * M_PI;
        if (p->azfold) g->az[j] = fmod(g->az[j], M_PI);
        g->w[j] = 1.0;
    }
    /* the data weights, averaged over merged receivers */
    if (wts != NULL) {
        for (j = 0; j < n; j++) g->w[j] = 0.0;
        for (i = 0; i < nr; i++)
            if (g->grp[i] >= 0) g->w[g->grp[i]] += wts[i];
        for (j = 0; j < n; j++) g->w[j] /= g->nmerge[j];
    }
    /* aperture and smallest spacing over the rows */
    dmin = DBL_MAX; dmax = 0.0;
    for (i = 0; i < n; i++)
        for (j = i + 1; j < n; j++) {
            d = hypot(recs[2 * g->idx[i]] - recs[2 * g->idx[j]],
                      recs[2 * g->idx[i] + 1] - recs[2 * g->idx[j] + 1]);
            if (d < dmin) dmin = d;
            if (d > dmax) dmax = d;
        }
    g->dmin     = dmin;
    g->aperture = dmax;

    /* the azimuth basis, and the sector of each row on the output grid */
    switch (p->azim) {
    case FJ_AZIM_NONE:   g->nb = 1; break;
    case FJ_AZIM_SECTOR: g->nb = p->ntheta; break;
    default:             g->nb = 1 + 2 * p->nharm + (p->odd ? 2 : 0); break;
    }
    g->sec  = malloc((size_t)n * sizeof *g->sec);
    g->bth  = malloc((size_t)n * (size_t)g->nb * sizeof *g->bth);
    g->fold = calloc((size_t)p->ntheta, sizeof *g->fold);
    if (!g->sec || !g->bth || !g->fold) goto oom;
    for (j = 0; j < n; j++) {
        int s = (int)floor(g->az[j] / p->span * p->ntheta);

        if (s >= p->ntheta) s = p->ntheta - 1;
        if (s < 0) s = 0;
        g->sec[j] = s;
        g->fold[s]++;
        basis_at(p, g->nb, g->az[j], g->bth + (size_t)j * (size_t)g->nb);
    }
    free(keep);
    free(row);
    return g;
oom:
    free(keep);
    free(row);
    fjdisp_geom_free(g);
    say(msg, msgn, "out of memory");
    return NULL;
}

/* ---- the alias and aperture limits -------------------------------------- */

int fjdisp_alias_map(const fjdisp_plan *p, const fjdisp_geom *g,
                     const double *recs, double *kmax_az,
                     char *msg, size_t msgn)
{
    int     N = g->N, ngrid, j, iy, iaz, nl = 0, i;
    double  dk, kg, kmin_main, gx[FJ_MAXLOBE], gy[FJ_MAXLOBE];
    double *s, *xs, *ys;

    if (g->dmin <= 0.0) {
        say(msg, msgn, "coincident receivers (the smallest spacing is 0); "
                       "keep dedup=y or raise dtol=");
        return -1;
    }
    /* a grid that resolves the main lobe (2 pi over the aperture) and
     * reaches past the first grating lobes (about 2 pi over dmin) */
    dk = 2.0 * M_PI / (4.0 * g->aperture);
    kg = 1.3 * 2.0 * M_PI / g->dmin;
    ngrid = 2 * (int)ceil(kg / dk) + 1;
    if (ngrid > 1201) { ngrid = 1201; dk = 2.0 * kg / (ngrid - 1); }
    s  = malloc((size_t)ngrid * (size_t)ngrid * sizeof *s);
    xs = malloc((size_t)N * sizeof *xs);
    ys = malloc((size_t)N * sizeof *ys);
    if (s == NULL || xs == NULL || ys == NULL) {
        free(s); free(xs); free(ys);
        say(msg, msgn, "out of memory");
        return -1;
    }
    for (j = 0; j < N; j++) {
        xs[j] = recs[2 * g->idx[j]] - g->xm;
        ys[j] = recs[2 * g->idx[j] + 1] - g->ym;
    }
    /* the sampling function |sum_j exp(i k . x_j)| / N on the grid */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (iy = 0; iy < ngrid; iy++) {
        double ky = -kg + iy * dk;
        int    ix, jj;

        for (ix = 0; ix < ngrid; ix++) {
            double kx = -kg + ix * dk, re = 0.0, im = 0.0;

            for (jj = 0; jj < N; jj++) {
                double ph = kx * xs[jj] + ky * ys[jj];

                re += cos(ph);
                im += sin(ph);
            }
            s[(size_t)ix + (size_t)ngrid * (size_t)iy] = hypot(re, im) / N;
        }
    }
    /* the lobes: local maxima above lobe_frac, outside the main lobe */
    kmin_main = 6.0 * 2.0 * M_PI / g->aperture;
    for (iy = 1; iy < ngrid - 1; iy++) {
        double ky = -kg + iy * dk;
        int    ix;

        for (ix = 1; ix < ngrid - 1; ix++) {
            double  kx = -kg + ix * dk, v;
            size_t  c  = (size_t)ix + (size_t)ngrid * (size_t)iy, w = (size_t)ngrid;

            if (hypot(kx, ky) < kmin_main) continue;
            v = s[c];
            if (v < p->lobe_frac) continue;
            if (v < s[c - 1] || v < s[c + 1] || v < s[c - w] || v < s[c + w] ||
                v < s[c - 1 - w] || v < s[c + 1 + w] ||
                v < s[c - 1 + w] || v < s[c + 1 - w])
                continue;
            if (nl < FJ_MAXLOBE) { gx[nl] = kx; gy[nl] = ky; }
            nl++;
        }
    }
    if (nl > FJ_MAXLOBE) nl = FJ_MAXLOBE;
    /* along azimuth a, k is alias-free while k < min |G|^2 / (2 G . a)
     * over the lobes with G . a > 0; without a lobe, pi over dmin */
    for (iaz = 0; iaz < p->naz; iaz++) {
        double a = 2.0 * M_PI * iaz / p->naz, ux = sin(a), uy = cos(a), best = DBL_MAX;

        for (i = 0; i < nl; i++) {
            double dot = gx[i] * ux + gy[i] * uy, kk;

            if (dot <= 0.0) continue;
            kk = (gx[i] * gx[i] + gy[i] * gy[i]) / (2.0 * dot);
            if (kk < best) best = kk;
        }
        if (best == DBL_MAX) best = M_PI / g->dmin;
        kmax_az[iaz] = best;
    }
    free(s);
    free(xs);
    free(ys);
    return nl;
}

int fjdisp_aperture_map(const fjdisp_plan *p, const fjdisp_geom *g,
                        const double *recs, double *kap_az)
{
    int     N = g->N, j, iaz, nk = 40 * 16;
    double  dk;
    double *xs = malloc((size_t)N * sizeof *xs), *ys = malloc((size_t)N * sizeof *ys);

    if (xs == NULL || ys == NULL) { free(xs); free(ys); return -1; }
    for (j = 0; j < N; j++) {
        xs[j] = recs[2 * g->idx[j]] - g->xm;
        ys[j] = recs[2 * g->idx[j] + 1] - g->ym;
    }
    /* 40 samples per main-lobe width, out to 16 widths */
    dk = 2.0 * M_PI / (40.0 * g->aperture);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (iaz = 0; iaz < p->naz; iaz++) {
        int    ik, jj, found = 0;
        double a = 2.0 * M_PI * iaz / p->naz, ux = sin(a), uy = cos(a);
        double sp = 1.0, s, kk = 0.0, re, im;

        for (ik = 1; ik <= nk; ik++) {
            kk = ik * dk;
            re = 0.0; im = 0.0;
            for (jj = 0; jj < N; jj++) {
                double ph = kk * (ux * xs[jj] + uy * ys[jj]);

                re += cos(ph);
                im += sin(ph);
            }
            s = hypot(re, im) / N;
            if (s < 0.5) {          /* the crossing, linearly interpolated */
                kap_az[iaz] = kk - dk * (0.5 - s) / (sp - s);
                found = 1;
                break;
            }
            sp = s;
        }
        if (!found) kap_az[iaz] = kk;
    }
    free(xs);
    free(ys);
    return 0;
}

/* ---- the spectra -------------------------------------------------------- */

/* one lag trace onto a circular buffer of nfft, lag 0 at sample 0 and
 * negative lags at the end, per side=, with a cosine taper at the far
 * end of the lag window. float, as the buffer fjdisp transforms. */
static int lag_to_circ(const fjdisp_plan *p, const float *trace, float *x)
{
    int    n, i0, npos, nneg, half = p->nfft / 2;
    double t, cp, cn, w, tmax;

    for (n = 0; n < p->nfft; n++) x[n] = 0.0f;
    i0 = (int)floor(-p->o1 / p->d1 + 0.5);         /* the index of lag 0 */
    if (i0 < 0) i0 = 0;
    if (i0 >= p->nt) return -1;
    npos = p->nt - i0;
    nneg = i0 + 1;
    if (npos > half) npos = half;
    if (nneg > half) nneg = half;
    tmax = (npos - 1) * p->d1;
    for (n = 0; n < half; n++) {
        t  = n * p->d1;
        cp = (n < npos) ? trace[i0 + n] : 0.0;
        cn = (n < nneg) ? trace[i0 - n] : 0.0;
        w  = 1.0;
        if (p->taper > 0.0 && t > tmax - p->taper)
            w = 0.5 * (1.0 + cos(M_PI * (t - (tmax - p->taper)) / p->taper));
        if (t > tmax) w = 0.0;
        switch (p->side) {
        case FJ_SIDE_SYM:
            /* both lags: the even part gives the real spectrum, the odd
             * part the imaginary one (quadrature components), both kept */
            x[n] = (float)(cp * w);
            if (n > 0) x[p->nfft - n] = (float)(cn * w);
            break;
        case FJ_SIDE_CAUSAL:
            x[n] = (float)(cp * w);
            if (n == 0) x[0] = (float)(0.5 * cp);
            break;
        default:
            x[n] = (float)(cn * w);
            if (n == 0) x[0] = (float)(0.5 * cn);
            break;
        }
    }
    return 0;
}

int fjdisp_spectra(const fjdisp_plan *p, const fjdisp_geom *g,
                   const float *slabs, double *D, char *msg, size_t msgn)
{
    int        N = g->N, nr = p->nr, nt = p->nt, icomp, j, i, k, ifr, rc = 0;
    float     *trace = malloc((size_t)nt * sizeof *trace);
    float     *x     = malloc((size_t)p->nfft * sizeof *x);
    double    *hc    = malloc((size_t)p->nfft * sizeof *hc);
    rfft_plan  plan  = make_rfft_plan((size_t)p->nfft);

    if (trace == NULL || x == NULL || hc == NULL || plan == NULL) {
        say(msg, msgn, "out of memory");
        rc = -1;
        goto out;
    }
    for (icomp = 0; icomp < p->ncomp; icomp++) {
        const float *slab = slabs + (size_t)icomp * (size_t)nr * (size_t)nt;

        for (j = 0; j < N; j++) {
            int cnt = 0;

            /* merged receivers averaged, in float as fjdisp does */
            for (k = 0; k < nt; k++) trace[k] = 0.0f;
            for (i = 0; i < nr; i++) {
                if (g->grp[i] != j) continue;
                for (k = 0; k < nt; k++) trace[k] += slab[(size_t)i * (size_t)nt + (size_t)k];
                cnt++;
            }
            if (cnt > 1) for (k = 0; k < nt; k++) trace[k] /= (float)cnt;
            if (lag_to_circ(p, trace, x) != 0) {
                say(msg, msgn, "the lag axis holds no lag at or after zero");
                rc = -1;
                goto out;
            }
            for (k = 0; k < p->nfft; k++) hc[k] = x[k];
            if (rfft_forward(plan, hc, 1.0) != 0) {
                say(msg, msgn, "out of memory in the transform");
                rc = -1;
                goto out;
            }
            /* halfcomplex: bin b > 0 below nyquist is (hc[2b-1], hc[2b]),
             * nyquist hc[nfft-1] alone; the forward sign is exp(-i w t) */
            for (ifr = 0; ifr < p->nfreq; ifr++) {
                int     b  = p->ilo + ifr * p->fstep;
                double  re = 0.0, im = 0.0;
                size_t  q  = ((size_t)ifr * (size_t)p->ncomp + (size_t)icomp) * (size_t)N + (size_t)j;

                if (b == 0)                 re = hc[0];
                else if (2 * b == p->nfft)  re = hc[p->nfft - 1];
                else { re = hc[2 * b - 1]; im = hc[2 * b]; }
                RE(D, q) = g->w[j] * re;
                IM(D, q) = g->w[j] * im;
            }
        }
    }
out:
    free(trace);
    free(x);
    free(hc);
    if (plan != NULL) destroy_rfft_plan(plan);
    return rc;
}

/* ---- the operator ------------------------------------------------------- */

/* the kernel at k r: J0 for a two-sided series, H0^(2) = J0 - i Y0 for a
 * one-sided part (the acausal side is time-reversed onto positive lags,
 * so it takes the same kernel); the plane kernels cos and exp(-i k r) */
static void kernel_at(int kernel, int side, double kr, double *re, double *im)
{
    if (kernel == FJ_KERNEL_BESSEL) {
        *re = j0(kr);
        *im = side == FJ_SIDE_SYM ? 0.0 : -y0(kr);
    } else {
        *re = cos(kr);
        *im = side == FJ_SIDE_SYM ? 0.0 : -sin(kr);
    }
}

void fjdisp_build_L(const fjdisp_plan *p, const fjdisp_geom *g, double omega,
                    double kmax, double *L)
{
    int    N = g->N, nb = g->nb, nc = p->nc, ic, j, ib;
    size_t col;

    for (ic = 0; ic < nc; ic++) {
        double c = p->vmin + ic * p->dv;

        if (kmax > 0.0 && omega / c > kmax) {
            for (ib = 0; ib < nb; ib++) {
                col = (size_t)N * (size_t)(ib * nc + ic);
                memset(L + 2 * col, 0, 2 * (size_t)N * sizeof *L);
            }
            continue;
        }
        for (j = 0; j < N; j++) {
            double kre, kim;

            kernel_at(p->kernel, p->side, omega * g->r[j] / c, &kre, &kim);
            kre *= g->w[j];
            kim *= g->w[j];
            for (ib = 0; ib < nb; ib++) {
                double b = g->bth[(size_t)j * (size_t)nb + (size_t)ib];

                col = (size_t)j + (size_t)N * (size_t)(ib * nc + ic);
                RE(L, col) = kre * b;
                IM(L, col) = kim * b;
            }
        }
    }
}

/* ---- dense complex linear algebra, column major ------------------------- */

void fjdisp_host_gram(int N, const double *L, int nlive, const int *idx,
                      const double *d, int ncomp, double *G, double *R)
{
    int a, b, j, c;

    for (b = 0; b < nlive; b++) {
        const double *cb = L + 2 * (size_t)N * (size_t)idx[b];

        for (a = b; a < nlive; a++) {
            const double *ca = L + 2 * (size_t)N * (size_t)idx[a];
            double        sr = 0.0, si = 0.0;

            for (j = 0; j < N; j++) {               /* conj(ca) cb */
                sr += ca[2 * j] * cb[2 * j]     + ca[2 * j + 1] * cb[2 * j + 1];
                si += ca[2 * j] * cb[2 * j + 1] - ca[2 * j + 1] * cb[2 * j];
            }
            RE(G, (size_t)a + (size_t)nlive * (size_t)b) = sr;
            IM(G, (size_t)a + (size_t)nlive * (size_t)b) = si;
        }
    }
    for (c = 0; c < ncomp; c++) {
        const double *dc = d + 2 * (size_t)c * (size_t)N;

        for (a = 0; a < nlive; a++) {
            const double *ca = L + 2 * (size_t)N * (size_t)idx[a];
            double        sr = 0.0, si = 0.0;

            for (j = 0; j < N; j++) {
                sr += ca[2 * j] * dc[2 * j]     + ca[2 * j + 1] * dc[2 * j + 1];
                si += ca[2 * j] * dc[2 * j + 1] - ca[2 * j + 1] * dc[2 * j];
            }
            RE(R, (size_t)a + (size_t)nlive * (size_t)c) = sr;
            IM(R, (size_t)a + (size_t)nlive * (size_t)c) = si;
        }
    }
}

void fjdisp_host_bgram(int N, int nm, const double *L, const double *p,
                       double *B)
{
    int a, b, k;

    for (b = 0; b < N; b++)
        for (a = b; a < N; a++) {
            RE(B, (size_t)a + (size_t)N * (size_t)b) = 0.0;
            IM(B, (size_t)a + (size_t)N * (size_t)b) = 0.0;
        }
    for (k = 0; k < nm; k++) {
        const double *col = L + 2 * (size_t)N * (size_t)k;

        if (p[k] == 0.0) continue;
        for (b = 0; b < N; b++) {
            double tr = p[k] * col[2 * b], ti = -p[k] * col[2 * b + 1];   /* p conj(L_bk) */
            double *bb = B + 2 * (size_t)N * (size_t)b;

            for (a = b; a < N; a++) {
                bb[2 * a]     += col[2 * a] * tr - col[2 * a + 1] * ti;
                bb[2 * a + 1] += col[2 * a] * ti + col[2 * a + 1] * tr;
            }
        }
    }
}

/* the cholesky factor of the hermitian a (n by n, lower triangle) in
 * place, left looking by columns; the largest over the smallest pivot,
 * squared, into cond. -1 when a pivot is not positive. */
static int cholesky(int n, double *a, double *cond)
{
    int    i, j, k;
    double dmax = 0.0, dmin = DBL_MAX;

    for (j = 0; j < n; j++) {
        double *cj = a + 2 * (size_t)n * (size_t)j, djj;

        for (k = 0; k < j; k++) {
            const double *ck = a + 2 * (size_t)n * (size_t)k;
            double        lr = ck[2 * j], li = -ck[2 * j + 1];      /* conj(L_jk) */

            for (i = j; i < n; i++) {
                cj[2 * i]     -= ck[2 * i] * lr - ck[2 * i + 1] * li;
                cj[2 * i + 1] -= ck[2 * i] * li + ck[2 * i + 1] * lr;
            }
        }
        djj = cj[2 * j];
        if (!(djj > 0.0)) return -1;
        djj = sqrt(djj);
        cj[2 * j] = djj;
        cj[2 * j + 1] = 0.0;
        for (i = j + 1; i < n; i++) { cj[2 * i] /= djj; cj[2 * i + 1] /= djj; }
        if (djj > dmax) dmax = djj;
        if (djj < dmin) dmin = djj;
    }
    *cond = (dmax / dmin) * (dmax / dmin);
    return 0;
}

/* solve L L^H x = y in place for ncol columns of y (n by ncol) */
static void chol_solve(int n, const double *l, int ncol, double *y)
{
    int c, i, k;

    for (c = 0; c < ncol; c++) {
        double *yc = y + 2 * (size_t)n * (size_t)c;

        for (k = 0; k < n; k++) {                   /* L z = y */
            const double *ck = l + 2 * (size_t)n * (size_t)k;
            double        zr = yc[2 * k] / ck[2 * k], zi = yc[2 * k + 1] / ck[2 * k];

            yc[2 * k] = zr;
            yc[2 * k + 1] = zi;
            for (i = k + 1; i < n; i++) {
                yc[2 * i]     -= ck[2 * i] * zr - ck[2 * i + 1] * zi;
                yc[2 * i + 1] -= ck[2 * i] * zi + ck[2 * i + 1] * zr;
            }
        }
        for (i = n - 1; i >= 0; i--) {              /* L^H x = z */
            const double *ci = l + 2 * (size_t)n * (size_t)i;
            double        sr = yc[2 * i], si = yc[2 * i + 1];

            for (k = i + 1; k < n; k++) {           /* conj(L_ki) x_k */
                sr -= ci[2 * k] * yc[2 * k]     + ci[2 * k + 1] * yc[2 * k + 1];
                si -= ci[2 * k] * yc[2 * k + 1] - ci[2 * k + 1] * yc[2 * k];
            }
            yc[2 * i]     = sr / ci[2 * i];
            yc[2 * i + 1] = si / ci[2 * i];
        }
    }
}

/* m[k] = sum_j conj(L_jk) y_j over ncol columns: [ncol][nm] from [ncol][N] */
static void adjoint_apply(int N, int nm, int ncol, const double *L,
                          const double *y, double *m)
{
    int c, k, j;

    for (c = 0; c < ncol; c++)
        for (k = 0; k < nm; k++) {
            const double *col = L + 2 * (size_t)N * (size_t)k;
            const double *yc  = y + 2 * (size_t)N * (size_t)c;
            double        sr  = 0.0, si = 0.0;

            for (j = 0; j < N; j++) {
                sr += col[2 * j] * yc[2 * j]     + col[2 * j + 1] * yc[2 * j + 1];
                si += col[2 * j] * yc[2 * j + 1] - col[2 * j + 1] * yc[2 * j];
            }
            RE(m, (size_t)c * (size_t)nm + (size_t)k) = sr;
            IM(m, (size_t)c * (size_t)nm + (size_t)k) = si;
        }
}

/* ---- the solve per frequency -------------------------------------------- */

typedef struct {
    double *L, *m, *mold, *mo, *cn2, *pw, *gE, *pc, *rs, *bas;
    int    *idx;
    double *G, *A, *R, *Y, *mc;     /* model space, nm by nm */
    double *B, *Yd;                 /* data space, N by N */
    int     nm, N, ncomp;
} work;

static void work_free(work *w)
{
    free(w->L); free(w->m); free(w->mold); free(w->mo); free(w->cn2);
    free(w->pw); free(w->gE); free(w->pc); free(w->rs); free(w->idx); free(w->bas);
    free(w->G); free(w->A); free(w->R); free(w->Y); free(w->mc);
    free(w->B); free(w->Yd);
    memset(w, 0, sizeof *w);
}

static int work_init(work *w, const fjdisp_plan *p, const fjdisp_geom *g)
{
    size_t N = (size_t)g->N, nm = (size_t)g->nb * (size_t)p->nc, nc = (size_t)p->ncomp;

    memset(w, 0, sizeof *w);
    w->nm = (int)nm; w->N = (int)N; w->ncomp = (int)nc;
    w->L    = malloc(2 * N * nm * sizeof(double));
    w->m    = malloc(2 * nm * nc * sizeof(double));
    w->mold = malloc(2 * nm * nc * sizeof(double));
    w->mo   = malloc(2 * (size_t)p->nc * (size_t)p->nth_out * nc * sizeof(double));
    w->cn2  = malloc(nm * sizeof(double));
    w->pw   = malloc(nm * nc * sizeof(double));
    w->gE   = malloc(nm * nc * sizeof(double));
    w->pc   = malloc(nm * sizeof(double));
    w->rs   = malloc(2 * N * nc * sizeof(double));
    w->idx  = malloc(nm * sizeof(int));
    w->bas  = malloc((size_t)g->nb * sizeof(double));
    if (!w->L || !w->m || !w->mold || !w->mo || !w->cn2 || !w->pw || !w->gE ||
        !w->pc || !w->rs || !w->idx || !w->bas) {
        work_free(w);
        return -1;
    }
    return 0;
}

/* the model-space or data-space buffers, made on first need */
static int work_space(work *w, int model)
{
    size_t N = (size_t)w->N, nm = (size_t)w->nm, nc = (size_t)w->ncomp;

    if (model && w->G == NULL) {
        w->G  = malloc(2 * nm * nm * sizeof(double));
        w->A  = malloc(2 * nm * nm * sizeof(double));
        w->R  = malloc(2 * nm * nc * sizeof(double));
        w->Y  = malloc(2 * nm * nc * sizeof(double));
        w->mc = malloc(2 * nm * nc * sizeof(double));
        if (!w->G || !w->A || !w->R || !w->Y || !w->mc) return -1;
    }
    if (!model && w->B == NULL) {
        w->B  = malloc(2 * N * N * sizeof(double));
        w->Yd = malloc(2 * N * nc * sizeof(double));
        if (!w->B || !w->Yd) return -1;
    }
    return 0;
}

typedef struct {
    double iters, dm, resid, cond, lam, sigma;
    int    space, nlive;
} diag_t;

/* energy of the unit-column coefficients |L_k| m_k: per velocity summed
 * over components and basis (group), or per component and column */
static void group_energy(int nm, int nc, int nb, int ncomp, int group,
                         const double *m, const double *cn2, double *gE)
{
    int k, ic, ib, c;

    if (group) {
        for (ic = 0; ic < nc; ic++) {
            double v = 0.0;

            for (c = 0; c < ncomp; c++)
                for (ib = 0; ib < nb; ib++) {
                    size_t q = (size_t)c * (size_t)nm + (size_t)(ib * nc + ic);

                    v += cn2[ib * nc + ic] * (RE(m, q) * RE(m, q) + IM(m, q) * IM(m, q));
                }
            for (ib = 0; ib < nb; ib++) gE[ib * nc + ic] = v;
        }
    } else {
        for (c = 0; c < ncomp; c++)
            for (k = 0; k < nm; k++) {
                size_t q = (size_t)c * (size_t)nm + (size_t)k;

                gE[q] = cn2[k] * (RE(m, q) * RE(m, q) + IM(m, q) * IM(m, q));
            }
    }
}

/* one damped solve for ncol right-hand sides with column weights pfull:
 * model space m_live = (G + lam diag(1/p))^-1 R, data space
 * m = diag(p) L^H (L diag(p) L^H + lam I)^-1 d. rhs is R's columns
 * (model) or d's (data); m receives [ncol][nm]. */
static int solve_one(const fjdisp_ops *ops, int th, work *w, int model, int nlive,
                     int ncol, const double *pfull, double lam, const double *rhs,
                     double *m, double *cond, char *msg, size_t msgn)
{
    int    N = w->N, nm = w->nm, k, c, j;

    if (model) {
        size_t nl = (size_t)nlive;

        for (k = 0; k < nlive; k++) w->pc[k] = pfull[w->idx[k]];
        memcpy(w->A, w->G, 2 * nl * nl * sizeof(double));
        for (k = 0; k < nlive; k++) RE(w->A, (size_t)k + nl * (size_t)k) += lam / w->pc[k];
        if (cholesky(nlive, w->A, cond) != 0) {
            say(msg, msgn, "the model-space cholesky factor failed (a pivot is "
                           "not positive)");
            return -1;
        }
        memcpy(w->mc, rhs, 2 * nl * (size_t)ncol * sizeof(double));
        chol_solve(nlive, w->A, ncol, w->mc);
        memset(m, 0, 2 * (size_t)nm * (size_t)ncol * sizeof(double));
        for (c = 0; c < ncol; c++)
            for (k = 0; k < nlive; k++) {
                size_t dst = (size_t)c * (size_t)nm + (size_t)w->idx[k];
                size_t src = (size_t)c * nl + (size_t)k;

                RE(m, dst) = RE(w->mc, src);
                IM(m, dst) = IM(w->mc, src);
            }
        return 0;
    }
    if (ops->bgram(ops->ctx, th, w->L, pfull, w->B, msg, msgn) != 0) return -1;
    for (j = 0; j < N; j++) RE(w->B, (size_t)j + (size_t)N * (size_t)j) += lam;
    if (cholesky(N, w->B, cond) != 0) {
        say(msg, msgn, "the data-space cholesky factor failed (a pivot is not "
                       "positive)");
        return -1;
    }
    memcpy(w->Yd, rhs, 2 * (size_t)N * (size_t)ncol * sizeof(double));
    chol_solve(N, w->B, ncol, w->Yd);
    adjoint_apply(N, nm, ncol, w->L, w->Yd, m);
    for (c = 0; c < ncol; c++)
        for (k = 0; k < nm; k++) {
            RE(m, (size_t)c * (size_t)nm + (size_t)k) *= pfull[k];
            IM(m, (size_t)c * (size_t)nm + (size_t)k) *= pfull[k];
        }
    return 0;
}

/* the group-sparse cauchy irls on unit-column coefficients: a damped
 * least-squares start (p = 1 / |L_k|^2), the cauchy scale from its
 * mean group energy, then niter reweighted solves with
 * p_k = (sigma^2 + g_k) / (sigma^2 |L_k|^2) until the relative change
 * falls below tol. zero columns (aliased model points) are left out. */
static int irls(const fjdisp_plan *p, const fjdisp_ops *ops, int th, work *w,
                int nb, const double *d, diag_t *dg, char *msg, size_t msgn)
{
    int     N = w->N, nm = w->nm, nc = p->nc, ncomp = p->ncomp, k, j, c, it, nlive = 0;
    int     model, ngrp = p->group ? nm : nm * ncomp;
    double  lam0, sig2, gmean, dm, nrm, resid, dn, cond = 0.0;
    double *m = w->m, *cn2 = w->cn2, *pw = w->pw, *gE = w->gE;
    const double *L = w->L;

    for (k = 0; k < nm; k++) {
        const double *col = L + 2 * (size_t)N * (size_t)k;
        double        s   = 0.0;

        for (j = 0; j < N; j++) s += col[2 * j] * col[2 * j] + col[2 * j + 1] * col[2 * j + 1];
        cn2[k] = s;
        if (s > 0.0) w->idx[nlive++] = k;
    }
    memset(dg, 0, sizeof *dg);
    if (nlive == 0) {
        memset(m, 0, 2 * (size_t)nm * (size_t)ncomp * sizeof(double));
        return 0;
    }
    lam0 = p->lam_frac;
    if (lam0 <= 0.0) lam0 = 1e-6;
    /* model space (nlive by nlive) when the live columns are no more
     * than the rows, the usual azim=none case; else data space (N by
     * N); the two are the same solve by the push-through identity */
    model = p->space == FJ_SPACE_AUTO ? (nlive <= N) : (p->space == FJ_SPACE_MODEL);
    if (work_space(w, model) != 0) { say(msg, msgn, "out of memory"); return -1; }
    if (model &&
        ops->gram(ops->ctx, th, L, nlive, w->idx, d, ncomp, w->G, w->R, msg, msgn) != 0)
        return -1;

    for (k = 0; k < nm; k++) pw[k] = cn2[k] > 0.0 ? 1.0 / cn2[k] : 0.0;
    if (solve_one(ops, th, w, model, nlive, ncomp, pw, lam0, model ? w->R : d, m,
                  &cond, msg, msgn) != 0)
        return -1;
    group_energy(nm, nc, nb, ncomp, p->group, m, cn2, gE);
    gmean = 0.0;
    for (k = 0; k < ngrp; k++) gmean += gE[k];
    gmean /= (p->group ? nlive : nlive * ncomp);
    sig2 = p->sig_frac * p->sig_frac * gmean;
    if (sig2 <= 0.0) sig2 = 1e-30;

    dm = 1.0;
    for (it = 0; it < p->niter; it++) {
        memcpy(w->mold, m, 2 * (size_t)nm * (size_t)ncomp * sizeof(double));
        if (p->group) {
            for (k = 0; k < nm; k++)
                pw[k] = cn2[k] > 0.0 ? (sig2 + gE[k]) / (sig2 * cn2[k]) : 0.0;
            if (solve_one(ops, th, w, model, nlive, ncomp, pw, lam0, model ? w->R : d, m,
                          &cond, msg, msgn) != 0)
                return -1;
        } else {
            for (c = 0; c < ncomp; c++) {
                const double *rhs = model ? w->R + 2 * (size_t)c * (size_t)nlive
                                          : d + 2 * (size_t)c * (size_t)N;

                for (k = 0; k < nm; k++)
                    pw[k] = cn2[k] > 0.0 ?
                            (sig2 + gE[(size_t)c * (size_t)nm + (size_t)k]) / (sig2 * cn2[k]) : 0.0;
                if (solve_one(ops, th, w, model, nlive, 1, pw, lam0, rhs,
                              m + 2 * (size_t)c * (size_t)nm, &cond, msg, msgn) != 0)
                    return -1;
            }
        }
        dm = 0.0; nrm = 0.0;
        for (k = 0; k < nm * ncomp; k++) {
            double zr = RE(m, k) - RE(w->mold, k), zi = IM(m, k) - IM(w->mold, k);

            dm  += zr * zr + zi * zi;
            nrm += RE(m, k) * RE(m, k) + IM(m, k) * IM(m, k);
        }
        dm = nrm > 0.0 ? sqrt(dm / nrm) : 0.0;
        group_energy(nm, nc, nb, ncomp, p->group, m, cn2, gE);
        if (dm < p->tol) { it++; break; }
    }

    /* the residual |L m - d| / |d| over every component */
    for (c = 0; c < ncomp; c++) {
        double *rc = w->rs + 2 * (size_t)c * (size_t)N;

        for (j = 0; j < N; j++) { rc[2 * j] = -RE(d, (size_t)c * (size_t)N + (size_t)j); rc[2 * j + 1] = -IM(d, (size_t)c * (size_t)N + (size_t)j); }
        for (k = 0; k < nm; k++) {
            const double *col = L + 2 * (size_t)N * (size_t)k;
            double        mr  = RE(m, (size_t)c * (size_t)nm + (size_t)k);
            double        mi  = IM(m, (size_t)c * (size_t)nm + (size_t)k);

            if (mr == 0.0 && mi == 0.0) continue;
            for (j = 0; j < N; j++) {
                rc[2 * j]     += col[2 * j] * mr - col[2 * j + 1] * mi;
                rc[2 * j + 1] += col[2 * j] * mi + col[2 * j + 1] * mr;
            }
        }
    }
    resid = 0.0; dn = 0.0;
    for (k = 0; k < N * ncomp; k++) {
        resid += RE(w->rs, k) * RE(w->rs, k) + IM(w->rs, k) * IM(w->rs, k);
        dn    += RE(d, k) * RE(d, k) + IM(d, k) * IM(d, k);
    }
    resid = dn > 0.0 ? sqrt(resid / dn) : 0.0;

    dg->iters = it;
    dg->dm    = dm;
    dg->resid = resid;
    dg->cond  = cond;
    dg->lam   = lam0;
    dg->sigma = sqrt(sig2);
    dg->space = model ? 1 : 2;
    dg->nlive = nlive;
    return 0;
}

/* ---- steering ----------------------------------------------------------- */

/* the largest eigenvalue of a hermitian n by n matrix (h[a + n b],
 * complex) by cyclic jacobi rotations of its real symmetric form
 * [[A, -B], [B, A]], whose spectrum is h's, each value twice */
static double top_eig(int n, const double *h)
{
    double s[64], off, tot;
    int    m = 2 * n, a, b, sweep, i, pp, q;

    for (a = 0; a < n; a++)
        for (b = 0; b < n; b++) {
            double re = RE(h, a + n * b), im = IM(h, a + n * b);

            s[a + m * b]           = re;
            s[(a + n) + m * (b + n)] = re;
            s[(a + n) + m * b]     = im;
            s[a + m * (b + n)]     = -im;
        }
    for (sweep = 0; sweep < 64; sweep++) {
        off = 0.0; tot = 0.0;
        for (a = 0; a < m; a++)
            for (b = 0; b < m; b++) {
                tot += s[a + m * b] * s[a + m * b];
                if (a != b) off += s[a + m * b] * s[a + m * b];
            }
        if (off <= 1e-30 * tot || off == 0.0) break;
        for (pp = 0; pp < m - 1; pp++)
            for (q = pp + 1; q < m; q++) {
                double apq = s[pp + m * q], theta, t, c, sn;

                if (fabs(apq) < 1e-300) continue;
                theta = (s[q + m * q] - s[pp + m * pp]) / (2.0 * apq);
                t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                c = 1.0 / sqrt(t * t + 1.0);
                sn = t * c;
                for (i = 0; i < m; i++) {           /* columns pp, q */
                    double xp = s[i + m * pp], xq = s[i + m * q];

                    s[i + m * pp] = c * xp - sn * xq;
                    s[i + m * q]  = sn * xp + c * xq;
                }
                for (i = 0; i < m; i++) {           /* rows pp, q */
                    double xp = s[pp + m * i], xq = s[q + m * i];

                    s[pp + m * i] = c * xp - sn * xq;
                    s[q + m * i]  = sn * xp + c * xq;
                }
            }
    }
    tot = s[0];
    for (a = 1; a < m; a++) if (s[a + m * a] > tot) tot = s[a + m * a];
    return tot;
}

/* the polarization products of one 4 by 4 tensor mm[a + 4 b] (P, Z,
 * R, T): ss the principal singular value of the (P, Z, R) block, ll
 * |M_TT|, sl the rms of the sagittal-transverse cross terms, coh the
 * fraction of the tensor's energy in its principal component */
static void steer(const double *mm, double *ss, double *sl, double *ll, double *coh)
{
    double h[32], h3[18], fro = 0.0, l4, l3, s2 = 0.0;
    int    a, b, c;

    for (a = 0; a < 4; a++)
        for (b = 0; b < 4; b++) {
            double sr = 0.0, si = 0.0;

            for (c = 0; c < 4; c++) {
                sr += RE(mm, c + 4 * a) * RE(mm, c + 4 * b) + IM(mm, c + 4 * a) * IM(mm, c + 4 * b);
                si += RE(mm, c + 4 * a) * IM(mm, c + 4 * b) - IM(mm, c + 4 * a) * RE(mm, c + 4 * b);
            }
            RE(h, a + 4 * b) = sr;
            IM(h, a + 4 * b) = si;
        }
    for (a = 0; a < 3; a++)
        for (b = 0; b < 3; b++) {
            double sr = 0.0, si = 0.0;

            for (c = 0; c < 3; c++) {
                sr += RE(mm, c + 4 * a) * RE(mm, c + 4 * b) + IM(mm, c + 4 * a) * IM(mm, c + 4 * b);
                si += RE(mm, c + 4 * a) * IM(mm, c + 4 * b) - IM(mm, c + 4 * a) * RE(mm, c + 4 * b);
            }
            RE(h3, a + 3 * b) = sr;
            IM(h3, a + 3 * b) = si;
        }
    for (a = 0; a < 16; a++) fro += RE(mm, a) * RE(mm, a) + IM(mm, a) * IM(mm, a);
    l4 = top_eig(4, h);
    l3 = top_eig(3, h3);
    *ss = sqrt(l3 > 0.0 ? l3 : 0.0);
    *ll = hypot(RE(mm, 15), IM(mm, 15));
    for (a = 0; a < 3; a++) {
        s2 += RE(mm, a + 12) * RE(mm, a + 12) + IM(mm, a + 12) * IM(mm, a + 12);
        s2 += RE(mm, 3 + 4 * a) * RE(mm, 3 + 4 * a) + IM(mm, 3 + 4 * a) * IM(mm, 3 + 4 * a);
    }
    *sl  = sqrt(s2 / 2.0);
    *coh = fro > 0.0 ? l4 / fro : 0.0;
}

/* ---- the master --------------------------------------------------------- */

int fjdisp_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void fjdisp_progress(const fjdisp_plan *p, int64_t done, int64_t total)
{
    static double t0 = -1.0, last = -1.0;
    struct timespec ts;
    double now, left;

    if (p->progress == 0) return;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    now = (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
    if (t0 < 0.0 || done == 0) { t0 = now; last = -1.0; }
    if (done < total && last >= 0.0 && now - last < 1.0) return;
    last = now;
    if (done >= total) {
        fprintf(stderr, "%s" "fjdisp: %lld of %lld frequencies, done in %.1f s%s\n",
                p->progress == 2 ? "\r" : "", (long long)done, (long long)total,
                now - t0, p->progress == 2 ? "      " : "");
        fflush(stderr);
        return;
    }
    left = done > 0 ? (now - t0) * (double)(total - done) / (double)done : 0.0;
    fprintf(stderr, "%s" "fjdisp: %lld of %lld frequencies, %.0f s elapsed, about %.0f s left%s",
            p->progress == 2 ? "\r" : "", (long long)done, (long long)total,
            now - t0, left, p->progress == 2 ? "      " : "\n");
    fflush(stderr);
}

/* one frequency: build, solve, reconstruct, normalise, mask, steer */
static int one_freq(const fjdisp_plan *p, const fjdisp_geom *g, const double *D,
                    const double *kmax_az, const fjdisp_ops *ops, int th,
                    int ifr, work *w, fjdisp_out *o, char *msg, size_t msgn)
{
    int     N = g->N, nb = g->nb, nc = p->nc, nm = nb * nc, ncomp = p->ncomp;
    int     nth = p->nth_out, nfreq = p->nfreq, ic, ib, c, ith;
    double  omega = 2.0 * M_PI * (p->ilo + ifr * p->fstep) * p->df, kalias = 0.0;
    double *bas = w->bas;
    const double *d = D + 2 * (size_t)ifr * (size_t)ncomp * (size_t)N;
    diag_t  dg;

    if (p->amodel && kmax_az != NULL) {
        kalias = 1e30;
        for (ib = 0; ib < p->naz; ib++) if (kmax_az[ib] < kalias) kalias = kmax_az[ib];
        kalias *= p->amargin;
    }
    memset(&dg, 0, sizeof dg);
    if (ops->build(ops->ctx, th, omega, kalias, w->L, msg, msgn) != 0) return -1;
    if (p->method == FJ_METHOD_ADJ) {
        /* the matched filter on unit columns, the cosine similarity
         * sum_j conj(L_jk) d_j / |L_k| */
        adjoint_apply(N, nm, ncomp, w->L, d, w->m);
        for (ic = 0; ic < nm; ic++) {
            const double *col = w->L + 2 * (size_t)N * (size_t)ic;
            double        s   = 0.0;
            int           j;

            for (j = 0; j < N; j++) s += col[2 * j] * col[2 * j] + col[2 * j + 1] * col[2 * j + 1];
            s = s > 0.0 ? sqrt(s) : 1.0;
            for (c = 0; c < ncomp; c++) {
                RE(w->m, (size_t)c * (size_t)nm + (size_t)ic) /= s;
                IM(w->m, (size_t)c * (size_t)nm + (size_t)ic) /= s;
            }
        }
    } else {
        if (irls(p, ops, th, w, nb, d, &dg, msg, msgn) != 0) return -1;
        if (p->unitcol)
            for (ic = 0; ic < nm; ic++) {
                double s = sqrt(w->cn2[ic]);

                for (c = 0; c < ncomp; c++) {
                    RE(w->m, (size_t)c * (size_t)nm + (size_t)ic) *= s;
                    IM(w->m, (size_t)c * (size_t)nm + (size_t)ic) *= s;
                }
            }
    }

    /* the model on the output azimuths, the sector centres */
    for (ith = 0; ith < nth; ith++) {
        basis_at(p, nb, (ith + 0.5) * p->span / nth, bas);
        for (c = 0; c < ncomp; c++)
            for (ic = 0; ic < nc; ic++) {
                double sr = 0.0, si = 0.0;
                size_t dst = ((size_t)c * (size_t)nth + (size_t)ith) * (size_t)nc + (size_t)ic;

                for (ib = 0; ib < nb; ib++) {
                    size_t q = (size_t)c * (size_t)nm + (size_t)(ib * nc + ic);

                    sr += bas[ib] * RE(w->m, q);
                    si += bas[ib] * IM(w->m, q);
                }
                RE(w->mo, dst) = sr;
                IM(w->mo, dst) = si;
            }
    }
    /* the panel, per component and frequency normalised to the column
     * maximum below cnorm= (norm=col); the raw mo stays for steering */
    for (c = 0; c < ncomp; c++) {
        double vmaxc = 1.0;

        if (p->norm == FJ_NORM_COL) {
            vmaxc = 0.0;
            for (ith = 0; ith < nth; ith++)
                for (ic = 0; ic < p->ic_norm; ic++) {
                    size_t q = ((size_t)c * (size_t)nth + (size_t)ith) * (size_t)nc + (size_t)ic;
                    double a = hypot(RE(w->mo, q), IM(w->mo, q));

                    if (a > vmaxc) vmaxc = a;
                }
            if (vmaxc <= 0.0) vmaxc = 1.0;
        }
        for (ith = 0; ith < nth; ith++)
            for (ic = 0; ic < nc; ic++) {
                size_t src = ((size_t)c * (size_t)nth + (size_t)ith) * (size_t)nc + (size_t)ic;
                size_t dst = ((size_t)c * (size_t)nth + (size_t)ith) * (size_t)nfreq * (size_t)nc +
                             (size_t)ifr * (size_t)nc + (size_t)ic;

                o->panel[dst] = (float)(hypot(RE(w->mo, src), IM(w->mo, src)) / vmaxc);
            }
    }
    /* the alias mask and the steering products */
    for (ith = 0; ith < nth; ith++) {
        double kk = 1e30;

        if (kmax_az != NULL) {
            if (nth == 1) {
                for (ib = 0; ib < p->naz; ib++) if (kmax_az[ib] < kk) kk = kmax_az[ib];
            } else {
                double azc = (ith + 0.5) * p->span / nth, k2;
                int    i;

                i = (int)floor(fmod(azc, 2.0 * M_PI) / (2.0 * M_PI) * p->naz + 0.5);
                if (i >= p->naz) i -= p->naz;
                kk = kmax_az[i];
                if (p->azfold) {
                    double a2 = fmod(azc + M_PI, 2.0 * M_PI);

                    i = (int)floor(a2 / (2.0 * M_PI) * p->naz + 0.5);
                    if (i >= p->naz) i -= p->naz;
                    k2 = kmax_az[i];
                    if (k2 < kk) kk = k2;
                }
            }
        }
        for (ic = 0; ic < nc; ic++) {
            size_t dst = (size_t)ith * (size_t)nfreq * (size_t)nc + (size_t)ifr * (size_t)nc + (size_t)ic;
            double cv  = p->vmin + ic * p->dv;

            if (o->amask != NULL) o->amask[dst] = (omega / cv <= kk) ? 1.0f : 0.0f;
            if (p->dotensor && p->want_steer) {
                double mm[32], s_ss, s_sl, s_ll, s_coh;
                int    a, b;

                memset(mm, 0, sizeof mm);
                for (b = 0; b < p->na; b++)
                    for (a = 0; a < p->na; a++) {
                        size_t q = ((size_t)(a + p->na * b) * (size_t)nth + (size_t)ith) * (size_t)nc + (size_t)ic;
                        int    s = p->slot[a] + 4 * p->slot[b];

                        RE(mm, s) = RE(w->mo, q);
                        IM(mm, s) = IM(w->mo, q);
                    }
                steer(mm, &s_ss, &s_sl, &s_ll, &s_coh);
                o->ss[dst]  = (float)s_ss;
                o->sl[dst]  = (float)s_sl;
                o->ll[dst]  = (float)s_ll;
                o->coh[dst] = (float)s_coh;
            }
        }
    }
    /* norm=col: ss, sl and ll share one scale per frequency, the ss
     * maximum over velocity and azimuth, so their ratios survive */
    if (p->dotensor && p->want_steer && p->norm == FJ_NORM_COL) {
        double smax = 0.0;

        for (ith = 0; ith < nth; ith++)
            for (ic = 0; ic < p->ic_norm; ic++) {
                size_t dst = (size_t)ith * (size_t)nfreq * (size_t)nc + (size_t)ifr * (size_t)nc + (size_t)ic;

                if (o->ss[dst] > smax) smax = o->ss[dst];
            }
        if (smax > 0.0)
            for (ith = 0; ith < nth; ith++)
                for (ic = 0; ic < nc; ic++) {
                    size_t dst = (size_t)ith * (size_t)nfreq * (size_t)nc + (size_t)ifr * (size_t)nc + (size_t)ic;

                    o->ss[dst] = (float)(o->ss[dst] / smax);
                    o->sl[dst] = (float)(o->sl[dst] / smax);
                    o->ll[dst] = (float)(o->ll[dst] / smax);
                }
    }
    if (o->diag != NULL) {
        float *dd = o->diag + (size_t)FJ_NDIAG * (size_t)ifr;

        dd[0] = (float)dg.iters;
        dd[1] = (float)dg.dm;
        dd[2] = (float)dg.resid;
        dd[3] = (float)dg.cond;
        dd[4] = (float)dg.lam;
        dd[5] = (float)dg.sigma;
    }
    return 0;
}

int fjdisp_master(const fjdisp_plan *p, const fjdisp_geom *g, const double *D,
                  const double *kmax_az, const fjdisp_ops *ops, int im,
                  fjdisp_out *o, char *msg, size_t msgn)
{
    int     rc = 0, nfreq = p->nfreq;
    int64_t total = (int64_t)p->nmaster * nfreq, done = (int64_t)im * nfreq;

    if (im == 0) fjdisp_progress(p, 0, total);
#ifdef _OPENMP
#pragma omp parallel if (ops->parallel)
#endif
    {
        work w;
        int  ifr, th = 0, ok;

#ifdef _OPENMP
        th = omp_get_thread_num();
#endif
        ok = work_init(&w, p, g) == 0;
        if (!ok) {
#ifdef _OPENMP
#pragma omp critical (fjdisp_err)
#endif
            {
                if (rc == 0) { rc = -1; say(msg, msgn, "out of memory"); }
            }
        }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (ifr = 0; ifr < nfreq; ifr++) {
            char m2[256];
            int  bad;

            if (!ok || rc != 0) continue;
            bad = one_freq(p, g, D, kmax_az, ops, th, ifr, &w, o, m2, sizeof m2);
#ifdef _OPENMP
#pragma omp critical (fjdisp_err)
#endif
            {
                if (bad != 0 && rc == 0) {
                    rc = -1;
                    snprintf(msg, msgn, "%.*s, at %.4g Hz", (int)(msgn > 40 ? msgn - 40 : 0), m2,
                             (p->ilo + ifr * p->fstep) * p->df);
                }
                done++;
                fjdisp_progress(p, done, total);
            }
        }
        if (ok) work_free(&w);
    }
    if (rc != 0) return -1;
    /* norm=glob: each component over every frequency and azimuth */
    if (p->norm == FJ_NORM_GLOB) {
        size_t n = (size_t)p->nth_out * (size_t)nfreq * (size_t)p->nc, q;
        int    c;

        for (c = 0; c < p->ncomp; c++) {
            float  gm = 0.0f, *pc = o->panel + (size_t)c * n;

            for (q = 0; q < n; q++) if (pc[q] > gm) gm = pc[q];
            if (gm > 0.0f) for (q = 0; q < n; q++) pc[q] /= gm;
        }
    }
    return 0;
}
