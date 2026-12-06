/* the hvsr tool's cpu backend and the numerical core both backends share.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, September 2026.
 * Updated December 2026.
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
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pocketfft/pocketfft.h"
#include "hvsr.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---- the slepian tapers ----------------------------------------------
 * thomson's tridiagonal matrix: diag_i = cos(2 pi W) ((n-1)/2 - i)^2,
 * sub_i = i (n - i) / 2, W = nw / n. its top eigenvectors are the
 * tapers. sturm bisection finds the eigenvalues, inverse iteration the
 * vectors. */

static int sturm_count(int n, const double *d, const double *e, double x)
{
    int    cnt = 0, i;
    double q   = d[0] - x;

    if (q < 0.0) cnt++;
    for (i = 1; i < n; i++) {
        if (q == 0.0) q = 1e-300;
        q = d[i] - x - e[i] * e[i] / q;
        if (q < 0.0) cnt++;
    }
    return cnt;
}

static double bisect_eig(int n, const double *d, const double *e, int k,
                         double lo, double hi)
{
    int iter;

    for (iter = 0; iter < 300; iter++) {
        double mid = 0.5 * (lo + hi);

        if (hi - lo <= 1e-15 * (fabs(lo) + fabs(hi)) + 1e-300) break;
        if (sturm_count(n, d, e, mid) > k) hi = mid;
        else                                lo = mid;
    }
    return 0.5 * (lo + hi);
}

static int inverse_iterate(int n, const double *d, const double *e,
                           double ev, double *x, double *work)
{
    double *lo = work, *dg = work + n, *up = work + 2 * n, *b = work + 3 * n;
    int     i, iter;

    /* (T - ev I) = L U without pivoting, the tridiagonal being
     * symmetric positive off the diagonal; a near-zero pivot is nudged */
    for (i = 0; i < n; i++) dg[i] = d[i] - ev;
    for (i = 1; i < n; i++) lo[i] = e[i];
    for (i = 0; i < n - 1; i++) up[i] = e[i + 1];
    for (i = 0; i < n - 1; i++) {
        double m;

        if (fabs(dg[i]) < 1e-300) dg[i] = 1e-300;
        m         = lo[i + 1] / dg[i];
        lo[i + 1] = m;
        dg[i + 1] -= m * up[i];
    }
    if (fabs(dg[n - 1]) < 1e-300) dg[n - 1] = 1e-300;

    for (i = 0; i < n; i++) x[i] = ((i * 7 + 3) % 17) / 17.0 - 0.5;
    for (iter = 0; iter < 6; iter++) {
        double nrm = 0.0;

        memcpy(b, x, (size_t)n * sizeof *b);
        for (i = 1; i < n; i++) b[i] -= lo[i] * b[i - 1];
        b[n - 1] /= dg[n - 1];
        for (i = n - 2; i >= 0; i--) b[i] = (b[i] - up[i] * b[i + 1]) / dg[i];
        for (i = 0; i < n; i++) nrm += b[i] * b[i];
        nrm = sqrt(nrm);
        if (nrm < 1e-300) return -1;
        for (i = 0; i < n; i++) x[i] = b[i] / nrm;
    }
    return 0;
}

int hvsr_dpss(int n, int ntaper, int nw, double *tapers, double *eig)
{
    double *d, *e, *work;
    double  w, cs, glo, ghi, half;
    int     i, k, rc = 0;

    if (n < 2 || ntaper < 1 || ntaper > n || nw < 1) return -1;
    d    = malloc((size_t)n * sizeof *d);
    e    = calloc((size_t)n, sizeof *e);
    work = malloc((size_t)n * 4 * sizeof *work);
    if (d == NULL || e == NULL || work == NULL) { rc = -1; goto done; }

    w    = (double)nw / (double)n;
    cs   = cos(2.0 * M_PI * w);
    half = 0.5 * (n - 1);
    for (i = 0; i < n; i++) d[i] = cs * (half - i) * (half - i);
    for (i = 1; i < n; i++) e[i] = 0.5 * (double)i * (double)(n - i);

    /* gershgorin bounds */
    glo = ghi = d[0];
    for (i = 0; i < n; i++) {
        double el = i > 0     ? fabs(e[i])     : 0.0;
        double er = i < n - 1 ? fabs(e[i + 1]) : 0.0;

        if (d[i] - el - er < glo) glo = d[i] - el - er;
        if (d[i] + el + er > ghi) ghi = d[i] + el + er;
    }

    for (k = 0; k < ntaper; k++) {
        double ev = bisect_eig(n, d, e, n - 1 - k, glo, ghi);
        double sum = 0.0, sq = 0.0;
        double *t = tapers + (size_t)k * (size_t)n;

        eig[k] = ev;
        if (inverse_iterate(n, d, e, ev, t, work) != 0) { rc = -1; goto done; }
        for (i = 0; i < n; i++) { sum += t[i]; sq += t[i] * t[i]; }
        if ((k % 2 == 0 && sum < 0.0) || (k % 2 == 1 && t[0] < 0.0))
            for (i = 0; i < n; i++) t[i] = -t[i];
        sq = 1.0 / sqrt(sq);
        for (i = 0; i < n; i++) t[i] *= sq;
    }

done:
    free(d);
    free(e);
    free(work);
    return rc;
}

/* ---- konno-ohmachi --------------------------------------------------
 * the window over every bin of the spectrum, cut to the band after
 * (Konno and Ohmachi 1998). the cost is nout times nin pairs, as a
 * sum over every bin must be; what is precomputed is each bin's log
 * frequency and the sine and cosine of b times it, once per call, so
 * a pair costs arithmetic: sin x = sin(b u_j) cos(b u_c) -
 * cos(b u_j) sin(b u_c) for |x| > 1, where the identity's rounding
 * (a few ulp of b |u|) is small against sin x / x; closer pairs, where
 * it is not, call sin directly. no weight is dropped.
 *
 * the weights depend on the bins alone, never on the receiver, so a
 * batch of receivers is smoothed in one pass over them
 * (the core's issue #179): KO_NB output bins at a time, the weights of
 * KO_NJ input bins against them are formed once, into a table that
 * stays in cache, and applied to every receiver the batch holds.
 * the whole table is never held: nout by nin doubles, 7 GB at 65536
 * samples and 217 GB at an hour of 100 Hz (spec sect. 1 item 5).
 * ko_axis and ko_weight are the one arithmetic of both paths, and
 * each receiver's sums run over the input bins in rising order in
 * both, so the batch gives hvsr_ko_smooth's values to the bit: only
 * the order across receivers and across output bins differs, which
 * no sum sees. */

#define KO_NB 64            /* output bins per block */
#define KO_NJ 128           /* input bins per chunk of the table */

struct hvsr_batch {
    int     cap;            /* receivers the batch holds */
    int     n;              /* receivers held now */
    int     j0;             /* first bin above zero frequency */
    int    *rec;            /* [cap] their indices */
    double *lm;             /* [cap][2][nfreq] their log-means, h1/v then h2/v */
    double *acc;            /* [cap][2][KO_NB] their sums over one block */
    double *axis;           /* [3][nfreq] log frequency, its sine and cosine */
    double *tab;            /* [KO_NJ][KO_NB] the weights of one chunk */
};

/* each bin's log frequency and the sine and cosine of b times it into
 * work ([3][nin]); returns the first bin above zero frequency, nin
 * when none is */
static int ko_axis(int nin, double f0, double df, double b, double *work)
{
    double *u = work, *sn = work + nin, *cs = work + 2 * (size_t)nin;
    int     j, j0 = nin;

    for (j = nin - 1; j >= 0; j--) {
        const double f = f0 + j * df;

        if (f <= 0.0) break;
        u[j]  = log10(f);
        sn[j] = sin(b * u[j]);
        cs[j] = cos(b * u[j]);
        j0    = j;
    }
    return j0;
}

/* the window's weight of input bin j at output bin c */
static double ko_weight(const double *u, const double *sn, const double *cs,
                        double b, int j, int c)
{
    const double x = b * (u[j] - u[c]);
    double       s;

    if (fabs(x) < 1e-6) return 1.0;
    s  = fabs(x) > 1.0 ? sn[j] * cs[c] - cs[j] * sn[c] : sin(x);
    s /= x;
    s *= s;
    return s * s;
}

void hvsr_ko_smooth(const double *y1, const double *y2, int nin, double f0,
                    double df, int off, int nout, double b, double *z1,
                    double *z2, double *work)
{
    const double *u = work, *sn = work + nin, *cs = work + 2 * (size_t)nin;
    int           ic, j, j0;

    if (b <= 0.0) {
        memcpy(z1, y1 + off, (size_t)nout * sizeof *z1);
        memcpy(z2, y2 + off, (size_t)nout * sizeof *z2);
        return;
    }
    j0 = ko_axis(nin, f0, df, b, work);
    for (ic = 0; ic < nout; ic++) {
        const int c = off + ic;
        double    wsum = 0.0, s1 = 0.0, s2 = 0.0;

        if (c < j0) {
            z1[ic] = y1[c];
            z2[ic] = y2[c];
            continue;
        }
        for (j = j0; j < nin; j++) {
            const double wgt = ko_weight(u, sn, cs, b, j, c);

            wsum += wgt;
            s1   += wgt * y1[j];
            s2   += wgt * y2[j];
        }
        z1[ic] = s1 / wsum;
        z2[ic] = s2 / wsum;
    }
}

/* the weights of the nj input bins from jlo against the block of
 * output bins from c0 into the batch's table ([nj][KO_NB]): zero past
 * the block's nb bins and at an output bin at zero frequency, which
 * keeps its value */
static void ko_chunk(const hvsr_batch *bt, int nfreq, double b, int jlo,
                     int nj, int c0, int nb)
{
    const double *u = bt->axis, *sn = u + nfreq, *cs = u + 2 * (size_t)nfreq;
    const int     klo = bt->j0 > c0 ? bt->j0 - c0 : 0;
    int           j, k;

    for (j = 0; j < nj; j++) {
        double *t = bt->tab + (size_t)j * KO_NB;

        for (k = 0; k < klo && k < KO_NB; k++) t[k] = 0.0;
        for (; k < nb; k++) t[k] = ko_weight(u, sn, cs, b, jlo + j, c0 + k);
        for (; k < KO_NB; k++) t[k] = 0.0;
    }
}

/* the block's weight sums and one receiver's two weighted sums, each
 * grown by the chunk's nj input bins in rising order */
static void ko_sum(const double *restrict tab, int nj, double *restrict ws)
{
    int j, k;

    for (j = 0; j < nj; j++) {
        const double *t = tab + (size_t)j * KO_NB;

        for (k = 0; k < KO_NB; k++) ws[k] += t[k];
    }
}

static void ko_apply(const double *restrict tab, int nj, const double *y1,
                     const double *y2, double *restrict a1,
                     double *restrict a2)
{
    int j, k;

    for (j = 0; j < nj; j++) {
        const double *t  = tab + (size_t)j * KO_NB;
        const double  v1 = y1[j], v2 = y2[j];

        for (k = 0; k < KO_NB; k++) {
            a1[k] += t[k] * v1;
            a2[k] += t[k] * v2;
        }
    }
}

/* ---- the chain ------------------------------------------------------ */

static double combine(double a, double b, int mode)
{
    switch (mode) {
    case HVSR_GEOMEAN: return sqrt(a * b);
    case HVSR_RMS:     return sqrt(0.5 * (a * a + b * b));
    case HVSR_MAX:     return a > b ? a : b;
    default:           return sqrt(a * a + b * b);
    }
}

/* the largest short-term over long-term average of |x| over the
 * window, -1 when the long term ever vanishes, -2 when a sample is
 * not finite (a NaN or an Inf is not a quiet window). the
 * sweep starts at the first full STA (Allen 1978; Withers and others
 * 1998), so no sample is out of its reach: the STA is the sta_n
 * samples ending at i, the LTA the lta_n ending at i or, while fewer
 * than lta_n precede i, the window's first lta_n, the long window
 * held inside the samples present. */
static double stalta_max(const float *x, int n, int sta_n, int lta_n,
                         double *csum)
{
    double rmax = 0.0;
    int    i;

    if (n < lta_n) return -1.0;
    csum[0] = 0.0;
    for (i = 0; i < n; i++) {
        if (!isfinite(x[i])) return -2.0;
        csum[i + 1] = csum[i] + fabs((double)x[i]);
    }
    for (i = sta_n; i <= n; i++) {
        const int e   = i > lta_n ? i : lta_n;
        double    lta = (csum[e] - csum[e - lta_n]) / lta_n;
        double    sta = (csum[i] - csum[i - sta_n]) / sta_n;

        if (lta < 1e-12) return -1.0;
        if (sta / lta > rmax) rmax = sta / lta;
    }
    return rmax;
}

int hvsr_ratios_cpu(const hvsr_plan *p, const double *tapers, int ir,
                    double *hov, char *msg, size_t msgn)
{
    const int n1 = p->n1, n2 = p->n2, n3 = p->n3, nt = p->ntaper;
    const int nf = n1 / 2 + 1, nfreq = p->nfreq, ilo = p->ilo;
    rfft_plan plan = NULL;
    double   *hc = NULL, *spec = NULL;
    int       iw, it, ic, comp, i, k, rc = 0;
    const float *src[3];

    src[0] = p->z; src[1] = p->h1; src[2] = p->h2;
    plan = make_rfft_plan((size_t)n1);
    hc   = malloc((size_t)n1 * sizeof *hc);
    spec = malloc((size_t)3 * (size_t)nt * (size_t)nf * sizeof *spec);
    if (plan == NULL || hc == NULL || spec == NULL) {
        snprintf(msg, msgn, "out of memory");
        rc = -1;
        goto done;
    }
    for (iw = 0; iw < n3; iw++) {
        size_t base = ((size_t)iw * (size_t)n2 + (size_t)ir) * (size_t)n1;

        /* the multitaper amplitude spectra of the three components */
        for (comp = 0; comp < 3; comp++) {
            for (it = 0; it < nt; it++) {
                const double *tap = tapers + (size_t)it * (size_t)n1;
                double       *sp  = spec + ((size_t)comp * (size_t)nt + (size_t)it) * (size_t)nf;

                for (i = 0; i < n1; i++) hc[i] = src[comp][base + (size_t)i] * tap[i];
                if (rfft_forward(plan, hc, 1.0) != 0) {
                    snprintf(msg, msgn, "the transform failed");
                    rc = -1;
                    goto done;
                }
                sp[0] = fabs(hc[0]);
                for (k = 1; k < nf; k++) {
                    if (2 * k == n1) sp[k] = fabs(hc[n1 - 1]);
                    else sp[k] = sqrt(hc[2 * k - 1] * hc[2 * k - 1]
                                    + hc[2 * k]     * hc[2 * k]);
                }
            }
        }
        /* the per-window ratios: the geometric mean over tapers */
        for (ic = 0; ic < nfreq; ic++) {
            double l1 = 0.0, l2 = 0.0;

            for (it = 0; it < nt; it++) {
                double vz = spec[((size_t)it) * (size_t)nf + (size_t)(ilo + ic)];
                double a1 = spec[((size_t)nt + (size_t)it) * (size_t)nf + (size_t)(ilo + ic)];
                double a2 = spec[(2 * (size_t)nt + (size_t)it) * (size_t)nf + (size_t)(ilo + ic)];

                if (vz < 1e-30) vz = 1e-30;
                l1 += log(a1 / vz + 1e-300);
                l2 += log(a2 / vz + 1e-300);
            }
            hov[((size_t)iw * (size_t)nfreq + (size_t)ic) * 2]     = exp(l1 / nt);
            hov[((size_t)iw * (size_t)nfreq + (size_t)ic) * 2 + 1] = exp(l2 / nt);
        }
    }
done:
    free(hc);
    free(spec);
    if (plan) destroy_rfft_plan(plan);
    return rc;
}

/* the first bin of the ratios and the bin spacing, Hz */
static void ratio_bins(const hvsr_plan *p, double *f0, double *df)
{
    *f0 = p->ilo / ((double)p->n1 * p->d1);
    *df = 1.0 / ((double)p->n1 * p->d1);
}

int hvsr_batch_fit(const hvsr_plan *p, int64_t room)
{
    const int64_t each = (int64_t)p->nfreq * 16 + KO_NB * 16 + 4;
    const int64_t once = (int64_t)p->nfreq * 24 + KO_NJ * KO_NB * 8;
    int64_t       cap;

    if (!(p->kob > 0.0) || room < once) return 0;
    cap = (room - once) / each;
    if (cap > p->n2) cap = p->n2;
    return cap < 2 ? 0 : (int)cap;
}

void hvsr_batch_free(hvsr_batch *b)
{
    if (b == NULL) return;
    free(b->rec);
    free(b->lm);
    free(b->acc);
    free(b->axis);
    free(b->tab);
    free(b);
}

hvsr_batch *hvsr_batch_new(const hvsr_plan *p, int cap)
{
    const size_t nfreq = (size_t)p->nfreq;
    hvsr_batch  *b;
    double       f0, df;

    if (cap < 2 || !(p->kob > 0.0)) return NULL;
    b = calloc(1, sizeof *b);
    if (b == NULL) return NULL;
    b->cap  = cap;
    b->rec  = malloc((size_t)cap * sizeof *b->rec);
    b->lm   = malloc((size_t)cap * 2 * nfreq * sizeof *b->lm);
    b->acc  = malloc((size_t)cap * 2 * KO_NB * sizeof *b->acc);
    b->axis = malloc((size_t)3 * nfreq * sizeof *b->axis);
    b->tab  = malloc((size_t)KO_NJ * KO_NB * sizeof *b->tab);
    if (b->rec == NULL || b->lm == NULL || b->acc == NULL ||
        b->axis == NULL || b->tab == NULL) {
        hvsr_batch_free(b);
        return NULL;
    }
    ratio_bins(p, &f0, &df);
    b->j0 = ko_axis(p->nfreq, f0, df, p->kob, b->axis);
    return b;
}

void hvsr_flush(const hvsr_plan *p, float *out)
{
    hvsr_batch  *bt = p->batch;
    const int    nfreq = p->nfreq, nout = p->nout, off = p->olo - p->ilo;
    const size_t plane = (size_t)p->n2 * (size_t)nout;
    double       ws[KO_NB];
    int          ic0, jlo, k, r;

    if (bt == NULL || bt->n == 0) return;
    /* a receiver alone gains nothing from a table: it takes the
     * receiver-by-receiver loop, the batch's second place its scratch
     * (a batch holds two at least) */
    if (bt->n == 1) {
        double *y1 = bt->lm, *y2 = y1 + nfreq, *z1 = y2 + nfreq, *z2 = z1 + nfreq;
        double  f0, df;

        ratio_bins(p, &f0, &df);
        hvsr_ko_smooth(y1, y2, nfreq, f0, df, off, nout, p->kob, z1, z2,
                       bt->axis);
        for (k = 0; k < nout; k++) {
            const size_t o = (size_t)bt->rec[0] * (size_t)nout + (size_t)k;

            out[0 * plane + o] = (float)combine(z1[k], z2[k], p->combine);
            out[1 * plane + o] = (float)z1[k];
            out[2 * plane + o] = (float)z2[k];
        }
        bt->n = 0;
        return;
    }
    for (ic0 = 0; ic0 < nout; ic0 += KO_NB) {
        const int nb = nout - ic0 < KO_NB ? nout - ic0 : KO_NB;

        for (k = 0; k < KO_NB; k++) ws[k] = 0.0;
        memset(bt->acc, 0, (size_t)bt->n * 2 * KO_NB * sizeof *bt->acc);
        for (jlo = bt->j0; jlo < nfreq; jlo += KO_NJ) {
            const int nj = nfreq - jlo < KO_NJ ? nfreq - jlo : KO_NJ;

            ko_chunk(bt, nfreq, p->kob, jlo, nj, off + ic0, nb);
            ko_sum(bt->tab, nj, ws);
            for (r = 0; r < bt->n; r++) {
                const double *y1 = bt->lm + (size_t)r * 2 * (size_t)nfreq;
                double       *a1 = bt->acc + (size_t)r * 2 * KO_NB;

                ko_apply(bt->tab, nj, y1 + jlo, y1 + nfreq + jlo, a1,
                         a1 + KO_NB);
            }
        }
        for (r = 0; r < bt->n; r++) {
            const double *y1 = bt->lm + (size_t)r * 2 * (size_t)nfreq;
            const double *y2 = y1 + nfreq;
            const double *a1 = bt->acc + (size_t)r * 2 * KO_NB;
            const double *a2 = a1 + KO_NB;

            for (k = 0; k < nb; k++) {
                const int    c  = off + ic0 + k;
                const size_t o  = (size_t)bt->rec[r] * (size_t)nout + (size_t)(ic0 + k);
                const double z1 = c < bt->j0 ? y1[c] : a1[k] / ws[k];
                const double z2 = c < bt->j0 ? y2[c] : a2[k] / ws[k];

                out[0 * plane + o] = (float)combine(z1, z2, p->combine);
                out[1 * plane + o] = (float)z1;
                out[2 * plane + o] = (float)z2;
            }
        }
    }
    bt->n = 0;
}

int hvsr_finish(const hvsr_plan *p, const double *hov, int ir, float *out,
                int32_t *kept)
{
    const int n1 = p->n1, n2 = p->n2, n3 = p->n3, nfreq = p->nfreq;
    const int nout = p->nout, off = p->olo - p->ilo;
    hvsr_batch *bt = p->kob > 0.0 ? p->batch : NULL;
    double *csum = malloc(((size_t)n1 + 1) * sizeof *csum);
    double *h1v  = calloc((size_t)nfreq, sizeof *h1v);
    double *h2v  = calloc((size_t)nfreq, sizeof *h2v);
    double *work = malloc((size_t)3 * (size_t)nfreq * sizeof *work);
    double *s1v  = calloc((size_t)nout, sizeof *s1v);
    double *s2v  = calloc((size_t)nout, sizeof *s2v);
    double *cmb  = calloc((size_t)nout, sizeof *cmb);
    double *lsd  = calloc((size_t)nout, sizeof *lsd);
    int    *valid = malloc((size_t)n3 * sizeof *valid);
    const float *src[3];
    int     iw, ic, comp, nvalid = 0, held = 0, rc = 0;

    src[0] = p->z; src[1] = p->h1; src[2] = p->h2;
    /* no scratch is an error, never a receiver with no kept windows */
    if (csum == NULL || h1v == NULL || h2v == NULL || work == NULL ||
        s1v == NULL || s2v == NULL || cmb == NULL || lsd == NULL ||
        valid == NULL) {
        rc = -1;
        goto done;
    }
    /* sta/lta rejection on every component; a window holding a NaN
     * or an Inf is rejected and counted apart */
    if (p->nonfin != NULL) p->nonfin[ir] = 0;
    for (iw = 0; iw < n3; iw++) {
        size_t base = ((size_t)iw * (size_t)n2 + (size_t)ir) * (size_t)n1;
        double rmax = 0.0, r;
        int    bad = 0;

        for (comp = 0; comp < 3 && !bad; comp++) {
            r = stalta_max(src[comp] + base, n1, p->sta_n, p->lta_n, csum);
            if (r < 0.0) bad = r < -1.5 ? 2 : 1;
            else if (r > rmax) rmax = r;
        }
        valid[iw] = (!bad && rmax <= p->sthr) ? 1 : 0;
        nvalid   += valid[iw];
        if (bad == 2 && p->nonfin != NULL) p->nonfin[ir]++;
    }
    kept[ir] = nvalid;
    if (nvalid >= p->nmin) {
        double *l1 = h1v, *l2 = h2v;

        /* under a batch the log-means are held there, and the
         * smoothing waits for the receivers it is shared with */
        if (bt != NULL) {
            l1   = bt->lm + (size_t)bt->n * 2 * (size_t)nfreq;
            l2   = l1 + nfreq;
            held = 1;
        }
        for (ic = 0; ic < nfreq; ic++) {
            double s1 = 0.0, s2 = 0.0;

            for (iw = 0; iw < n3; iw++) {
                if (!valid[iw]) continue;
                s1 += log(hov[((size_t)iw * (size_t)nfreq + (size_t)ic) * 2]     + 1e-300);
                s2 += log(hov[((size_t)iw * (size_t)nfreq + (size_t)ic) * 2 + 1] + 1e-300);
            }
            l1[ic] = exp(s1 / nvalid);
            l2[ic] = exp(s2 / nvalid);
        }
        if (!held) {
            double f0, df;

            ratio_bins(p, &f0, &df);
            hvsr_ko_smooth(h1v, h2v, nfreq, f0, df, off, nout, p->kob, s1v,
                           s2v, work);
            for (ic = 0; ic < nout; ic++)
                cmb[ic] = combine(s1v[ic], s2v[ic], p->combine);
        }
        /* the spread of the kept windows' combined ratios about their
         * own log-mean, bin by bin: a spread of windows, unsmoothed */
        if (nvalid > 1) {
            for (ic = 0; ic < nout; ic++) {
                const size_t at = (size_t)(off + ic);
                double       s1 = 0.0, s2 = 0.0, mn;

                for (iw = 0; iw < n3; iw++) {
                    if (!valid[iw]) continue;
                    s1 += log(combine(hov[((size_t)iw * (size_t)nfreq + at) * 2],
                                      hov[((size_t)iw * (size_t)nfreq + at) * 2 + 1],
                                      p->combine) + 1e-300);
                }
                mn = s1 / nvalid;
                for (iw = 0; iw < n3; iw++) {
                    double lc;

                    if (!valid[iw]) continue;
                    lc  = log(combine(hov[((size_t)iw * (size_t)nfreq + at) * 2],
                                      hov[((size_t)iw * (size_t)nfreq + at) * 2 + 1],
                                      p->combine) + 1e-300);
                    s2 += (lc - mn) * (lc - mn);
                }
                lsd[ic] = sqrt(s2 / nvalid);
            }
        }
    }
    for (ic = 0; ic < nout; ic++) {
        size_t o = (size_t)ir * (size_t)nout + (size_t)ic, plane = (size_t)n2 * (size_t)nout;

        if (!held) {
            out[0 * plane + o] = (float)cmb[ic];
            out[1 * plane + o] = (float)s1v[ic];
            out[2 * plane + o] = (float)s2v[ic];
        }
        out[3 * plane + o] = (float)lsd[ic];
    }
    /* a held receiver's first three rows are the batch's to write */
    if (held) {
        bt->rec[bt->n++] = ir;
        if (bt->n == bt->cap) hvsr_flush(p, out);
    }
done:
    free(csum);
    free(h1v);
    free(h2v);
    free(work);
    free(s1v);
    free(s2v);
    free(cmb);
    free(lsd);
    free(valid);
    return rc;
}

int hvsr_cpu_run(const hvsr_plan *p, const double *tapers, float *out,
                 int32_t *kept, char *msg, size_t msgn)
{
    double *hov = malloc((size_t)p->n3 * (size_t)p->nfreq * 2 * sizeof *hov);
    int     ir, rc = 0;

    if (hov == NULL) {
        snprintf(msg, msgn, "out of memory");
        return -1;
    }
    for (ir = 0; ir < p->n2; ir++) {
        if ((rc = hvsr_ratios_cpu(p, tapers, ir, hov, msg, msgn)) != 0) break;
        if ((rc = hvsr_finish(p, hov, ir, out, kept)) != 0) {
            snprintf(msg, msgn, "out of memory, finishing receiver %d", ir);
            break;
        }
    }
    free(hov);
    return rc;
}
