/* the arraybeam tool's cpu backend: the CSDM of each group and the beams over it.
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
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pocketfft/pocketfft.h"
#include "arraybeam.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int arraybeam_ngroups(const arraybeam_plan *p)
{
    return p->stack ? 1 : p->n3;
}

/* the scratch of one run: the CSDM of the current group, its pair
 * counts, the subarray, the steering phasors of one grid point, and
 * capon's factor */
typedef struct {
    double  *csdm;      /* [nk][n2][n2] re, im */
    int32_t *cnt;       /* [n2][n2] windows both live */
    double  *hc;        /* [n1] halfcomplex scratch */
    double  *spec;      /* [n2][nk] re, im, one window */
    char    *live;      /* [n2] one window */
    int     *sub;       /* [n2] receivers of the subarray */
    char    *pair;      /* [n2][n2] entering, over the subarray's indices */
    double  *den;       /* [nk] bartlett denominator of the subarray */
    double  *steer;     /* [nk][n2] re, im */
    double  *chol;      /* [nk][n2][n2] re, im: capon's L per bin */
    double  *trace;     /* [nk] capon's n / tr C_L per bin */
    double  *yv;        /* [n2] re, im: capon's forward solve */
    rfft_plan plan;
} scratch;

static void scratch_free(scratch *s)
{
    free(s->csdm); free(s->cnt); free(s->hc); free(s->spec); free(s->live);
    free(s->sub); free(s->pair); free(s->den); free(s->steer); free(s->chol);
    free(s->trace); free(s->yv);
    if (s->plan != NULL) destroy_rfft_plan(s->plan);
}

static int scratch_alloc(const arraybeam_plan *p, scratch *s)
{
    size_t n2 = (size_t)p->n2, nk = (size_t)p->nk;

    memset(s, 0, sizeof *s);
    s->csdm  = calloc(nk * n2 * n2 * 2, sizeof *s->csdm);
    s->cnt   = calloc(n2 * n2, sizeof *s->cnt);
    s->hc    = malloc((size_t)p->n1 * sizeof *s->hc);
    s->spec  = malloc(n2 * nk * 2 * sizeof *s->spec);
    s->live  = malloc(n2 * sizeof *s->live);
    s->sub   = malloc(n2 * sizeof *s->sub);
    s->pair  = malloc(n2 * n2 * sizeof *s->pair);
    s->den   = malloc(nk * sizeof *s->den);
    s->steer = malloc(nk * n2 * 2 * sizeof *s->steer);
    s->trace = malloc(nk * sizeof *s->trace);
    s->yv    = malloc(n2 * 2 * sizeof *s->yv);
    s->plan  = make_rfft_plan((size_t)p->n1);
    if (p->est == ARRAYBEAM_CAPON)
        s->chol = malloc(nk * n2 * n2 * 2 * sizeof *s->chol);
    return (s->csdm == NULL || s->cnt == NULL || s->hc == NULL ||
            s->spec == NULL || s->live == NULL || s->sub == NULL ||
            s->pair == NULL || s->den == NULL || s->steer == NULL ||
            s->trace == NULL || s->yv == NULL || s->plan == NULL ||
            (p->est == ARRAYBEAM_CAPON && s->chol == NULL)) ? -1 : 0;
}

/* the band spectra of one window, whitened under the plan, and the
 * live flags; 0 on success */
static int window_spectra(const arraybeam_plan *p, scratch *s, int w)
{
    const float *win = p->data + (int64_t)w * p->n2 * p->n1;
    int j, i, k;

    for (j = 0; j < p->n2; j++) {
        const float *tr  = win + (int64_t)j * p->n1;
        double      *sp  = s->spec + (size_t)j * (size_t)p->nk * 2;
        int          fin = 1, nz = 0;

        for (i = 0; i < p->n1; i++) {
            if (!isfinite((double)tr[i])) { fin = 0; break; }
            if (tr[i] != 0.0f) nz = 1;
        }
        s->live[j] = (char)(fin && nz);
        if (!s->live[j]) {
            for (k = 0; k < 2 * p->nk; k++) sp[k] = 0.0;
            continue;
        }
        for (i = 0; i < p->n1; i++) s->hc[i] = tr[i];
        if (rfft_forward(s->plan, s->hc, 1.0) != 0) return -1;
        for (k = 0; k < p->nk; k++) {
            int    kk = p->kmin + k;
            double re, im, mag;

            if (kk == 0)                { re = s->hc[0];         im = 0.0; }
            else if (2 * kk == p->n1)   { re = s->hc[p->n1 - 1]; im = 0.0; }
            else { re = s->hc[2 * kk - 1]; im = s->hc[2 * kk]; }
            if (p->whiten) {
                mag = hypot(re, im);
                if (mag > 0.0) { re /= mag; im /= mag; }
            }
            sp[2 * k]     = re;
            sp[2 * k + 1] = im;
        }
    }
    return 0;
}

/* the CSDM of the group's windows wlo..whi-1, averaged over the
 * windows both receivers are live in; 0 on success */
static int group_csdm(const arraybeam_plan *p, scratch *s, int wlo, int whi)
{
    size_t n2 = (size_t)p->n2, nk = (size_t)p->nk;
    size_t j, l, k;
    int    w;

    memset(s->csdm, 0, nk * n2 * n2 * 2 * sizeof *s->csdm);
    memset(s->cnt,  0, n2 * n2 * sizeof *s->cnt);
    for (w = wlo; w < whi; w++) {
        if (window_spectra(p, s, w) != 0) return -1;
        for (j = 0; j < n2; j++) {
            const double *sj = s->spec + j * nk * 2;

            if (!s->live[j]) continue;
            for (l = 0; l < n2; l++) {
                const double *sl = s->spec + l * nk * 2;
                double       *c;

                if (!s->live[l]) continue;
                s->cnt[j * n2 + l]++;
                for (k = 0; k < nk; k++) {
                    c = s->csdm + (k * n2 * n2 + j * n2 + l) * 2;
                    /* S_j S_l^* */
                    c[0] += sj[2 * k] * sl[2 * k]     + sj[2 * k + 1] * sl[2 * k + 1];
                    c[1] += sj[2 * k + 1] * sl[2 * k] - sj[2 * k] * sl[2 * k + 1];
                }
            }
        }
    }
    for (j = 0; j < n2; j++)
        for (l = 0; l < n2; l++) {
            int32_t n = s->cnt[j * n2 + l];

            if (n <= 0) continue;
            for (k = 0; k < nk; k++) {
                double *c = s->csdm + (k * n2 * n2 + j * n2 + l) * 2;

                c[0] /= n;
                c[1] /= n;
            }
        }
    return 0;
}

/* the subarray of reference point r: every receiver, those within
 * the radius, or the k nearest (ties by index); returns its size */
static int subarray(const arraybeam_plan *p, scratch *s, double rx, double ry)
{
    int ns = 0, j;

    if (p->radius > 0.0) {
        for (j = 0; j < p->n2; j++) {
            double dx = p->xy[2 * j] - rx, dy = p->xy[2 * j + 1] - ry;

            if (hypot(dx, dy) <= p->radius) s->sub[ns++] = j;
        }
    } else if (p->knear > 0) {
        /* selection by repeated minimum: n2 is small against np^2 nk */
        char *taken = calloc((size_t)p->n2, 1);
        int   want  = p->knear < p->n2 ? p->knear : p->n2, m;

        if (taken == NULL) return -1;
        for (m = 0; m < want; m++) {
            int    best = -1;
            double bd   = 0.0;

            for (j = 0; j < p->n2; j++) {
                double d;

                if (taken[j]) continue;
                d = hypot(p->xy[2 * j] - rx, p->xy[2 * j + 1] - ry);
                if (best < 0 || d < bd) { best = j; bd = d; }
            }
            taken[best] = 1;
            s->sub[ns++] = best;
        }
        free(taken);
    } else {
        for (j = 0; j < p->n2; j++) s->sub[ns++] = j;
    }
    return ns;
}

/* the entering pairs of the subarray (sub[0..ns-1]) in this group:
 * both live somewhere (cnt > 0) and within dmax; the bartlett
 * denominator per bin; returns the pair count, and nlive the
 * receivers live somewhere */
static int64_t pairs_of(const arraybeam_plan *p, scratch *s, int ns, int *nlive)
{
    size_t  n2 = (size_t)p->n2;
    int64_t npair = 0;
    int     a, b, k;

    *nlive = 0;
    for (k = 0; k < p->nk; k++) s->den[k] = 0.0;
    for (a = 0; a < ns; a++) {
        int j = s->sub[a];

        if (s->cnt[(size_t)j * n2 + (size_t)j] > 0) (*nlive)++;
        for (b = 0; b < ns; b++) {
            int    l  = s->sub[b];
            char   in = 0;
            double d;

            if (a != b && s->cnt[(size_t)j * n2 + (size_t)l] > 0) {
                d  = hypot(p->xy[2 * j] - p->xy[2 * l], p->xy[2 * j + 1] - p->xy[2 * l + 1]);
                in = (char)(p->dmax <= 0.0 || d <= p->dmax);
            }
            s->pair[(size_t)a * n2 + (size_t)b] = in;
            if (in && a < b) {
                npair++;
                for (k = 0; k < p->nk; k++) {
                    const double *cj = s->csdm + ((size_t)k * n2 * n2 + (size_t)j * n2 + (size_t)j) * 2;
                    const double *cl = s->csdm + ((size_t)k * n2 * n2 + (size_t)l * n2 + (size_t)l) * 2;

                    s->den[k] += 2.0 * sqrt(cj[0] * cl[0]);
                }
            }
        }
    }
    return npair;
}

/* capon's factor for the subarray: per bin, the loaded matrix over
 * the live receivers of the subarray (sub is compacted to them
 * first by the caller), its complex cholesky factor L in chol, and
 * n / tr C_L in trace; -1 when a pivot is not positive */
static int capon_factor(const arraybeam_plan *p, scratch *s, int ns)
{
    size_t n2 = (size_t)p->n2;
    int    k, i, j, m;

    for (k = 0; k < p->nk; k++) {
        double *L  = s->chol + (size_t)k * n2 * n2 * 2;
        double  tr = 0.0, eps;

        for (i = 0; i < ns; i++) {
            int    ji = s->sub[i];
            tr += s->csdm[((size_t)k * n2 * n2 + (size_t)ji * n2 + (size_t)ji) * 2];
        }
        eps = p->load * tr / (double)ns;
        s->trace[k] = (tr + eps * ns) > 0.0 ? (double)ns / (tr + eps * ns) : 0.0;
        /* L L^H = C_L, column by column */
        for (j = 0; j < ns; j++) {
            int    jj  = s->sub[j];
            double djj = s->csdm[((size_t)k * n2 * n2 + (size_t)jj * n2 + (size_t)jj) * 2] + eps;

            for (m = 0; m < j; m++) {
                const double *ljm = L + ((size_t)j * n2 + (size_t)m) * 2;
                djj -= ljm[0] * ljm[0] + ljm[1] * ljm[1];
            }
            if (!(djj > 0.0)) return -1;
            djj = sqrt(djj);
            L[((size_t)j * n2 + (size_t)j) * 2]     = djj;
            L[((size_t)j * n2 + (size_t)j) * 2 + 1] = 0.0;
            for (i = j + 1; i < ns; i++) {
                int           ii = s->sub[i];
                const double *a  = s->csdm + ((size_t)k * n2 * n2 + (size_t)ii * n2 + (size_t)jj) * 2;
                double        re = a[0], im = a[1];
                double       *lij = L + ((size_t)i * n2 + (size_t)j) * 2;

                for (m = 0; m < j; m++) {
                    const double *lim = L + ((size_t)i * n2 + (size_t)m) * 2;
                    const double *ljm = L + ((size_t)j * n2 + (size_t)m) * 2;

                    /* L_im conj(L_jm) */
                    re -= lim[0] * ljm[0] + lim[1] * ljm[1];
                    im -= lim[1] * ljm[0] - lim[0] * ljm[1];
                }
                lij[0] = re / djj;
                lij[1] = im / djj;
            }
        }
    }
    return 0;
}

/* the beam at one steering: the phasors are in steer ([nk][ns]);
 * returns the panel value, the mean over bins */
static double beam_value(const arraybeam_plan *p, scratch *s, int ns)
{
    size_t n2  = (size_t)p->n2;
    double sum = 0.0;
    int    k, a, b;

    for (k = 0; k < p->nk; k++) {
        const double *e = s->steer + (size_t)k * n2 * 2;
        double        v = 0.0;

        if (p->est == ARRAYBEAM_BARTLETT) {
            double num = 0.0;

            if (!(s->den[k] > 0.0)) continue;
            for (a = 0; a < ns; a++) {
                int    j   = s->sub[a];
                double ear = e[2 * a], eai = e[2 * a + 1];

                for (b = a + 1; b < ns; b++) {
                    int           l = s->sub[b];
                    const double *c;
                    double        tr, ti;

                    if (!s->pair[(size_t)a * n2 + (size_t)b]) continue;
                    c  = s->csdm + ((size_t)k * n2 * n2 + (size_t)j * n2 + (size_t)l) * 2;
                    /* conj(e_a) C_jl e_b, twice its real part */
                    tr = c[0] * e[2 * b] - c[1] * e[2 * b + 1];
                    ti = c[0] * e[2 * b + 1] + c[1] * e[2 * b];
                    num += 2.0 * (ear * tr + eai * ti);
                }
            }
            v = num / s->den[k];
        } else {
            const double *L  = s->chol + (size_t)k * n2 * n2 * 2;
            double        q  = 0.0;
            int           i, m;

            /* y = L^{-1} e, then e^H C_L^{-1} e = |y|^2 */
            for (i = 0; i < ns; i++) {
                double re = e[2 * i], im = e[2 * i + 1];

                for (m = 0; m < i; m++) {
                    const double *lim = L + ((size_t)i * n2 + (size_t)m) * 2;

                    re -= lim[0] * s->yv[2 * m] - lim[1] * s->yv[2 * m + 1];
                    im -= lim[0] * s->yv[2 * m + 1] + lim[1] * s->yv[2 * m];
                }
                s->yv[2 * i]     = re / L[((size_t)i * n2 + (size_t)i) * 2];
                s->yv[2 * i + 1] = im / L[((size_t)i * n2 + (size_t)i) * 2];
                q += s->yv[2 * i] * s->yv[2 * i] + s->yv[2 * i + 1] * s->yv[2 * i + 1];
            }
            v = q > 0.0 ? s->trace[k] / q : 0.0;
        }
        sum += v;
    }
    return sum / (double)p->nk;
}

/* the plane-wave phasors of slowness (px, py) about (rx, ry) for the
 * subarray, by recurrence over the bins */
static void steer_plane(const arraybeam_plan *p, scratch *s, int ns,
                        double rx, double ry, double px, double py)
{
    size_t n2 = (size_t)p->n2;
    int    a, k;

    for (a = 0; a < ns; a++) {
        int    j   = s->sub[a];
        double tau = px * (p->xy[2 * j] - rx) + py * (p->xy[2 * j + 1] - ry);
        double ang = -2.0 * M_PI * p->df * tau;
        double zr  = cos(ang * p->kmin), zi = sin(ang * p->kmin);
        double sr  = cos(ang),           si = sin(ang);

        for (k = 0; k < p->nk; k++) {
            double *e = s->steer + ((size_t)k * n2 + (size_t)a) * 2;
            double  t;

            e[0] = zr; e[1] = zi;
            t  = zr * sr - zi * si;
            zi = zr * si + zi * sr;
            zr = t;
        }
    }
}

/* the point-source phasors from (sx, sy) under c(f) for the subarray */
static void steer_point(const arraybeam_plan *p, scratch *s, int ns,
                        double sx, double sy)
{
    size_t n2 = (size_t)p->n2;
    int    a, k;

    for (a = 0; a < ns; a++) {
        int    j = s->sub[a];
        double r = hypot(p->xy[2 * j] - sx, p->xy[2 * j + 1] - sy);

        for (k = 0; k < p->nk; k++) {
            double *e   = s->steer + ((size_t)k * n2 + (size_t)a) * 2;
            double  f   = (double)(p->kmin + k) * p->df;
            double  ang = -2.0 * M_PI * f * r / p->cf[k];

            e[0] = cos(ang); e[1] = sin(ang);
        }
    }
}

/* the subarray compacted to the receivers live somewhere in the
 * group; the pair table and denominators are rebuilt after */
static int compact_live(const arraybeam_plan *p, scratch *s, int ns)
{
    size_t n2 = (size_t)p->n2;
    int    a, m = 0;

    for (a = 0; a < ns; a++) {
        int j = s->sub[a];

        if (s->cnt[(size_t)j * n2 + (size_t)j] > 0) s->sub[m++] = j;
    }
    return m;
}

int arraybeam_cpu_run(const arraybeam_plan *p, float *panel, float *peaks,
                      float *srcmap, int64_t *nzero, char *msg, size_t msgn)
{
    scratch s;
    int     ng = arraybeam_ngroups(p), g, r, ix, iy, rc = 0;
    double  dp = 2.0 * p->pmax / (double)(p->np - 1);

    *nzero = 0;
    if (scratch_alloc(p, &s) != 0) {
        snprintf(msg, msgn, "out of memory");
        scratch_free(&s);
        return -1;
    }
    for (g = 0; g < ng; g++) {
        int wlo = p->stack ? 0 : g, whi = p->stack ? p->n3 : g + 1;

        if (group_csdm(p, &s, wlo, whi) != 0) {
            snprintf(msg, msgn, "the transform failed (out of memory)");
            rc = -1;
            goto done;
        }
        for (r = 0; r < p->nref; r++) {
            double  rx = p->refxy[2 * r], ry = p->refxy[2 * r + 1];
            float  *pan = panel + ((int64_t)r * ng + g) * p->np * p->np;
            float  *pk  = peaks + ((int64_t)g * p->nref + r) * ARRAYBEAM_PEAK_N;
            int     ns, nlive, bi = 0, i;
            int64_t npair;
            double  best = -INFINITY, bpx, bpy, ap;

            ns = subarray(p, &s, rx, ry);
            if (ns < 0) { snprintf(msg, msgn, "out of memory"); rc = -1; goto done; }
            ns    = compact_live(p, &s, ns);
            npair = pairs_of(p, &s, ns, &nlive);
            for (i = 0; i < ARRAYBEAM_PEAK_N; i++) pk[i] = 0.0f;
            pk[5] = (float)nlive;
            if (nlive < p->nmin || npair < 1 ||
                (p->est == ARRAYBEAM_CAPON && capon_factor(p, &s, ns) != 0)) {
                memset(pan, 0, (size_t)p->np * (size_t)p->np * sizeof *pan);
                (*nzero)++;
                continue;
            }
            for (iy = 0; iy < p->np; iy++) {
                double py = -p->pmax + iy * dp;

                for (ix = 0; ix < p->np; ix++) {
                    double px = -p->pmax + ix * dp, v;

                    steer_plane(p, &s, ns, rx, ry, px, py);
                    v = beam_value(p, &s, ns);
                    pan[(int64_t)iy * p->np + ix] = (float)v;
                    if (v > best) { best = v; bi = iy * p->np + ix; }
                }
            }
            bpx = -p->pmax + (bi % p->np) * dp;
            bpy = -p->pmax + (bi / p->np) * dp;
            ap  = hypot(bpx, bpy);
            pk[0] = (float)bpx;
            pk[1] = (float)bpy;
            pk[2] = ap > 0.0 ? (float)(1.0 / ap) : 0.0f;
            if (ap > 0.0) {
                double baz = atan2(-bpx, -bpy) * 180.0 / M_PI;

                if (baz < 0.0) baz += 360.0;
                if (baz >= 360.0) baz -= 360.0;
                pk[3] = (float)baz;
            }
            pk[4] = (float)best;
        }
        if (srcmap != NULL) {
            float *map = srcmap + (int64_t)g * p->sny * p->snx;
            int    ns, nlive, sx, sy, j;

            /* the point-source beam is the whole array's */
            for (j = 0; j < p->n2; j++) s.sub[j] = j;
            ns = compact_live(p, &s, p->n2);
            if (pairs_of(p, &s, ns, &nlive) < 1 || nlive < p->nmin ||
                (p->est == ARRAYBEAM_CAPON && capon_factor(p, &s, ns) != 0)) {
                memset(map, 0, (size_t)p->sny * (size_t)p->snx * sizeof *map);
                continue;
            }
            for (sy = 0; sy < p->sny; sy++)
                for (sx = 0; sx < p->snx; sx++) {
                    steer_point(p, &s, ns, p->sox + sx * p->sdx, p->soy + sy * p->sdy);
                    map[(int64_t)sy * p->snx + sx] = (float)beam_value(p, &s, ns);
                }
        }
    }
done:
    scratch_free(&s);
    return rc;
}
