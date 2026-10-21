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
#include <time.h>

#include "pocketfft/pocketfft.h"
#include "arraybeam.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int arraybeam_ngroups(const arraybeam_plan *p)
{
    return p->stack ? 1 : p->n3;
}

void arraybeam_live(const arraybeam_plan *p, int w, char *live)
{
    const float *win = p->data + (int64_t)w * p->n2 * p->n1;
    int j, i;

    for (j = 0; j < p->n2; j++) {
        const float *tr  = win + (int64_t)j * p->n1;
        int          fin = 1, nz = 0;

        for (i = 0; i < p->n1; i++) {
            if (!isfinite((double)tr[i])) { fin = 0; break; }
            if (tr[i] != 0.0f) nz = 1;
        }
        live[j] = (char)(fin && nz);
    }
}

static int compact_live(const arraybeam_plan *p, const int32_t *cnt, int *sub, int ns)
{
    size_t n2 = (size_t)p->n2;
    int    a, m = 0;

    for (a = 0; a < ns; a++)
        if (cnt[(size_t)sub[a] * n2 + (size_t)sub[a]] > 0) sub[m++] = sub[a];
    return m;
}

int arraybeam_whole(const arraybeam_plan *p, const int32_t *cnt, int *sub)
{
    int j;

    for (j = 0; j < p->n2; j++) sub[j] = j;
    return compact_live(p, cnt, sub, p->n2);
}

int arraybeam_subarray(const arraybeam_plan *p, const int32_t *cnt,
                       double rx, double ry, int *sub)
{
    int ns = 0, j;

    if (p->radius > 0.0) {
        for (j = 0; j < p->n2; j++)
            if (hypot(p->xy[2 * j] - rx, p->xy[2 * j + 1] - ry) <= p->radius)
                sub[ns++] = j;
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
            sub[ns++] = best;
        }
        free(taken);
    } else {
        for (j = 0; j < p->n2; j++) sub[ns++] = j;
    }
    return compact_live(p, cnt, sub, ns);
}

/* the complex cholesky factor of the loaded subarray matrix at one
 * bin, L in place of a ([ns][ns] re, im, lower part used); then its
 * inverse m = L^{-H} L^{-1}. -1 when a pivot is not positive */
static int capon_inverse(int ns, double *a, double *m, double *work)
{
    int i, j, k;

    /* L L^H = a, column by column, into the lower triangle of a */
    for (j = 0; j < ns; j++) {
        double djj = a[((size_t)j * (size_t)ns + (size_t)j) * 2];

        for (k = 0; k < j; k++) {
            const double *ljk = a + ((size_t)j * (size_t)ns + (size_t)k) * 2;
            djj -= ljk[0] * ljk[0] + ljk[1] * ljk[1];
        }
        if (!(djj > 0.0)) return -1;
        djj = sqrt(djj);
        a[((size_t)j * (size_t)ns + (size_t)j) * 2]     = djj;
        a[((size_t)j * (size_t)ns + (size_t)j) * 2 + 1] = 0.0;
        for (i = j + 1; i < ns; i++) {
            double *lij = a + ((size_t)i * (size_t)ns + (size_t)j) * 2;
            double  re  = lij[0], im = lij[1];

            for (k = 0; k < j; k++) {
                const double *lik = a + ((size_t)i * (size_t)ns + (size_t)k) * 2;
                const double *ljk = a + ((size_t)j * (size_t)ns + (size_t)k) * 2;

                re -= lik[0] * ljk[0] + lik[1] * ljk[1];   /* L_ik conj(L_jk) */
                im -= lik[1] * ljk[0] - lik[0] * ljk[1];
            }
            lij[0] = re / djj;
            lij[1] = im / djj;
        }
    }
    /* work = L^{-1}, lower triangular, by forward substitution on
     * the unit vectors */
    for (j = 0; j < ns; j++)
        for (i = 0; i < ns; i++) {
            double re = i == j ? 1.0 : 0.0, im = 0.0;
            double *w = work + ((size_t)i * (size_t)ns + (size_t)j) * 2;

            if (i < j) { w[0] = 0.0; w[1] = 0.0; continue; }
            for (k = j; k < i; k++) {
                const double *lik = a + ((size_t)i * (size_t)ns + (size_t)k) * 2;
                const double *wkj = work + ((size_t)k * (size_t)ns + (size_t)j) * 2;

                re -= lik[0] * wkj[0] - lik[1] * wkj[1];
                im -= lik[0] * wkj[1] + lik[1] * wkj[0];
            }
            w[0] = re / a[((size_t)i * (size_t)ns + (size_t)i) * 2];
            w[1] = im / a[((size_t)i * (size_t)ns + (size_t)i) * 2];
        }
    /* m = work^H work */
    for (i = 0; i < ns; i++)
        for (j = 0; j < ns; j++) {
            double re = 0.0, im = 0.0;

            for (k = (i > j ? i : j); k < ns; k++) {
                const double *wki = work + ((size_t)k * (size_t)ns + (size_t)i) * 2;
                const double *wkj = work + ((size_t)k * (size_t)ns + (size_t)j) * 2;

                re += wki[0] * wkj[0] + wki[1] * wkj[1];   /* conj(w_ki) w_kj */
                im += wki[0] * wkj[1] - wki[1] * wkj[0];
            }
            m[((size_t)i * (size_t)ns + (size_t)j) * 2]     = re;
            m[((size_t)i * (size_t)ns + (size_t)j) * 2 + 1] = im;
        }
    return 0;
}

int64_t arraybeam_matrix(const arraybeam_plan *p, const double *csdm,
                         const int32_t *cnt, const int *sub, int ns,
                         double *m, double *w, char *mask, int *nlive)
{
    size_t  n2 = (size_t)p->n2, nss = (size_t)ns * (size_t)ns;
    int64_t npair = 0;
    int     a, b, k;

    *nlive = ns;
    for (a = 0; a < ns; a++)
        for (b = 0; b < ns; b++) {
            int  j = sub[a], l = sub[b];
            char in = 0;

            if (p->est == ARRAYBEAM_CAPON) in = 1;
            else if (a != b && cnt[(size_t)j * n2 + (size_t)l] > 0) {
                double d = hypot(p->xy[2 * j] - p->xy[2 * l],
                                 p->xy[2 * j + 1] - p->xy[2 * l + 1]);
                in = (char)(p->dmax <= 0.0 || d <= p->dmax);
            }
            mask[(size_t)a * (size_t)ns + (size_t)b] = in;
            if (in && a < b) npair++;
        }
    if (p->est == ARRAYBEAM_BARTLETT && npair < 1) return 0;
    for (k = 0; k < p->nk; k++) {
        const double *ck = csdm + (size_t)k * n2 * n2 * 2;
        double       *mk = m + (size_t)k * nss * 2;
        double        den = 0.0, tr = 0.0, eps;

        for (a = 0; a < ns; a++)
            for (b = 0; b < ns; b++) {
                const double *c = ck + ((size_t)sub[a] * n2 + (size_t)sub[b]) * 2;
                double       *d = mk + ((size_t)a * (size_t)ns + (size_t)b) * 2;
                char          in = mask[(size_t)a * (size_t)ns + (size_t)b];

                d[0] = in ? c[0] : 0.0;
                d[1] = in ? c[1] : 0.0;
            }
        if (p->est == ARRAYBEAM_BARTLETT) {
            for (a = 0; a < ns; a++)
                for (b = 0; b < ns; b++)
                    if (mask[(size_t)a * (size_t)ns + (size_t)b])
                        den += sqrt(ck[((size_t)sub[a] * n2 + (size_t)sub[a]) * 2] *
                                    ck[((size_t)sub[b] * n2 + (size_t)sub[b]) * 2]);
            w[k] = den > 0.0 ? 1.0 / den : 0.0;
        } else {
            double *work = malloc(nss * 2 * sizeof *work);
            double *lw   = malloc(nss * 2 * sizeof *lw);

            if (work == NULL || lw == NULL) { free(work); free(lw); return -2; }
            for (a = 0; a < ns; a++) tr += mk[((size_t)a * (size_t)ns + (size_t)a) * 2];
            eps = p->load * tr / (double)ns;
            for (a = 0; a < ns; a++) mk[((size_t)a * (size_t)ns + (size_t)a) * 2] += eps;
            memcpy(lw, mk, nss * 2 * sizeof *lw);
            if (capon_inverse(ns, lw, mk, work) != 0) { free(work); free(lw); return -1; }
            free(work);
            free(lw);
            w[k] = (tr + eps * ns) > 0.0 ? (double)ns / (tr + eps * ns) : 0.0;
        }
    }
    return p->est == ARRAYBEAM_CAPON ? 1 : npair;
}

void arraybeam_progress(const arraybeam_plan *p, double done, int64_t total)
{
    static double t0 = -1.0, last = -1.0;
    struct timespec ts;
    double now, left;
    int    whole = fabs(done - floor(done + 0.5)) < 1e-9;

    if (p->progress == 0) return;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    now = (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
    if (t0 < 0.0 || done == 0.0) { t0 = now; last = -1.0; }
    /* a fraction of a beam is reported at most once a second, a
     * whole beam always */
    if (!whole && last >= 0.0 && now - last < 1.0) return;
    last = now;
    left = done > 0.0 ? (now - t0) * ((double)total - done) / done : 0.0;
    /* the updating line is padded, so a shorter estimate does not
     * leave the tail of a longer one behind the carriage return */
    fprintf(stderr, "%sarraybeam: %.*f of %lld beams, %.0f s elapsed, about %.0f s left%s%s",
            p->progress == 2 ? "\r" : "", whole ? 0 : 2, done, (long long)total,
            now - t0, left, p->progress == 2 ? "      " : "",
            p->progress == 2 ? (done >= (double)total ? "\n" : "") : "\n");
    fflush(stderr);
}

void arraybeam_peak(const arraybeam_plan *p, const float *pan, float *pk)
{
    double dp = 2.0 * p->pmax / (double)(p->np - 1), bpx, bpy, ap;
    float  best = pan[0];
    int    bi = 0, i;

    for (i = 1; i < p->np * p->np; i++)
        if (pan[i] > best) { best = pan[i]; bi = i; }
    bpx = -p->pmax + (bi % p->np) * dp;
    bpy = -p->pmax + (bi / p->np) * dp;
    ap  = hypot(bpx, bpy);
    pk[0] = (float)bpx;
    pk[1] = (float)bpy;
    pk[2] = ap > 0.0 ? (float)(1.0 / ap) : 0.0f;
    pk[3] = 0.0f;
    if (ap > 0.0) {
        double baz = atan2(-bpx, -bpy) * 180.0 / M_PI;

        if (baz < 0.0) baz += 360.0;
        if (baz >= 360.0) baz -= 360.0;
        if (baz == 0.0) baz = 0.0;          /* a peak due north is 0, never -0 */
        pk[3] = (float)baz;
    }
    pk[4] = best;
}

/* ---- the cpu backend ---------------------------------------------------- */

typedef struct {
    double   *csdm;     /* [nk][n2][n2] re, im */
    int32_t  *cnt;      /* [n2][n2] */
    double   *hc;       /* [n1] */
    double   *spec;     /* [n2][nk] re, im, one window */
    char     *live;     /* [n2] */
    int      *sub;      /* [n2] */
    double   *m;        /* [nk][ns][ns] re, im */
    double   *w;        /* [nk] */
    char     *mask;     /* [ns][ns] */
    double   *steer;    /* [nk][ns] re, im */
    rfft_plan plan;
} scratch;

static void scratch_free(scratch *s)
{
    free(s->csdm); free(s->cnt); free(s->hc); free(s->spec); free(s->live);
    free(s->sub); free(s->m); free(s->w); free(s->mask); free(s->steer);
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
    s->m     = malloc(nk * n2 * n2 * 2 * sizeof *s->m);
    s->w     = malloc(nk * sizeof *s->w);
    s->mask  = malloc(n2 * n2 * sizeof *s->mask);
    s->steer = malloc(nk * n2 * 2 * sizeof *s->steer);
    s->plan  = make_rfft_plan((size_t)p->n1);
    return (s->csdm == NULL || s->cnt == NULL || s->hc == NULL ||
            s->spec == NULL || s->live == NULL || s->sub == NULL ||
            s->m == NULL || s->w == NULL || s->mask == NULL ||
            s->steer == NULL || s->plan == NULL) ? -1 : 0;
}

/* the band spectra of one window, whitened under the plan; 0 on success */
static int window_spectra(const arraybeam_plan *p, scratch *s, int w)
{
    const float *win = p->data + (int64_t)w * p->n2 * p->n1;
    int j, i, k;

    arraybeam_live(p, w, s->live);
    for (j = 0; j < p->n2; j++) {
        const float *tr = win + (int64_t)j * p->n1;
        double      *sp = s->spec + (size_t)j * (size_t)p->nk * 2;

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

/* the CSDM of the group's windows wlo..whi-1; 0 on success */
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

                if (!s->live[l]) continue;
                s->cnt[j * n2 + l]++;
                for (k = 0; k < nk; k++) {
                    double *c = s->csdm + (k * n2 * n2 + j * n2 + l) * 2;

                    /* S_j conj(S_l) */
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

/* the beam at one steering (the phasors in steer, [nk][ns]): the
 * quadratic form q_k = Re(e^H m_k e) over the subarray's matrix,
 * w_k q_k under bartlett and w_k / q_k under capon, the mean over
 * bins */
static double beam_value(const arraybeam_plan *p, const scratch *s, int ns)
{
    size_t nss = (size_t)ns * (size_t)ns;
    double sum = 0.0;
    int    k, a, b;

    for (k = 0; k < p->nk; k++) {
        const double *e  = s->steer + (size_t)k * (size_t)ns * 2;
        const double *mk = s->m + (size_t)k * nss * 2;
        double        q  = 0.0;

        if (!(s->w[k] != 0.0)) continue;
        for (a = 0; a < ns; a++) {
            double ear = e[2 * a], eai = e[2 * a + 1];

            for (b = 0; b < ns; b++) {
                const double *c = mk + ((size_t)a * (size_t)ns + (size_t)b) * 2;
                double tr, ti;

                if (!s->mask[(size_t)a * (size_t)ns + (size_t)b]) continue;
                /* Re conj(e_a) m_ab e_b */
                tr = c[0] * e[2 * b] - c[1] * e[2 * b + 1];
                ti = c[0] * e[2 * b + 1] + c[1] * e[2 * b];
                q += ear * tr + eai * ti;
            }
        }
        /* bartlett is the weighted form; capon its weighted reciprocal */
        if (p->est == ARRAYBEAM_CAPON) sum += q > 0.0 ? s->w[k] / q : 0.0;
        else                           sum += s->w[k] * q;
    }
    return sum / (double)p->nk;
}

/* the plane-wave phasors of slowness (px, py) about (rx, ry) for the
 * subarray, by recurrence over the bins */
static void steer_plane(const arraybeam_plan *p, scratch *s, int ns,
                        double rx, double ry, double px, double py)
{
    int a, k;

    for (a = 0; a < ns; a++) {
        int    j   = s->sub[a];
        double tau = px * (p->xy[2 * j] - rx) + py * (p->xy[2 * j + 1] - ry);
        double ang = -2.0 * M_PI * p->df * tau;
        double zr  = cos(ang * p->kmin), zi = sin(ang * p->kmin);
        double sr  = cos(ang),           si = sin(ang);

        for (k = 0; k < p->nk; k++) {
            double *e = s->steer + ((size_t)k * (size_t)ns + (size_t)a) * 2;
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
    int a, k;

    for (a = 0; a < ns; a++) {
        int    j = s->sub[a];
        double r = hypot(p->xy[2 * j] - sx, p->xy[2 * j + 1] - sy);

        for (k = 0; k < p->nk; k++) {
            double *e   = s->steer + ((size_t)k * (size_t)ns + (size_t)a) * 2;
            double  f   = (double)(p->kmin + k) * p->df;
            double  ang = -2.0 * M_PI * f * r / p->cf[k];

            e[0] = cos(ang); e[1] = sin(ang);
        }
    }
}

int arraybeam_cpu_run(const arraybeam_plan *p, float *panel, float *peaks,
                      float *srcmap, int64_t *nzero, int64_t *nzmap,
                      int64_t *nfact, char *msg, size_t msgn)
{
    scratch s;
    int     ng = arraybeam_ngroups(p), g, r, ix, iy, rc = 0;
    double  dp = 2.0 * p->pmax / (double)(p->np - 1);

    int64_t total = (int64_t)ng * (p->nref + (srcmap != NULL)), done = 0;

    *nzero = 0;
    *nzmap = 0;
    *nfact = 0;
    arraybeam_progress(p, 0.0, total);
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
            int     ns, nlive = 0, i;
            int64_t npair = 0;

            ns = arraybeam_subarray(p, s.cnt, rx, ry, s.sub);
            if (ns < 0) { snprintf(msg, msgn, "out of memory"); rc = -1; goto done; }
            for (i = 0; i < ARRAYBEAM_PEAK_N; i++) pk[i] = 0.0f;
            pk[5] = (float)ns;
            if (ns >= p->nmin)
                npair = arraybeam_matrix(p, s.csdm, s.cnt, s.sub, ns, s.m, s.w, s.mask, &nlive);
            if (npair == -2) { snprintf(msg, msgn, "out of memory"); rc = -1; goto done; }
            if (ns < p->nmin || npair < 1) {
                memset(pan, 0, (size_t)p->np * (size_t)p->np * sizeof *pan);
                if (npair == -1) (*nfact)++;
                else             (*nzero)++;
                arraybeam_progress(p, (double)++done, total);
                continue;
            }
            for (iy = 0; iy < p->np; iy++) {
                double py = -p->pmax + iy * dp;

                for (ix = 0; ix < p->np; ix++) {
                    double px = -p->pmax + ix * dp;

                    steer_plane(p, &s, ns, rx, ry, px, py);
                    pan[(int64_t)iy * p->np + ix] = (float)beam_value(p, &s, ns);
                }
                if (iy + 1 < p->np)
                    arraybeam_progress(p, (double)done + (double)(iy + 1) / p->np, total);
            }
            arraybeam_peak(p, pan, pk);
            arraybeam_progress(p, (double)++done, total);
        }
        if (srcmap != NULL) {
            float  *map = srcmap + (int64_t)g * p->sny * p->snx;
            int     ns, nlive = 0, sx, sy;
            int64_t npair = 0;

            ns = arraybeam_whole(p, s.cnt, s.sub);
            if (ns >= p->nmin)
                npair = arraybeam_matrix(p, s.csdm, s.cnt, s.sub, ns, s.m, s.w, s.mask, &nlive);
            if (npair == -2) { snprintf(msg, msgn, "out of memory"); rc = -1; goto done; }
            if (ns < p->nmin || npair < 1) {
                memset(map, 0, (size_t)p->sny * (size_t)p->snx * sizeof *map);
                if (npair == -1) (*nfact)++;
                else             (*nzmap)++;
                arraybeam_progress(p, (double)++done, total);
                continue;
            }
            for (sy = 0; sy < p->sny; sy++)
                for (sx = 0; sx < p->snx; sx++) {
                    steer_point(p, &s, ns, p->sox + sx * p->sdx, p->soy + sy * p->sdy);
                    map[(int64_t)sy * p->snx + sx] = (float)beam_value(p, &s, ns);
                }
            arraybeam_progress(p, (double)++done, total);
        }
    }
done:
    scratch_free(&s);
    return rc;
}
