/* the arraybeam tool: Plane-wave and point-source beams from the cross-spectral matrix, whole-array and local.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, October 2026.
 * Updated December 2026.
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
#include <unistd.h>

#include "gb/file.h"
#include "fmt.h"
#include "gbcli.h"
#include "gbutil.h"
#include "tools.h"
#include "arraybeam.h"

static int fail_msg(const char *msg)
{
    fprintf(stderr, "arraybeam: %s\n", msg);
    return 1;
}

static const char *num(char *buf, double v)
{
    if (gb_fmt_double(buf, GB_NUM_MAX, v) < 0) snprintf(buf, GB_NUM_MAX, "?");
    return buf;
}

static int need_finite(const char *key, double v)
{
    char b[GB_NUM_MAX];

    if (isfinite(v)) return 0;
    fprintf(stderr, "arraybeam: %s=%s is not finite\n", key, num(b, v));
    return 1;
}

/* (int) of a double past int's range is undefined; saturate */
static int sat_int(double v)
{
    if (v >= 2147483647.0)    return 2147483647;
    if (!(v > -2147483648.0)) return -2147483647 - 1;
    return (int)v;
}

static int is_float(const gb_file *f)
{
    gb_format fm = gb_format_get(f);

    return fm == GB_NATIVE_FLOAT || fm == GB_XDR_FLOAT || fm == GB_ASCII_FLOAT;
}

/* a coordinate table, float n1 = 2 by n2 = count, read into doubles;
 * count is taken from the file when *count is 0 */
static double *read_xy(const char *path, const char *what, int *count,
                       gb_error *e, int *rc)
{
    gb_file *f = gb_open_read(path, e);
    float   *buf = NULL;
    double  *xy  = NULL;
    int      n, i;

    if (f == NULL) { *rc = gbcli_fail("arraybeam", e); return NULL; }
    n = gb_ndim(f) >= 2 ? gb_axis_get(f, 2).n : 1;
    if (*count > 0 && n != *count) {
        fprintf(stderr, "arraybeam: %s must be n1=2 by n2=%d\n", what, *count);
        *rc = 1;
        goto out;
    }
    if (gb_axis_get(f, 1).n != 2 || n < 1 || gb_size(f) != 2 * (int64_t)n) {
        fprintf(stderr, "arraybeam: %s must be n1=2 by n2=%d\n", what,
                *count > 0 ? *count : n);
        *rc = 1;
        goto out;
    }
    buf = malloc((size_t)n * 2 * sizeof *buf);
    xy  = malloc((size_t)n * 2 * sizeof *xy);
    if (buf == NULL || xy == NULL) { *rc = fail_msg("out of memory"); goto out; }
    if (gb_read_floats(f, buf, (size_t)n * 2, e) < 2 * n) {
        fprintf(stderr, "arraybeam: %s ended early\n", what);
        *rc = 1;
        goto out;
    }
    for (i = 0; i < 2 * n; i++) {
        xy[i] = buf[i];
        if (!isfinite(xy[i])) {
            fprintf(stderr, "arraybeam: %s holds a value that is not finite\n", what);
            *rc = 1;
            goto out;
        }
    }
    *count = n;
    free(buf);
    gb_close(f, e);
    return xy;
out:
    free(buf);
    free(xy);
    gb_close(f, e);
    return NULL;
}

/* the host memory a run holds, in bytes, each array counted as it is
 * allocated (the core's issue #180): this file's own (the input whole,
 * the panels, the peaks, the source maps, the coordinate and velocity
 * tables), the shared host core's (the factor and the inverse of
 * arraybeam_matrix under capon, at the whole array's size, the most a
 * subarray reaches; the flags of arraybeam_subarray under knear=),
 * and the scratch of the backend that runs: scratch_alloc in
 * arraybeam_cpu.c, or the host side of arraybeam_cuda_run in
 * arraybeam_cuda.cu when cuda is set. both backends hold the CSDM of
 * a group and the matrix the beam is a form of, nk by n2 by n2
 * complex doubles each, under either estimator. the transforms' own
 * plans are not counted, nor is the card's memory. an array added to
 * a backend is added here, and to the count of spec sect. 3. */
static int64_t host_need(const arraybeam_plan *p, int64_t total, int ng,
                         int nv, int cuda)
{
    const int64_t n1 = p->n1, n2 = p->n2, nk = p->nk, nn = n2 * n2;
    const int64_t npts = (int64_t)p->np * p->np;
    const int64_t nsrc = (int64_t)p->snx * p->sny;
    const int64_t nmax = npts > nsrc ? npts : nsrc;
    int64_t       need;

    need  = total * 4;                                          /* data */
    need += npts * ng * p->nref * 4;                            /* panel */
    need += (int64_t)ng * p->nref * ARRAYBEAM_PEAK_N * 4;       /* peaks */
    if (p->snx > 0) need += nsrc * ng * 4 + nk * 8;             /* srcmap, cf */
    need += (n2 + p->nref + nv) * 16;                           /* xy, refs, vtab */
    need += nk * nn * 16 * 2;                                   /* csdm, m */
    need += nn * 5;                                             /* cnt, mask */
    need += nk * 8 + n2 * 5;                                    /* w, live, sub */
    if (p->est == ARRAYBEAM_CAPON) need += nn * 16 * 2;         /* work, lw */
    if (p->knear > 0)              need += n2;                  /* taken */
    if (cuda) need += n1 * n2 * 8 + nmax * n2 * 8 + nmax * 8 + n2 * 16;    /* trd, dist, val, dx */
    else      need += n1 * 8 + nk * n2 * 16 * 2;                /* hc, spec, steer */
    return need;
}

int gb_tool_arraybeam(int argc, char **argv)
{
    gb_args        a;
    gb_error       e;
    gb_device      dev;
    gb_file       *in = NULL, *out = NULL, *pf = NULL, *sf = NULL;
    float         *data = NULL, *panel = NULL, *peaks = NULL, *srcmap = NULL;
    double        *xy = NULL, *refs = NULL, *vtab = NULL, *cf = NULL;
    arraybeam_plan p;
    gb_axis        ax1, ax, axw;
    const char    *rpath, *refpath, *vpath, *est, *ppath, *spath;
    double         fmin, fmax, vel, blo, bhi;
    int            nf, kmax, nref = 0, nv = 0, ng, k, cuda = 0, rc = 0;
    int64_t        total, budget, need, nzero = 0, nzmap = 0, nfact = 0;
    int            shp[3];
    char           msg[256];

    gb_error_clear(&e);
    if (gbcli_parse(&a, gb_tool_find("arraybeam"), argc, argv, &e) != 0) {
        gbcli_free(&a);
        return gbcli_fail("arraybeam", &e);
    }
    if (a.describe) {
        gbcli_describe(gb_tool_find("arraybeam"));
        gbcli_free(&a);
        return 0;
    }
    if (a.version) {
        printf("arraybeam %s\n", GB_VERSION);
        gbcli_free(&a);
        return 0;
    }
    if (gbcli_wants_usage(&a, argc)) {
        gbcli_usage(gb_tool_find("arraybeam"), a.help);
        rc = a.help ? 0 : 1;
        gbcli_free(&a);
        return rc;
    }

#ifdef GB_WITH_CUDA
    /* a card counts only when this build runs on it (the outside
     * review of 2026-12-01) */
    gbcli_device_probe = arraybeam_cuda_probe;
#endif
    if (gbcli_device_select(&a, &dev) != 0) { rc = 1; goto done; }

    memset(&p, 0, sizeof p);
    rpath    = gbcli_str  (&a, "recs",    NULL);
    refpath  = gbcli_str  (&a, "refs",    NULL);
    vpath    = gbcli_str  (&a, "vels",    NULL);
    ppath    = gbcli_str  (&a, "peakout", NULL);
    spath    = gbcli_str  (&a, "srcout",  NULL);
    est      = gbcli_str  (&a, "est",     "bartlett");
    p.np     = gbcli_int  (&a, "np",      51);
    fmin     = gbcli_float(&a, "fmin",    0.0);
    p.whiten = gbcli_bool (&a, "whiten",  0);
    p.stack  = gbcli_bool (&a, "stack",   0);
    p.load   = gbcli_float(&a, "load",    0.01);
    p.dmax   = gbcli_float(&a, "dmax",    0.0);
    p.radius = gbcli_float(&a, "radius",  0.0);
    p.knear  = gbcli_int  (&a, "knear",   0);
    p.nmin   = gbcli_int  (&a, "nmin",    3);
    p.snx    = gbcli_int  (&a, "snx",     0);
    p.sny    = gbcli_int  (&a, "sny",     0);
    p.sox    = gbcli_float(&a, "sox",     0.0);
    p.soy    = gbcli_float(&a, "soy",     0.0);
    p.sdx    = gbcli_float(&a, "sdx",     0.0);
    p.sdy    = gbcli_float(&a, "sdy",     0.0);
    vel      = gbcli_float(&a, "vel",     0.0);

    if (rpath == NULL) {
        rc = fail_msg("recs= must be given, the receiver coordinates");
        goto done;
    }
    if (!gbcli_has(&a, "pmax") || !(gbcli_float(&a, "pmax", 0.0) > 0.0)) {
        rc = fail_msg("pmax= must be given and positive, the slowness "
                      "half-width in s/m");
        goto done;
    }
    p.pmax = gbcli_float(&a, "pmax", 0.0);
    if (need_finite("pmax", p.pmax) || need_finite("fmin", fmin) ||
        need_finite("load", p.load) || need_finite("dmax", p.dmax) ||
        need_finite("radius", p.radius)) {
        rc = 1;
        goto done;
    }
    if (p.np < 3 || p.np % 2 == 0) {
        fprintf(stderr, "arraybeam: np=%d must be odd and at least 3, so "
                "the grid has a centre\n", p.np);
        rc = 1;
        goto done;
    }
    if (!(fmin >= 0.0)) {
        rc = fail_msg("fmin= must not be negative");
        goto done;
    }
    if (strcmp(est, "bartlett") == 0)   p.est = ARRAYBEAM_BARTLETT;
    else if (strcmp(est, "capon") == 0) p.est = ARRAYBEAM_CAPON;
    else {
        fprintf(stderr, "arraybeam: est=%s is not bartlett or capon\n", est);
        rc = 1;
        goto done;
    }
    if (p.est == ARRAYBEAM_CAPON && !(p.load > 0.0)) {
        rc = fail_msg("load= must be positive under est=capon");
        goto done;
    }
    if (p.est == ARRAYBEAM_CAPON && p.dmax > 0.0) {
        rc = fail_msg("dmax= applies to est=bartlett; capon inverts the "
                      "subarray's whole matrix (spec sect. 2.3)");
        goto done;
    }
    if (p.dmax < 0.0 || p.radius < 0.0 || p.knear < 0 || p.nmin < 1) {
        rc = fail_msg("dmax=, radius= and knear= must not be negative, and "
                      "nmin= must be at least 1");
        goto done;
    }
    if (p.radius > 0.0 && p.knear > 0) {
        rc = fail_msg("radius= and knear= are two ways to pick a subarray; "
                      "give one");
        goto done;
    }
    if ((p.radius > 0.0 || p.knear > 0) && refpath == NULL) {
        rc = fail_msg("radius= and knear= need refs=, the reference points");
        goto done;
    }
    if (p.snx > 0 || p.sny > 0 || spath != NULL) {
        if (p.snx < 1 || p.sny < 1 || !(p.sdx > 0.0) || !(p.sdy > 0.0) ||
            spath == NULL) {
            rc = fail_msg("a source grid needs snx=, sny=, sdx=, sdy= and "
                          "srcout=");
            goto done;
        }
        if (need_finite("sox", p.sox) || need_finite("soy", p.soy) ||
            need_finite("sdx", p.sdx) || need_finite("sdy", p.sdy)) {
            rc = 1;
            goto done;
        }
        if ((vel > 0.0) == (vpath != NULL)) {
            rc = fail_msg("a source grid needs vel= (a constant, m/s) or "
                          "vels= (a table of f then c), one of the two");
            goto done;
        }
    }

    in = gb_open_read(gbcli_input(&a, 0), &e);
    if (in == NULL) { rc = gbcli_fail("arraybeam", &e); goto done; }
    if (!is_float(in)) {
        rc = fail_msg("float data only; run dd first");
        goto done;
    }
    ax1   = gb_axis_get(in, 1);
    p.n1  = ax1.n;
    p.n2  = gb_ndim(in) >= 2 ? gb_axis_get(in, 2).n : 1;
    p.n3  = gb_ndim(in) >= 3 ? gb_axis_get(in, 3).n : 1;
    p.d1  = ax1.d;
    total = gb_size(in);
    shp[0] = p.n1; shp[1] = p.n2; shp[2] = p.n3;
    if (total < 0) {
        rc = fail_msg("the input's declared shape holds more samples than "
                      "int64 counts");
        goto done;
    }
    if (p.n1 < 2 || p.n2 < 2 || total != gb_shape_size(shp, 3)) {
        rc = fail_msg("the input needs time, receivers, and windows on axes "
                      "1 to 3, at least two samples and two receivers");
        goto done;
    }
    if (!(p.d1 > 0.0)) {
        rc = fail_msg("d1 must be positive");
        goto done;
    }
    p.df = 1.0 / ((double)p.n1 * p.d1);
    nf   = p.n1 / 2 + 1;
    fmax = gbcli_has(&a, "fmax") ? gbcli_float(&a, "fmax", 0.0) : 0.5 / p.d1;
    if (need_finite("fmax", fmax)) { rc = 1; goto done; }
    blo = ceil (fmin / p.df - 1e-9);
    bhi = floor(fmax / p.df + 1e-9);
    p.kmin = sat_int(blo);
    kmax   = sat_int(bhi);
    if (p.kmin < 0) p.kmin = 0;
    if (kmax > nf - 1) kmax = nf - 1;
    if (kmax < p.kmin) {
        rc = fail_msg("no frequency bin lies between fmin= and fmax=");
        goto done;
    }
    p.nk = kmax - p.kmin + 1;

    nref = 0;
    xy = read_xy(rpath, "recs=", &p.n2, &e, &rc);
    if (xy == NULL) goto done;
    if (refpath != NULL) {
        refs = read_xy(refpath, "refs=", &nref, &e, &rc);
        if (refs == NULL) goto done;
    } else {
        int j;

        refs = calloc(2, sizeof *refs);
        if (refs == NULL) { rc = fail_msg("out of memory"); goto done; }
        for (j = 0; j < p.n2; j++) { refs[0] += xy[2 * j]; refs[1] += xy[2 * j + 1]; }
        refs[0] /= p.n2; refs[1] /= p.n2;
        nref = 1;
    }
    p.nref  = nref;
    p.refxy = refs;
    p.xy    = xy;

    /* the phase-velocity law per bin, for the point-source beam */
    if (p.snx > 0) {
        cf = malloc((size_t)p.nk * sizeof *cf);
        if (cf == NULL) { rc = fail_msg("out of memory"); goto done; }
        if (vpath != NULL) {
            int i;

            vtab = read_xy(vpath, "vels=", &nv, &e, &rc);
            if (vtab == NULL) goto done;
            for (i = 0; i < nv; i++) {
                if (!(vtab[2 * i + 1] > 0.0)) {
                    rc = fail_msg("vels= holds a velocity that is not positive");
                    goto done;
                }
                if (i > 0 && !(vtab[2 * i] > vtab[2 * i - 2])) {
                    rc = fail_msg("vels= must rise in frequency");
                    goto done;
                }
            }
            for (k = 0; k < p.nk; k++) {
                double f = (double)(p.kmin + k) * p.df;

                if (f <= vtab[0])                cf[k] = vtab[1];
                else if (f >= vtab[2 * nv - 2])  cf[k] = vtab[2 * nv - 1];
                else {
                    for (i = 1; i < nv; i++)
                        if (f <= vtab[2 * i]) break;
                    cf[k] = vtab[2 * i - 1] + (vtab[2 * i + 1] - vtab[2 * i - 1]) *
                            (f - vtab[2 * i - 2]) / (vtab[2 * i] - vtab[2 * i - 2]);
                }
            }
        } else {
            if (need_finite("vel", vel)) { rc = 1; goto done; }
            for (k = 0; k < p.nk; k++) cf[k] = vel;
        }
        p.cf = cf;
    }

    ng     = arraybeam_ngroups(&p);
    budget = gbcli_mem_budget(&a, "arraybeam");
    if (budget < 0) { rc = 1; goto done; }
#ifdef GB_WITH_CUDA
    cuda = dev == GB_DEVICE_CUDA;
#endif
    need = host_need(&p, total, ng, nv, cuda);
    if (need > budget) {
        fprintf(stderr, "arraybeam: the input held whole, the %d by %d "
                "CSDM over %d bins and the matrix the beam is formed from "
                "need %.1f GB of host memory, past the %.1f GB mem= allows; "
                "cut the band, window fewer receivers or windows, or raise "
                "mem=\n", p.n2, p.n2, p.nk,
                (double)need / 1073741824.0, (double)budget / 1073741824.0);
        rc = 1;
        goto done;
    }
    data  = malloc((size_t)total * sizeof *data);
    panel = malloc((size_t)p.np * (size_t)p.np * (size_t)ng * (size_t)nref * sizeof *panel);
    peaks = malloc((size_t)ng * (size_t)nref * ARRAYBEAM_PEAK_N * sizeof *peaks);
    if (p.snx > 0)
        srcmap = malloc((size_t)p.snx * (size_t)p.sny * (size_t)ng * sizeof *srcmap);
    if (data == NULL || panel == NULL || peaks == NULL ||
        (p.snx > 0 && srcmap == NULL)) {
        rc = fail_msg("out of memory");
        goto done;
    }
    {
        ssize_t got = gb_read_floats(in, data, (size_t)total, &e);

        if (got < 0) { rc = gbcli_fail("arraybeam", &e); goto done; }
        if (got < (ssize_t)total) {
            rc = fail_msg("the input ended early");
            goto done;
        }
    }
    p.data = data;
    /* progress: lines under verbose=, one updating line when stderr is
     * a terminal, nothing otherwise */
    p.progress = a.verbose ? 1 : (isatty(2) ? 2 : 0);

#ifdef GB_WITH_CUDA
    if (dev == GB_DEVICE_CUDA)
        k = arraybeam_cuda_run(&p, panel, peaks, srcmap, &nzero, &nzmap, &nfact, msg, sizeof msg);
    else
#endif
        k = arraybeam_cpu_run(&p, panel, peaks, srcmap, &nzero, &nzmap, &nfact, msg, sizeof msg);
    (void)dev;
    if (k != 0) {
        rc = fail_msg(msg);
        goto done;
    }
    if (nzero > 0)
        fprintf(stderr, "arraybeam: %lld reference point%s written as zeros, "
                "fewer than nmin=%d live receivers or no entering pair\n",
                (long long)nzero, nzero == 1 ? "" : "s", p.nmin);
    if (nzmap > 0)
        fprintf(stderr, "arraybeam: %lld source map%s written as zeros, "
                "fewer than nmin=%d live receivers or no entering pair\n",
                (long long)nzmap, nzmap == 1 ? "" : "s", p.nmin);
    /* a numerical failure is its own cause, never the nmin one (the
     * 2026-10-15 review, M4) */
    if (nfact > 0)
        fprintf(stderr, "arraybeam: %lld beam%s written as zeros, capon's "
                "factor failed: the loaded matrix is singular, as a band "
                "bin with no energy across the subarray makes it\n",
                (long long)nfact, nfact == 1 ? "" : "s");

    /* the window axis of every output is the input's, so a beam keeps
     * the place of its window; under stack= the one sample starts at
     * the input's origin and spans its windows. an input with no axis
     * 3 is one window at zero, and "Window" names an axis the input
     * left unnamed. */
    axw.n = ng; axw.d = 1.0; axw.o = 0.0; axw.label = "Window"; axw.unit = NULL;
    if (gb_ndim(in) >= 3) {
        const gb_axis ax3 = gb_axis_get(in, 3);

        axw.o = ax3.o;
        axw.d = (p.stack && p.n3 > 1) ? gb_snap(ax3.d * (double)p.n3) : ax3.d;
        if (ax3.label != NULL && ax3.label[0] != '\0') axw.label = ax3.label;
        if (ax3.unit  != NULL && ax3.unit[0]  != '\0') axw.unit  = ax3.unit;
    }

    out = gbcli_open_output(&a, 1, &e);
    if (out == NULL) { rc = gbcli_fail("arraybeam", &e); goto done; }
    if (gbcli_stamp(out, gb_tool_find("arraybeam"), &a, 1, &e) != 0 ||
        gb_copy_meta(in, out, &e) != 0) {
        rc = gbcli_fail("arraybeam", &e);
        goto done;
    }
    {
        double dp = 2.0 * p.pmax / (double)(p.np - 1);

        ax.n = p.np; ax.d = gb_snap(dp); ax.o = gb_snap(-p.pmax);
        ax.label = "px"; ax.unit = "s/m";
        if (gb_axis_set(out, 1, ax, &e) != 0) { rc = gbcli_fail("arraybeam", &e); goto done; }
        ax.label = "py";
        if (gb_axis_set(out, 2, ax, &e) != 0) { rc = gbcli_fail("arraybeam", &e); goto done; }
        if (gb_axis_set(out, 3, axw, &e) != 0) { rc = gbcli_fail("arraybeam", &e); goto done; }
        ax.n = nref; ax.d = 1.0; ax.o = 0.0; ax.label = "Reference"; ax.unit = NULL;
        /* which way p points goes with the panel, as beamsteer's does,
         * so that a reader does not assume it (surface-wave D6) */
        if (gb_axis_set(out, 4, ax, &e) != 0 ||
            gb_put_string(out, "arraybeam_slowness", "propagation", &e) != 0 ||
            gb_put_string(out, "arraybeam_est", est, &e) != 0 ||
            gb_put_int(out, "arraybeam_whiten", p.whiten, &e) != 0 ||
            gb_put_float(out, "arraybeam_dmax", p.dmax, &e) != 0 ||
            gb_write_floats(out, panel, (size_t)p.np * (size_t)p.np * (size_t)ng * (size_t)nref, &e) < 0) {
            rc = gbcli_fail("arraybeam", &e);
            goto done;
        }
    }
    if (ppath != NULL) {
        pf = gb_open_write(ppath, &e);
        if (pf == NULL) { rc = gbcli_fail("arraybeam", &e); goto done; }
        ax.n = ARRAYBEAM_PEAK_N; ax.d = 1.0; ax.o = 0.0; ax.label = "Peak"; ax.unit = NULL;
        if (gbcli_stamp(pf, gb_tool_find("arraybeam"), &a, 1, &e) != 0 ||
            gb_format_set(pf, GB_NATIVE_FLOAT, &e) != 0 ||
            gb_axis_set(pf, 1, ax, &e) != 0) {
            rc = gbcli_fail("arraybeam", &e);
            goto done;
        }
        ax.n = nref; ax.label = "Reference";
        if (gb_axis_set(pf, 2, ax, &e) != 0) { rc = gbcli_fail("arraybeam", &e); goto done; }
        /* the peaks carry p's direction and the way baz is counted,
         * clockwise from north (+y), of the direction the wave comes
         * from (surface-wave D6) */
        if (gb_axis_set(pf, 3, axw, &e) != 0 ||
            gb_put_string(pf, "arraybeam_peak", "px,py,vapp,baz,power,nlive", &e) != 0 ||
            gb_put_string(pf, "arraybeam_slowness", "propagation", &e) != 0 ||
            gb_put_string(pf, "arraybeam_baz", "clockwise", &e) != 0 ||
            gb_write_floats(pf, peaks, (size_t)ng * (size_t)nref * ARRAYBEAM_PEAK_N, &e) < 0) {
            rc = gbcli_fail("arraybeam", &e);
            goto done;
        }
    }
    if (spath != NULL) {
        sf = gb_open_write(spath, &e);
        if (sf == NULL) { rc = gbcli_fail("arraybeam", &e); goto done; }
        ax.n = p.snx; ax.d = gb_snap(p.sdx); ax.o = gb_snap(p.sox); ax.label = "x"; ax.unit = "m";
        if (gbcli_stamp(sf, gb_tool_find("arraybeam"), &a, 1, &e) != 0 ||
            gb_format_set(sf, GB_NATIVE_FLOAT, &e) != 0 ||
            gb_axis_set(sf, 1, ax, &e) != 0) {
            rc = gbcli_fail("arraybeam", &e);
            goto done;
        }
        ax.n = p.sny; ax.d = gb_snap(p.sdy); ax.o = gb_snap(p.soy); ax.label = "y";
        if (gb_axis_set(sf, 2, ax, &e) != 0) { rc = gbcli_fail("arraybeam", &e); goto done; }
        if (gb_axis_set(sf, 3, axw, &e) != 0 ||
            gb_put_string(sf, "arraybeam_est", est, &e) != 0 ||
            gb_write_floats(sf, srcmap, (size_t)p.snx * (size_t)p.sny * (size_t)ng, &e) < 0) {
            rc = gbcli_fail("arraybeam", &e);
            goto done;
        }
    }

done:
    free(data);
    free(panel);
    free(peaks);
    free(srcmap);
    free(xy);
    free(refs);
    free(vtab);
    free(cf);
    gb_close(in, &e);
    if (rc != 0) { gb_discard(out); gb_discard(pf); gb_discard(sf); }
    gb_close(pf, &e);
    gb_close(sf, &e);
    if (gb_close(out, &e) != 0 && rc == 0) rc = gbcli_fail("arraybeam", &e);
    gbcli_free(&a);
    return rc;
}
