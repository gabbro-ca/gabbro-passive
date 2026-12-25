/* the xcorr tool: ambient-noise cross-correlation, stacked over windows.
 *
 * Written by Aaron Girard, Center for Wave Phenomena,
 * Colorado School of Mines, September 2026.
 * Updated December 2026.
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

/* the shared half of docs/specs/xcorr-v1.md's one tool: parsing,
 * validation, the decon reference, the master batches, the placing
 * of every row (and the involution fill), and the output. the stack
 * over windows is a backend call (xcorr.h) per batch: the cpu
 * backend is the reference the cpu/gpu agreement gate holds the
 * cuda backend to, and the path a machine without a card runs. a
 * backend accumulates in double (cpu) or float32 widened to double
 * (cuda) and hands rows over as double; the output is
 * float32/complex64 like the inputs.
 *
 * memory (spec sect. 7, the 2026-09-17 addendum): the masters are
 * cut into batches sized to the backend's memory, each a pass over
 * the input, and the host holds the product alone: in memory when
 * mem= has room for it, else each trace written at its place in the
 * output file as its row arrives. nothing here scales with masters
 * times receivers times frequencies in double.
 *
 * layout of the output, one linear rule:
 * ((block * nm + master) * nr + receiver) * n1 + sample,
 * which is exactly the output's axis order (1 = frequency or lag,
 * 2 = receiver, 3 = master, 4 = block). */

#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gb/file.h"
#include "fmt.h"
#include "gbcli.h"
#include "gbutil.h"
#include "pocketfft/pocketfft.h"
#include "tools.h"
#include "xcorr.h"

#define PI 3.14159265358979323846

static int fail_msg(const char *msg)
{
    fprintf(stderr, "xcorr: %s\n", msg);
    return 1;
}

/* a number for a message, through the header formatter: positional,
 * never an exponent. */
static const char *num(char *buf, double v)
{
    if (gb_fmt_double(buf, GB_NUM_MAX, v) < 0) snprintf(buf, GB_NUM_MAX, "?");
    return buf;
}

static const char *numf(char *buf, float v)
{
    if (gb_fmt_float(buf, GB_NUM_MAX, v) < 0) snprintf(buf, GB_NUM_MAX, "?");
    return buf;
}

/* the reader the backends call: one window, every component, from
 * the input files in order; window 0 after the first pass rewinds
 * them. a failure is recorded here so main can report it through
 * the core's error path or its own. */
typedef struct {
    gb_file  **in;
    int        ncomp;
    int64_t    slabn;
    gb_error  *e;
    int        short_read;
    int        passes;
    int        nr, nfreq;
    long long  nbad;           /* station windows left out, first pass */
} reader_ctx;

/* a station's spectra in one window are left out, every component
 * read as zeros, when any of their samples is not finite (issue
 * #25): a nan, from a gap filled with fill=nan or from another
 * program, would reach every pair of that station, and through the
 * reference power every pair of all. bad, when given, marks each
 * station. returns the stations left out. */
static int drop_nonfinite(gb_complex *slab, int ncomp, int64_t slabn,
                          int nr, int nfreq, unsigned char *bad)
{
    int s, c, f, n = 0;

    for (s = 0; s < nr; s++) {
        int no = 0;

        for (c = 0; c < ncomp && !no; c++) {
            const gb_complex *x = slab + (int64_t)c * slabn +
                                  (int64_t)s * nfreq;

            for (f = 0; f < nfreq && !no; f++)
                no = !isfinite(x[f].re) || !isfinite(x[f].im);
        }
        if (bad != NULL) bad[s] = (unsigned char)no;
        if (!no) continue;
        n++;
        for (c = 0; c < ncomp; c++)
            memset(slab + (int64_t)c * slabn + (int64_t)s * nfreq, 0,
                   (size_t)nfreq * sizeof *slab);
    }
    return n;
}

static int read_window(void *vctx, int w, gb_complex *slab)
{
    reader_ctx *ctx = vctx;
    int         c, n;

    if (w == 0 && ctx->passes++ > 0) {
        for (c = 0; c < ctx->ncomp; c++)
            if (gb_seek(ctx->in[c], 0, GB_SEEK_SET, ctx->e) != 0) return -1;
    }
    for (c = 0; c < ctx->ncomp; c++) {
        ssize_t got = gb_read_complex(ctx->in[c],
                                      slab + (int64_t)c * ctx->slabn,
                                      (size_t)ctx->slabn, ctx->e);

        if (got < (ssize_t)ctx->slabn) {
            if (got >= 0) ctx->short_read = 1;
            return -1;
        }
    }
    n = drop_nonfinite(slab, ctx->ncomp, ctx->slabn, ctx->nr, ctx->nfreq,
                       NULL);
    if (ctx->passes == 1) ctx->nbad += n;
    return 0;
}

/* the product: every trace of the output, addressed by (block,
 * master, receiver). held in memory when the budget has room, else
 * placed in the output file by seek as it arrives. */
typedef struct {
    gb_file       *out;
    gb_error      *e;
    unsigned char *mem;        /* [nblocks][nm][nr] traces, or NULL   */
    unsigned char *rowbuf;     /* [nr] traces, one row's direct run   */
    unsigned char *one;        /* one trace, the involution's         */
    int            timedom, ncomp, nm, nr, nfreq;
    int            ntime, nlag, lmax, sym_on, rotate;
    const int32_t *masters;
    int64_t        tlen;       /* elements per trace: nlag or nfreq   */
    size_t         tbytes;     /* bytes per trace                     */
    double        *hc;         /* [ntime] halfcomplex scratch         */
    rfft_plan      plan;
} product;

static int put_run(product *pr, int b, int mi, int r0, int cnt,
                   const void *buf)
{
    const int64_t pos = ((int64_t)b * pr->nm + mi) * pr->nr + r0;
    ssize_t       put;

    if (pr->mem != NULL) {
        memcpy(pr->mem + (size_t)pos * pr->tbytes, buf,
               (size_t)cnt * pr->tbytes);
        return 0;
    }
    if (gb_seek(pr->out, pos * pr->tlen, GB_SEEK_SET, pr->e) != 0) return -1;
    if (pr->timedom)
        put = gb_write_floats(pr->out, (const float *)buf,
                              (size_t)(cnt * pr->tlen), pr->e);
    else
        put = gb_write_complex(pr->out, (const gb_complex *)buf,
                               (size_t)(cnt * pr->tlen), pr->e);
    return put < 0 ? -1 : 0;
}

/* one trace of a row to its output form: the inverse transform to
 * lags (the half spectrum packed into pocketfft's halfcomplex order,
 * the 1/n the fft1 convention leaves to the backward direction), or
 * the spectrum narrowed to complex64. */
static int trace_out(product *pr, const double *src, unsigned char *dst)
{
    int f, l;

    if (!pr->timedom) {
        gb_complex *c = (gb_complex *)dst;

        for (f = 0; f < pr->nfreq; f++) {
            c[f].re = (float)src[2 * f];
            c[f].im = (float)src[2 * f + 1];
        }
        return 0;
    }
    pr->hc[0] = src[0];
    for (f = 1; f < pr->nfreq; f++) {
        if (2 * f == pr->ntime) {
            pr->hc[pr->ntime - 1] = src[2 * f];
        } else {
            pr->hc[2 * f - 1] = src[2 * f];
            pr->hc[2 * f]     = src[2 * f + 1];
        }
    }
    if (rfft_backward(pr->plan, pr->hc, 1.0 / pr->ntime) != 0) return -1;
    for (l = -pr->lmax; l <= pr->lmax; l++)
        ((float *)dst)[l + pr->lmax] =
            (float)pr->hc[(l + pr->ntime) % pr->ntime];
    return 0;
}

/* the sink: a row of block b at master slot mi lands at its place,
 * and under the shortcut also fills what the involution gives (spec
 * sect. 4): C_ij(m, r) = (-1)^h conj(C_ji(r, m)) for r < m, which is
 * this row's receiver r > m turned into master r's row of the
 * transposed block. a conjugate in frequency is a reversal in lag.
 * the shortcut runs on the full master set, so slot and receiver
 * index agree. */
static int row_sink(void *vctx, int b, int mi, const double *row)
{
    product      *pr = vctx;
    const int     m  = pr->masters[mi];
    const int     r0 = pr->sym_on ? m : 0;
    const int     tb = (b % pr->ncomp) * pr->ncomp + b / pr->ncomp;
    const double  sg = xcorr_swap_sign(pr->rotate, b / pr->ncomp,
                                       b % pr->ncomp);
    int           r, k;

    for (r = r0; r < pr->nr; r++) {
        unsigned char *dst = pr->rowbuf + (size_t)r * pr->tbytes;

        if (trace_out(pr, row + 2 * (int64_t)r * pr->nfreq, dst) != 0) {
            gb_error_set(pr->e, GB_E_IO, "the inverse transform failed "
                         "(out of memory)");
            return -1;
        }
        if (!pr->sym_on || r == m) continue;
        if (pr->timedom) {
            const float *s = (const float *)dst;
            float       *d = (float *)pr->one;

            for (k = 0; k < pr->nlag; k++)
                d[k] = (float)sg * s[pr->nlag - 1 - k];
        } else {
            const gb_complex *s = (const gb_complex *)dst;
            gb_complex       *d = (gb_complex *)pr->one;

            for (k = 0; k < pr->nfreq; k++) {
                d[k].re = (float)sg * s[k].re;
                d[k].im = (float)-sg * s[k].im;
            }
        }
        if (put_run(pr, tb, r, m, 1, pr->one) != 0) return -1;
    }
    return put_run(pr, b, mi, r0, pr->nr - r0,
                   pr->rowbuf + (size_t)r0 * pr->tbytes);
}

static const char *comp_name(int c, int rotate, int ncomp)
{
    static const char *raw[] = { "N", "E", "Z", "P" };
    static const char *rot[] = { "R", "T", "Z", "P" };

    if (ncomp == 1) return "";
    return rotate ? rot[c] : raw[c];
}

int gb_tool_xcorr(int argc, char **argv)
{
    gb_args         a;
    gb_error        e;
    gb_device       dev;
    gb_file        *in[4]  = { NULL, NULL, NULL, NULL };
    gb_file        *rf     = NULL;
    gb_file        *mf     = NULL;
    gb_file        *out    = NULL;
    gb_file        *rout   = NULL;
    gb_complex     *slab   = NULL;   /* one window, the reference pass */
    double         *pref   = NULL;   /* mean master power, [comp][freq] */
    unsigned char  *bad    = NULL;   /* [nr] stations left out, a window */
    int64_t         ngood  = 0;      /* master windows in the mean   */
    float          *coords = NULL;
    int32_t        *masters = NULL;
    double         *ss     = NULL;   /* rms partials, [nwin]          */
    float          *rmscurve = NULL;
    gb_axis         ax1, ax2, axm, axb;
    const gb_tool  *self;
    xcorr_plan      xp;
    reader_ctx      rctx;
    product         pr;
    char            blocks[64];
    char            msg[128];
    char            nbx[GB_NUM_MAX], nby[GB_NUM_MAX];
    int             ncomp, nfreq, nr, nwin, nm, nblocks;
    int             rotate, decon, norm, sym, rms, timedom, full_masters;
    int             sym_on, ntime = 0, nlag = 0, lmax = 0;
    int             cap, nbatch, m0;
    double          eps, dth, maxlag, dt = 0.0;
    int64_t         slabn, budget, left, prodn, prodb, oelem;
    int             shp[4];
    int             c, b, f, w, mi, ra, rb, rc = 0;
    ssize_t         got;
    const char     *normv;

    memset(&pr, 0, sizeof pr);
    gb_error_clear(&e);
    self = gb_tool_find("xcorr");
    if (gbcli_parse(&a, self, argc, argv, &e) != 0) {
        gbcli_free(&a);
        return gbcli_fail("xcorr", &e);
    }
    if (a.describe) { gbcli_describe(self); gbcli_free(&a); return 0; }
    if (a.version) {
        printf("xcorr %s\n", GB_VERSION);
        gbcli_free(&a);
        return 0;
    }
    if (gbcli_wants_usage(&a, argc)) {
        gbcli_usage(self, a.help);
        rc = a.help ? 0 : 1;
        gbcli_free(&a);
        return rc;
    }
#ifdef GB_WITH_CUDA
    /* a card counts only when this build runs on it (the outside
     * review of 2026-12-01) */
    gbcli_device_probe = xcorr_cuda_probe;
#endif
    if (gbcli_device_select(&a, &dev) != 0) {
        gbcli_free(&a);
        return 1;
    }
    /* the selection above carries the fallback notice and the
     * device=cuda refusal; dev picks the backend below. */
    budget = gbcli_mem_budget(&a, "xcorr");
    if (budget < 0) { gbcli_free(&a); return 1; }

    /* every positional is a component cube, the core's grammar for
     * variable-input tools (cat, add): the output is out=, -o, or
     * stdout, never a positional. */
    ncomp = gbcli_ninput(&a);
    if (ncomp != 1 && ncomp != 3 && ncomp != 4) {
        rc = fail_msg("one, three (N E Z), or four (N E Z P) input "
                      "cubes; the component count is the input count");
        goto done;
    }
    nblocks = ncomp * ncomp;

    for (c = 0; c < ncomp; c++) {
        in[c] = gb_open_read(gbcli_input(&a, c), &e);
        if (in[c] == NULL) { rc = gbcli_fail("xcorr", &e); goto done; }
        if (gb_format_get(in[c]) != GB_NATIVE_COMPLEX) {
            rc = fail_msg("the inputs are not complex windowed "
                          "spectra; run fft1 over the windows first");
            goto done;
        }
    }

    ax1   = gb_axis_get(in[0], 1);
    ax2   = gb_axis_get(in[0], 2);
    nfreq = ax1.n;
    nr    = ax2.n;
    nwin  = gb_axis_get(in[0], 3).n;
    /* the shape by the core's checked product: gb_size is -1 when the
     * declared shape overflows int64, which a pipe cannot be measured
     * against */
    shp[0] = nfreq;
    shp[1] = nr;
    shp[2] = nwin;
    if (gb_size(in[0]) < 0) {
        rc = fail_msg("the input's declared shape holds more elements "
                      "than int64 counts");
        goto done;
    }
    if (nfreq < 1 || nr < 1 || nwin < 1 ||
        gb_size(in[0]) != gb_shape_size(shp, 3)) {
        rc = fail_msg("the input is frequency, receiver, window and "
                      "nothing else; window or transp it into shape");
        goto done;
    }
    for (c = 1; c < ncomp; c++) {
        gb_axis b1 = gb_axis_get(in[c], 1);

        if (gb_size(in[c]) != gb_size(in[0]) ||
            b1.n != nfreq || gb_axis_get(in[c], 2).n != nr ||
            b1.d != ax1.d || b1.o != ax1.o) {
            rc = fail_msg("every component cube must match the first "
                          "in shape and frequency axis");
            goto done;
        }
    }

    rotate = gbcli_bool(&a, "rotate", 0);
    dth    = gbcli_float(&a, "dtheta", 0.0) * PI / 180.0;
    decon  = gbcli_bool(&a, "decon", 0);
    normv  = gbcli_str(&a, "norm", NULL);
    eps    = gbcli_float(&a, "eps", 1e-4);
    /* the normalization (spec sect. 3): norm= names it, and decon=y
     * stays the older spelling of norm=decon, so the two may only
     * agree. the ruling of 2026-09-26 renamed norm=coherency to what
     * it builds, norm=whiten, and the old name is refused by name. */
    if (normv == NULL)                     norm = decon ? XCORR_NORM_DECON
                                                        : XCORR_NORM_NONE;
    else if (strcmp(normv, "none") == 0)   norm = XCORR_NORM_NONE;
    else if (strcmp(normv, "decon") == 0)  norm = XCORR_NORM_DECON;
    else if (strcmp(normv, "whiten") == 0) norm = XCORR_NORM_WHITEN;
    else if (strcmp(normv, "coherency") == 0) {
        rc = fail_msg("norm=coherency is now norm=whiten: it whitens "
                      "each window, which is not the ensemble coherency "
                      "of Prieto and others (2009)");
        goto done;
    } else {
        rc = fail_msg("norm= is none, decon, or whiten");
        goto done;
    }
    if (decon && norm != XCORR_NORM_DECON) {
        rc = fail_msg("decon=y is norm=decon; it cannot sit beside "
                      "another norm=");
        goto done;
    }
    decon = norm == XCORR_NORM_DECON;
    sym    = gbcli_bool(&a, "sym", 1);
    rms    = gbcli_bool(&a, "rms", 0);
    timedom = strcmp(gbcli_str(&a, "domain", "freq"), "time") == 0;
    if (!timedom && strcmp(gbcli_str(&a, "domain", "freq"), "freq") != 0) {
        rc = fail_msg("domain= is freq or time");
        goto done;
    }
    if (rotate && ncomp < 3) {
        rc = fail_msg("rotate=y needs the three-component inputs");
        goto done;
    }
    if (norm != XCORR_NORM_NONE && !(eps > 0.0)) {
        rc = fail_msg("norm=decon and norm=whiten need eps= above zero");
        goto done;
    }
    if (rms && gbcli_str(&a, "rmsout", NULL) == NULL) {
        rc = fail_msg("rms=y writes the curve to rmsout=; name it");
        goto done;
    }

    /* the masters: a 0-based index file, or every receiver. */
    masters = malloc((size_t)nr * sizeof *masters);
    if (masters == NULL) { rc = fail_msg("out of memory"); goto done; }
    if (gbcli_str(&a, "masters", NULL) != NULL) {
        mf = gb_open_read(gbcli_str(&a, "masters", NULL), &e);
        if (mf == NULL) { rc = gbcli_fail("xcorr", &e); goto done; }
        if (gb_format_get(mf) != GB_NATIVE_INT ||
            gb_size(mf) < 1 || gb_size(mf) > nr) {
            rc = fail_msg("masters= is an int file of at most one "
                          "index per receiver");
            goto done;
        }
        nm  = (int)gb_size(mf);
        got = gb_read_ints(mf, masters, (size_t)nm, &e);
        if (got < nm) {
            rc = got < 0 ? gbcli_fail("xcorr", &e)
                         : fail_msg("masters= ended early");
            goto done;
        }
        for (mi = 0; mi < nm; mi++) {
            if (masters[mi] < 0 || masters[mi] >= nr) {
                rc = fail_msg("a masters= index is outside the "
                              "receiver axis");
                goto done;
            }
        }
    } else {
        nm = nr;
        for (mi = 0; mi < nm; mi++) masters[mi] = mi;
    }
    full_masters = nm == nr;
    for (mi = 0; full_masters && mi < nm; mi++) {
        if (masters[mi] != mi) full_masters = 0;
    }

    /* the symmetry shortcut, exactly where it is exact (spec
     * sect. 4): the full master set and no deconvolution; the
     * whitening denominator is symmetric in the pair, so the
     * shortcut stands under it. RT against TR at one pair is signal
     * and is never symmetrized; the shortcut pairs (m, r) with
     * (r, m) across blocks. */
    sym_on = sym && full_masters && !decon;

    if (rotate) {
        rf = gb_open_read(gbcli_str(&a, "recs", NULL), &e);
        if (rf == NULL) { rc = gbcli_fail("xcorr", &e); goto done; }
        if (gb_axis_get(rf, 1).n != 2 || gb_size(rf) != 2 * (int64_t)nr) {
            rc = fail_msg("recs= is float, n1=2 (x, y), one pair per "
                          "receiver");
            goto done;
        }
        coords = malloc((size_t)(2 * nr) * sizeof *coords);
        if (coords == NULL) { rc = fail_msg("out of memory"); goto done; }
        got = gb_read_floats(rf, coords, (size_t)(2 * nr), &e);
        if (got < 2 * (ssize_t)nr) {
            rc = got < 0 ? gbcli_fail("xcorr", &e)
                         : fail_msg("recs= ended early");
            goto done;
        }
        /* two distinct receivers at one point have no pair azimuth
         * (atan2 of zero is east) and swapping them turns nothing, so
         * neither the rotation nor the involution's sign is defined
         * for the pair (spec sect. 3 and 4). */
        for (ra = 0; ra < nr; ra++) {
            for (rb = ra + 1; rb < nr; rb++) {
                if (coords[2 * ra]     != coords[2 * rb] ||
                    coords[2 * ra + 1] != coords[2 * rb + 1]) continue;
                fprintf(stderr, "xcorr: recs= puts receivers %d and %d at "
                        "one point, (%s, %s); a pair with no separation "
                        "has no azimuth for rotate=y\n", ra, rb,
                        numf(nbx, coords[2 * ra]),
                        numf(nby, coords[2 * ra + 1]));
                rc = 1;
                goto done;
            }
        }
    }

    if (timedom) {
        /* the half spectrum cannot tell 2k from 2k + 1 samples; the
         * length is fft1_n's, and without it the tool refuses. */
        if (!gb_get_int(in[0], "fft1_n", &ntime) ||
            ntime < 2 || nfreq != ntime / 2 + 1) {
            rc = fail_msg("domain=time needs a half spectrum whose "
                          "length matches its fft1_n");
            goto done;
        }
        if (!(ax1.d > 0.0)) {
            rc = fail_msg("domain=time needs a positive frequency "
                          "interval (d1)");
            goto done;
        }
        dt   = 1.0 / (ntime * ax1.d);
        lmax = (ntime - 1) / 2;
        maxlag = gbcli_float(&a, "maxlag", -1.0);
        /* omitted is the full axis; a given one that is negative or
         * nan names no lag range and is refused, not read as the full
         * axis (the 2026-10-15 review, N12) */
        if (gbcli_has(&a, "maxlag") && !(maxlag >= 0.0)) {
            rc = fail_msg("maxlag= must be zero or more seconds; omit it "
                          "for the full lag axis");
            goto done;
        }
        /* the lag count is decided in double and converted only when
         * it is below lmax, so a maxlag= past what an int holds
         * saturates to the full axis on every architecture */
        if (maxlag >= 0.0) {
            const double l = floor(maxlag / dt + 0.5);   /* [samples] */

            if (l < (double)lmax) lmax = (int)l;
            else if (l > (double)lmax)
                fprintf(stderr, "xcorr: maxlag=%s reaches past the lags "
                        "the window holds; using maxlag=%s (%d lags each "
                        "side of zero)\n", num(nbx, maxlag),
                        num(nby, gb_snap(lmax * dt)), lmax);
        }
        nlag = 2 * lmax + 1;
    }

    slabn = (int64_t)nfreq * nr;
    if (rms) {
        ss       = calloc((size_t)nwin, sizeof *ss);
        rmscurve = malloc((size_t)nwin * sizeof *rmscurve);
        if (ss == NULL || rmscurve == NULL) {
            rc = fail_msg("out of memory");
            goto done;
        }
    }

    /* the water level's reference: the per-frequency mean master
     * power, over masters and windows, per raw component; a first
     * pass over the input, so the water level is known before
     * anything divides by it. decon divides by it directly, whiten
     * by the root of two components' product (spec sect. 3). rotated
     * horizontals share the rotation-invariant half of the horizontal
     * power, (P_N + P_E) / 2. */
    if (norm != XCORR_NORM_NONE) {
        /* the pass is a read of the input before the stack's own,
         * which a pipe cannot give (the review of 2026-10-10, G21) */
        for (c = 0; c < ncomp; c++) {
            if (gb_binary_bytes(in[c]) < 0) {
                rc = fail_msg("norm= takes a reference pass over the "
                              "input before the stack, and a pipe cannot "
                              "be read twice; name the inputs as files");
                goto done;
            }
        }
        pref = calloc((size_t)ncomp * (size_t)nfreq, sizeof *pref);
        slab = malloc((size_t)(slabn * ncomp) * sizeof *slab);
        bad  = malloc((size_t)nr);
        if (pref == NULL || slab == NULL || bad == NULL) {
            rc = fail_msg("out of memory");
            goto done;
        }
        for (w = 0; w < nwin; w++) {
            for (c = 0; c < ncomp; c++) {
                got = gb_read_complex(in[c], slab + (int64_t)c * slabn,
                                      (size_t)slabn, &e);
                if (got < (ssize_t)slabn) {
                    rc = got < 0 ? gbcli_fail("xcorr", &e)
                                 : fail_msg("an input ended early");
                    goto done;
                }
            }
            /* a master window left out of the stack is left out of
             * the mean too */
            (void)drop_nonfinite(slab, ncomp, slabn, nr, nfreq, bad);
            for (mi = 0; mi < nm; mi++) {
                if (bad[masters[mi]]) continue;
                ngood++;
                for (c = 0; c < ncomp; c++) {
                    const gb_complex *x = slab + (int64_t)c * slabn +
                                          (int64_t)masters[mi] * nfreq;

                    for (f = 0; f < nfreq; f++)
                        pref[c * nfreq + f] +=
                            (double)x[f].re * x[f].re +
                            (double)x[f].im * x[f].im;
                }
            }
        }
        for (c = 0; c < ncomp && ngood > 0; c++) {
            for (f = 0; f < nfreq; f++)
                pref[c * nfreq + f] /= (double)ngood;
        }
        if (rotate) {
            for (f = 0; f < nfreq; f++) {
                double h = 0.5 * (pref[0 * nfreq + f] +
                                  pref[1 * nfreq + f]);

                pref[0 * nfreq + f] = h;
                pref[1 * nfreq + f] = h;
            }
        }
        for (c = 0; c < ncomp; c++) {
            if (gb_seek(in[c], 0, GB_SEEK_SET, &e) != 0) {
                rc = gbcli_fail("xcorr", &e);
                goto done;
            }
        }
        free(slab);
        slab = NULL;
    }

    /* the output's element count, by the core's checked product,
     * before any output exists: trace, receiver, master, block. */
    shp[0] = timedom ? nlag : nfreq;
    shp[1] = nr;
    shp[2] = nm;
    shp[3] = nblocks;
    oelem  = gb_shape_size(shp, 4);
    if (oelem < 0 || oelem > INT64_MAX / (int64_t)sizeof(gb_complex)) {
        rc = fail_msg("the output's shape holds more bytes than int64 "
                      "counts; name fewer masters= or a shorter maxlag=");
        goto done;
    }

    /* the product's shape, and the host memory it leaves the backend:
     * the product lives in memory when a quarter of the budget holds
     * it, else at its place in the output file. */
    pr.timedom = timedom;
    pr.ncomp   = ncomp;
    pr.nm      = nm;
    pr.nr      = nr;
    pr.nfreq   = nfreq;
    pr.ntime   = ntime;
    pr.nlag    = nlag;
    pr.lmax    = lmax;
    pr.sym_on  = sym_on;
    pr.rotate  = rotate;
    pr.masters = masters;
    pr.tlen    = timedom ? nlag : nfreq;
    pr.tbytes  = (size_t)pr.tlen * (timedom ? sizeof(float)
                                            : sizeof(gb_complex));
    prodn      = (int64_t)nblocks * nm * nr;
    prodb      = prodn * (int64_t)pr.tbytes;
    left       = budget - (int64_t)nr * (int64_t)pr.tbytes - (int64_t)ntime * 8;
    if (prodb <= budget / 4) left -= prodb;

    /* the stack's plan on the selected backend, in batches of masters
     * sized to its memory; a second batch is a second pass over the
     * input, which a pipe cannot give. sized before the output exists,
     * so a refusal leaves nothing behind and the cuda backend's window
     * batch can go into the header. */
    rctx.in         = in;
    rctx.ncomp      = ncomp;
    rctx.slabn      = slabn;
    rctx.e          = &e;
    rctx.short_read = 0;
    rctx.passes     = 0;
    rctx.nr         = nr;
    rctx.nfreq      = nfreq;
    rctx.nbad       = 0;
    memset(&xp, 0, sizeof xp);
    xp.ncomp   = ncomp;
    xp.nfreq   = nfreq;
    xp.nr      = nr;
    xp.nwin    = nwin;
    xp.nm      = nm;
    xp.masters = masters;
    xp.rotate  = rotate;
    xp.norm    = norm;
    xp.sym_on  = sym_on;
    xp.rms     = rms;
    xp.eps     = eps;
    xp.dth     = dth;
    xp.coords  = coords;
    xp.pref    = pref;
    xp.ngpu    = gbcli_int(&a, "ngpu", 0);
    xp.budget  = left;
    xp.read    = read_window;
    xp.ctx     = &rctx;
    xp.emit    = row_sink;
    xp.ectx    = &pr;
    xp.ss      = ss;
    msg[0] = '\0';
#ifdef GB_WITH_CUDA
    if (dev == GB_DEVICE_CUDA)
        cap = xcorr_cuda_capacity(&xp, msg, sizeof msg);
    else
#endif
        cap = xcorr_cpu_capacity(&xp, msg, sizeof msg);
    if (cap < 1) { rc = fail_msg(msg); goto done; }
    nbatch = (nm + cap - 1) / cap;
    if (nbatch > 1) {
        for (c = 0; c < ncomp; c++) {
            if (gb_binary_bytes(in[c]) < 0) {
                rc = fail_msg("the masters do not fit one batch of the "
                              "backend's memory and a pipe cannot be read "
                              "twice; name the inputs as files, or raise "
                              "mem=");
                goto done;
            }
        }
        fprintf(stderr, "xcorr: %d masters in %d batches of up to %d, "
                "one pass over the input each\n", nm, nbatch, cap);
    }
    /* the output. one file: frequency (or lag), receiver, master,
     * block, with the block names and the window count recorded so
     * the volume stays self-describing (the stack is a sum over
     * xcorr_nwin windows). opened before the stack: the product may
     * be placed in it row by row. */
    out = gbcli_open_output(&a, -1, &e);
    if (out == NULL) { rc = gbcli_fail("xcorr", &e); goto done; }
    if (gbcli_stamp(out, self, &a, ncomp, &e) != 0 ||
        gb_copy_meta(in[0], out, &e) != 0) {
        rc = gbcli_fail("xcorr", &e);
        goto done;
    }

    axm.n = nm;   axm.d = 1.0; axm.o = 0.0;
    axm.label = "Master";  axm.unit = NULL;
    axb.n = nblocks; axb.d = 1.0; axb.o = 0.0;
    axb.label = "Block";   axb.unit = NULL;
    blocks[0] = '\0';
    for (b = 0; b < nblocks; b++) {
        if (b > 0) strcat(blocks, ",");
        strcat(blocks, comp_name(b / ncomp, rotate, ncomp));
        strcat(blocks, comp_name(b % ncomp, rotate, ncomp));
        if (ncomp == 1) strcat(blocks, "self");
    }
    if (timedom) {
        gb_axis axl = ax1;

        axl.n = nlag; axl.d = gb_snap(dt); axl.o = gb_snap(-lmax * dt);
        axl.label = "Lag";
        axl.unit  = "s";
        if (gb_format_set(out, GB_NATIVE_FLOAT, &e) != 0 ||
            gb_axis_set(out, 1, axl, &e) != 0) {
            rc = gbcli_fail("xcorr", &e);
            goto done;
        }
    } else if (gb_axis_set(out, 1, ax1, &e) != 0) {
        rc = gbcli_fail("xcorr", &e);
        goto done;
    }
    if (gb_axis_set(out, 2, ax2, &e) != 0 ||
        gb_axis_set(out, 3, axm, &e) != 0 ||
        gb_axis_set(out, 4, axb, &e) != 0 ||
        gb_put_string(out, "xcorr_blocks", blocks, &e) != 0 ||
        gb_put_int(out, "xcorr_rotate", rotate, &e) != 0 ||
        (rotate && gb_put_string(out, "xcorr_transverse", "clockwise", &e) != 0) ||
        gb_put_float(out, "xcorr_dtheta", dth * 180.0 / PI, &e) != 0 ||
        gb_put_int(out, "xcorr_decon", decon, &e) != 0 ||
        gb_put_float(out, "xcorr_eps", eps, &e) != 0 ||
        gb_put_int(out, "xcorr_sym", sym_on, &e) != 0 ||
        gb_put_int(out, "xcorr_nwin", nwin, &e) != 0) {
        rc = gbcli_fail("xcorr", &e);
        goto done;
    }
#ifdef GB_WITH_CUDA
    /* the device's window batch, the one rounding the parameters do
     * not name (the review of 2026-10-10, G9); gb repro compares it */
    if (dev == GB_DEVICE_CUDA &&
        gb_put_int(out, "xcorr_cuda_wbatch", xp.wbatch, &e) != 0) {
        rc = gbcli_fail("xcorr", &e);
        goto done;
    }
#endif
    /* the whitened volume says so; the two older modes' headers
     * are unchanged, xcorr_decon= alone telling them apart. */
    if (norm == XCORR_NORM_WHITEN &&
        gb_put_string(out, "xcorr_norm", "whiten", &e) != 0) {
        rc = gbcli_fail("xcorr", &e);
        goto done;
    }

    /* the product's home: memory when a quarter of the budget holds
     * it, else its place in the output file, which must then be
     * seekable (a pipe cannot take rows out of order). */
    pr.out     = out;
    pr.e       = &e;
    pr.rowbuf  = malloc((size_t)nr * pr.tbytes);
    pr.one     = malloc(pr.tbytes);
    if (pr.rowbuf == NULL || pr.one == NULL) {
        rc = fail_msg("out of memory");
        goto done;
    }
    if (timedom) {
        pr.hc   = malloc((size_t)ntime * sizeof *pr.hc);
        pr.plan = make_rfft_plan((size_t)ntime);
        if (pr.hc == NULL || pr.plan == NULL) {
            rc = fail_msg("out of memory");
            goto done;
        }
    }
    if (prodb <= budget / 4) {
        pr.mem = malloc((size_t)prodb);
        if (pr.mem == NULL) { rc = fail_msg("out of memory"); goto done; }
    } else {
        if (gb_seek(out, 0, GB_SEEK_SET, &e) != 0) {
            gb_error_clear(&e);
            rc = fail_msg("the product is larger than a quarter of mem= "
                          "and a pipe cannot take it out of order; name "
                          "out= a file, or raise mem=");
            goto done;
        }
    }

    /* the stack, one batch of masters at a time. */
    for (m0 = 0; m0 < nm; m0 += cap) {
        const int nb = nm - m0 < cap ? nm - m0 : cap;

#ifdef GB_WITH_CUDA
        if (dev == GB_DEVICE_CUDA)
            rc = xcorr_cuda_run(&xp, m0, nb, msg, sizeof msg);
        else
#endif
            rc = xcorr_cpu_run(&xp, m0, nb, msg, sizeof msg);
        if (rc != 0) {
            if (!gb_error_ok(&e))     rc = gbcli_fail("xcorr", &e);
            else if (rctx.short_read) rc = fail_msg("an input ended early");
            else                      rc = fail_msg(msg);
            goto done;
        }
    }
    if (rctx.nbad > 0)
        fprintf(stderr, "xcorr: %lld station window(s) held a sample that "
                "is not finite and were left out\n", rctx.nbad);

    if (pr.mem != NULL) {
        if (timedom)
            got = gb_write_floats(out, (const float *)pr.mem,
                                  (size_t)(prodn * pr.tlen), &e);
        else
            got = gb_write_complex(out, (const gb_complex *)pr.mem,
                                   (size_t)(prodn * pr.tlen), &e);
        if (got < 0) { rc = gbcli_fail("xcorr", &e); goto done; }
    }

    if (rms) {
        gb_axis axw;

        for (w = 0; w < nwin; w++)
            rmscurve[w] = (float)(sqrt(ss[w]) / (double)(w + 1));
        rout = gb_open_write(gbcli_str(&a, "rmsout", NULL), &e);
        if (rout == NULL) { rc = gbcli_fail("xcorr", &e); goto done; }
        axw.n = nwin; axw.d = 1.0; axw.o = 1.0;
        axw.label = "Windows"; axw.unit = NULL;
        if (gbcli_stamp(rout, self, &a, ncomp, &e) != 0 ||
            gb_axis_set(rout, 1, axw, &e) != 0 ||
            gb_write_floats(rout, rmscurve, (size_t)nwin, &e) < 0) {
            rc = gbcli_fail("xcorr", &e);
            goto done;
        }
    }

done:
    free(slab);
    free(pref);
    free(bad);
    free(coords);
    free(masters);
    free(ss);
    free(rmscurve);
    free(pr.mem);
    free(pr.rowbuf);
    free(pr.one);
    free(pr.hc);
    if (pr.plan) destroy_rfft_plan(pr.plan);
    for (c = 0; c < 4; c++) gb_close(in[c], &e);
    gb_close(rf, &e);
    gb_close(mf, &e);
    if (rc != 0) { gb_discard(out); gb_discard(rout); }
    gb_close(rout, &e);
    if (gb_close(out, &e) != 0 && rc == 0) rc = gbcli_fail("xcorr", &e);
    gbcli_free(&a);
    return rc;
}
