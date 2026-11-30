/* the fjdisp tool: frequency-Bessel dispersion panels per master on a scattered receiver cloud, damped or Cauchy-sparse.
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
#include <ctype.h>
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
#include "fjdisp.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

enum { OUT_PANEL, OUT_SS, OUT_SL, OUT_LL, OUT_COH, OUT_AMASK, OUT_FAL,
       OUT_DIAG, OUT_FOLD, OUT_GEOM, NOUT };

static const char *out_key[NOUT] = {
    NULL, "ss", "sl", "ll", "coh", "amask", "fal", "diag", "fold", "geom"
};

static int fail_msg(const char *msg)
{
    fprintf(stderr, "fjdisp: %s\n", msg);
    return 1;
}

static int is_float(const gb_file *f)
{
    gb_format fm = gb_format_get(f);

    return fm == GB_NATIVE_FLOAT || fm == GB_XDR_FLOAT || fm == GB_ASCII_FLOAT;
}

/* an enum parameter's index in its choices, which codegen has already
 * held the value to */
static int choice(const char *v, const char *const *opts, int n)
{
    int i;

    for (i = 0; i < n; i++) if (strcmp(v, opts[i]) == 0) return i;
    return 0;
}

static int need_finite(const char *key, double v)
{
    if (isfinite(v)) return 0;
    fprintf(stderr, "fjdisp: %s= is not finite\n", key);
    return 1;
}

/* recs=: float, n1 >= 2 (x east, y north, metres; columns past the
 * second are ignored), n2 = receivers; into [nr][2] doubles */
static double *read_recs(const char *path, int nr, gb_error *e, int *rc)
{
    gb_file *f = gb_open_read(path, e);
    float   *buf = NULL;
    double  *xy  = NULL;
    int      npc, n, i;

    if (f == NULL) { *rc = gbcli_fail("fjdisp", e); return NULL; }
    npc = gb_axis_get(f, 1).n;
    n   = gb_ndim(f) >= 2 ? gb_axis_get(f, 2).n : 1;
    if (!is_float(f) || npc < 2 || n != nr || gb_size(f) != (int64_t)npc * n) {
        fprintf(stderr, "fjdisp: recs= must be float, n1 >= 2 (x, y in metres) "
                "by n2=%d, the input's receivers\n", nr);
        *rc = 1;
        goto out;
    }
    buf = malloc((size_t)npc * (size_t)n * sizeof *buf);
    xy  = malloc((size_t)n * 2 * sizeof *xy);
    if (buf == NULL || xy == NULL) { *rc = fail_msg("out of memory"); goto out; }
    if (gb_read_floats(f, buf, (size_t)npc * (size_t)n, e) < (ssize_t)npc * n) {
        *rc = fail_msg("recs= ended early");
        goto out;
    }
    for (i = 0; i < n; i++) {
        xy[2 * i]     = buf[(size_t)i * (size_t)npc];
        xy[2 * i + 1] = buf[(size_t)i * (size_t)npc + 1];
        if (!isfinite(xy[2 * i]) || !isfinite(xy[2 * i + 1])) {
            *rc = fail_msg("recs= holds a value that is not finite");
            goto out;
        }
    }
    free(buf);
    gb_close(f, e);
    return xy;
out:
    free(buf);
    free(xy);
    gb_close(f, e);
    return NULL;
}

/* wts=: float, nr values */
static float *read_wts(const char *path, int nr, gb_error *e, int *rc)
{
    gb_file *f = gb_open_read(path, e);
    float   *w = NULL;

    if (f == NULL) { *rc = gbcli_fail("fjdisp", e); return NULL; }
    if (!is_float(f) || gb_size(f) != nr) {
        fprintf(stderr, "fjdisp: wts= must be float with %d values, one per receiver\n", nr);
        *rc = 1;
        gb_close(f, e);
        return NULL;
    }
    w = malloc((size_t)nr * sizeof *w);
    if (w == NULL || gb_read_floats(f, w, (size_t)nr, e) < nr) {
        *rc = fail_msg(w == NULL ? "out of memory" : "wts= ended early");
        free(w);
        w = NULL;
    }
    gb_close(f, e);
    return w;
}

/* master=: comma-separated receiver indices, one per master slab */
static int parse_masters(const char *s, int n, int *list)
{
    const char *q = s;
    int         i = 0;

    while (*q) {
        char *end;
        long  v = strtol(q, &end, 10);

        if (end == q || i >= n || v < 0 || v > 2147483647L) return -1;
        list[i++] = (int)v;
        q = end;
        if (*q == ',') q++;
        else if (*q) return -1;
    }
    return i == n ? 0 : -1;
}

static int put_axis(gb_file *f, int i, int n, double o, double d, const char *label,
                    const char *unit, gb_error *e)
{
    gb_axis ax;

    ax.n = n; ax.o = gb_snap(o); ax.d = gb_snap(d); ax.label = label; ax.unit = unit;
    return gb_axis_set(f, i, ax, e);
}

/* an output of the (velocity, frequency, azimuth) family: the panel
 * with its two component axes and the master axis, or a product with
 * the master axis fourth */
static int velocity_axes(gb_file *f, const fjdisp_plan *p, int panel, double o3,
                         double d3, gb_error *e)
{
    double span = p->span * 180.0 / M_PI;

    if (put_axis(f, 1, p->nc, p->vmin, p->dv, "Phase velocity", "m/s", e) != 0 ||
        put_axis(f, 2, p->nfreq, p->ilo * p->df, p->fstep * p->df, "Frequency", "Hz", e) != 0 ||
        put_axis(f, 3, p->nth_out, 0.5 * span / p->nth_out, span / p->nth_out, "Azimuth", "deg", e) != 0)
        return -1;
    if (panel)
        return put_axis(f, 4, p->na, 0.0, 1.0, "Component a", NULL, e) != 0 ||
               put_axis(f, 5, p->na, 0.0, 1.0, "Component b", NULL, e) != 0 ||
               put_axis(f, 6, p->nmaster, o3, d3, "Master", NULL, e) != 0 ? -1 : 0;
    return put_axis(f, 4, p->nmaster, o3, d3, "Master", NULL, e);
}

int gb_tool_fjdisp(int argc, char **argv)
{
    static const char *const kernels[] = {"bessel", "plane"};
    static const char *const sides[]   = {"sym", "causal", "acausal"};
    static const char *const methods[] = {"adj", "irls"};
    static const char *const azims[]   = {"none", "sector", "joint"};
    static const char *const norms[]   = {"col", "none", "glob"};
    static const char *const spaces[]  = {"auto", "model", "data"};
    gb_args       a;
    gb_error      e;
    gb_device     dev;
    gb_file      *in = NULL, *out[NOUT];
    const char   *path[NOUT], *rpath, *wpath, *mpath, *comps;
    fjdisp_plan   p;
    fjdisp_out    o;
    fjdisp_geom  *g = NULL;
    double       *recs = NULL, *D = NULL, *kmax_az = NULL, *kap_az = NULL;
    float        *wts = NULL, *slabs = NULL, *fal = NULL, *foldf = NULL, *geomf = NULL;
    int          *masters = NULL;
    double        fmin, fmax, vmax, cnorm, o3, d3;
    int           nmaster, n4, n5, i, k, im, rc = 0, half, ihi, nthr, ncpos;
    int64_t       budget, need, nmb;
    char          msg[512];

    memset(out, 0, sizeof out);
    memset(path, 0, sizeof path);
    memset(&o, 0, sizeof o);
    gb_error_clear(&e);
    if (gbcli_parse(&a, gb_tool_find("fjdisp"), argc, argv, &e) != 0) {
        gbcli_free(&a);
        return gbcli_fail("fjdisp", &e);
    }
    if (a.describe) {
        gbcli_describe(gb_tool_find("fjdisp"));
        gbcli_free(&a);
        return 0;
    }
    if (a.version) {
        printf("fjdisp %s\n", GB_VERSION);
        gbcli_free(&a);
        return 0;
    }
    if (gbcli_wants_usage(&a, argc)) {
        gbcli_usage(gb_tool_find("fjdisp"), a.help);
        rc = a.help ? 0 : 1;
        gbcli_free(&a);
        return rc;
    }
    if (gbcli_device_select(&a, &dev) != 0) { rc = 1; goto done; }

    memset(&p, 0, sizeof p);
    rpath      = gbcli_str  (&a, "recs",      NULL);
    wpath      = gbcli_str  (&a, "wts",       NULL);
    mpath      = gbcli_str  (&a, "master",    NULL);
    comps      = gbcli_str  (&a, "comps",     NULL);
    fmin       = gbcli_float(&a, "fmin",      0.05);
    fmax       = gbcli_float(&a, "fmax",      4.0);
    p.fstep    = gbcli_int  (&a, "fstep",     1);
    p.vmin     = gbcli_float(&a, "vmin",      200.0);
    vmax       = gbcli_float(&a, "vmax",      4000.0);
    p.dv       = gbcli_float(&a, "dv",        10.0);
    p.kernel   = choice(gbcli_str(&a, "kernel", "bessel"), kernels, 2);
    p.side     = choice(gbcli_str(&a, "side",   "sym"),    sides,   3);
    p.method   = choice(gbcli_str(&a, "method", "irls"),   methods, 2);
    p.azim     = choice(gbcli_str(&a, "azim",   "none"),   azims,   3);
    p.norm     = choice(gbcli_str(&a, "norm",   "col"),    norms,   3);
    p.space    = choice(gbcli_str(&a, "space",  "auto"),   spaces,  3);
    p.ntheta   = gbcli_int  (&a, "ntheta",    12);
    p.nharm    = gbcli_int  (&a, "nharm",     2);
    p.odd      = gbcli_bool (&a, "odd",       0);
    p.azfold   = strcmp(gbcli_str(&a, "azfold", "auto"), "auto") == 0 ?
                 p.side == FJ_SIDE_SYM : strcmp(gbcli_str(&a, "azfold", "auto"), "y") == 0;
    p.group    = gbcli_bool (&a, "group",     1);
    p.lam_frac = gbcli_float(&a, "lam_frac",  0.5);
    p.sig_frac = gbcli_float(&a, "sig_frac",  3.0);
    p.niter    = gbcli_int  (&a, "niter",     16);
    p.tol      = gbcli_float(&a, "tol",       1e-3);
    p.amodel   = gbcli_bool (&a, "amodel",    0);
    p.amargin  = gbcli_float(&a, "amargin",   1.0);
    p.unitcol  = gbcli_bool (&a, "unitcol",   1);
    cnorm      = gbcli_float(&a, "cnorm",     0.0);
    p.rmin     = gbcli_float(&a, "rmin",      1.0);
    p.rmax     = gbcli_float(&a, "rmax",      0.0);
    p.dedup    = gbcli_bool (&a, "dedup",     1);
    p.dtol     = gbcli_float(&a, "dtol",      1.0);
    p.taper    = gbcli_float(&a, "taper",     10.0);
    p.nfft     = gbcli_int  (&a, "nfft",      0);
    p.lobe_frac= gbcli_float(&a, "lobe_frac", 0.3);
    p.naz      = gbcli_int  (&a, "naz",       360);

    if (rpath == NULL) { rc = fail_msg("recs= must be given, the receiver positions"); goto done; }
    if (need_finite("fmin", fmin) || need_finite("fmax", fmax) ||
        need_finite("vmin", p.vmin) || need_finite("vmax", vmax) ||
        need_finite("dv", p.dv) || need_finite("lam_frac", p.lam_frac) ||
        need_finite("sig_frac", p.sig_frac) || need_finite("tol", p.tol) ||
        need_finite("amargin", p.amargin) || need_finite("cnorm", cnorm) ||
        need_finite("rmin", p.rmin) || need_finite("rmax", p.rmax) ||
        need_finite("dtol", p.dtol) || need_finite("taper", p.taper) ||
        need_finite("lobe_frac", p.lobe_frac)) {
        rc = 1;
        goto done;
    }
    if (!(p.vmin > 0.0) || !(p.dv > 0.0) || !(vmax > p.vmin)) {
        rc = fail_msg("the velocity grid needs vmin= and dv= positive and vmax= above vmin=");
        goto done;
    }
    if (!(fmin >= 0.0) || !(fmax >= fmin)) {
        rc = fail_msg("the band needs fmin= not negative and fmax= at or above it");
        goto done;
    }
    if (p.fstep < 1 || p.niter < 0 || p.ntheta < 1 || p.nharm < 0 || p.naz < 1 ||
        p.nfft < 0) {
        rc = fail_msg("fstep=, ntheta= and naz= must be at least 1, and niter=, "
                      "nharm= and nfft= not negative");
        goto done;
    }
    if (p.ntheta > 3600 || p.nharm > 64) {
        rc = fail_msg("ntheta= is at most 3600 and nharm= at most 64");
        goto done;
    }
    if (p.azfold && p.odd) {
        rc = fail_msg("odd=y has no meaning on folded azimuths; give azfold=n "
                      "with it (azfold= is y by default under side=sym)");
        goto done;
    }
    if (p.amargin <= 0.0 || p.dtol < 0.0 || p.taper < 0.0 || p.rmin < 0.0 || p.rmax < 0.0) {
        rc = fail_msg("amargin= must be positive, and dtol=, taper=, rmin= and "
                      "rmax= not negative");
        goto done;
    }
    p.nth_out = p.azim == FJ_AZIM_NONE ? 1 : p.ntheta;
    p.span    = p.azfold ? M_PI : 2.0 * M_PI;

    /* ---- the input ---- */
    in = gb_open_read(gbcli_input(&a, 0), &e);
    if (in == NULL) { rc = gbcli_fail("fjdisp", &e); goto done; }
    if (!is_float(in)) { rc = fail_msg("float data only; run dd first"); goto done; }
    p.nt    = gb_axis_get(in, 1).n;
    p.o1    = gb_axis_get(in, 1).o;
    p.d1    = gb_axis_get(in, 1).d;
    p.nr    = gb_ndim(in) >= 2 ? gb_axis_get(in, 2).n : 1;
    nmaster = gb_ndim(in) >= 3 ? gb_axis_get(in, 3).n : 1;
    o3      = gb_ndim(in) >= 3 ? gb_axis_get(in, 3).o : 0.0;
    d3      = gb_ndim(in) >= 3 ? gb_axis_get(in, 3).d : 1.0;
    n4      = gb_ndim(in) >= 4 ? gb_axis_get(in, 4).n : 1;
    n5      = gb_ndim(in) >= 5 ? gb_axis_get(in, 5).n : 1;
    if (gb_size(in) != (int64_t)p.nt * p.nr * nmaster * n4 * n5) {
        rc = fail_msg("the input is lags, receivers, masters and the two component "
                      "axes on axes 1 to 5, and nothing past them");
        goto done;
    }
    if (n4 != n5 || n4 < 1 || n4 > 4) {
        fprintf(stderr, "fjdisp: the input must be a square component tensor, n4 = "
                "n5 in 1 to 4; it has n4=%d n5=%d\n", n4, n5);
        rc = 1;
        goto done;
    }
    if (!(p.d1 > 0.0) || p.nt < 2 || p.nr < 4) {
        rc = fail_msg("the input needs d1 positive, two lags or more and four "
                      "receivers or more");
        goto done;
    }
    p.na      = n4;
    p.ncomp   = n4 * n5;
    p.dotensor= p.na >= 2;
    p.nmaster = nmaster;
    if (comps == NULL) comps = p.na == 1 ? "Z" : p.na == 2 ? "ZR" : p.na == 3 ? "ZRT" : "PZRT";
    if ((int)strlen(comps) != p.na) {
        fprintf(stderr, "fjdisp: comps=%s names %d components and the input has "
                "n4=%d\n", comps, (int)strlen(comps), p.na);
        rc = 1;
        goto done;
    }
    for (i = 0; i < p.na; i++) {
        static const char slots[] = "PZRT";
        const char       *q = strchr(slots, toupper((unsigned char)comps[i]));

        if (q == NULL || comps[i] == '\0') {
            fprintf(stderr, "fjdisp: comps=%s: %c is not one of P, Z, R, T\n", comps, comps[i]);
            rc = 1;
            goto done;
        }
        p.slot[i] = (int)(q - slots);
        for (k = 0; k < i; k++)
            if (p.slot[k] == p.slot[i]) {
                fprintf(stderr, "fjdisp: comps=%s names %c twice\n", comps, comps[i]);
                rc = 1;
                goto done;
            }
    }

    /* the masters: master= or the input's axis 3 */
    masters = malloc((size_t)nmaster * sizeof *masters);
    if (masters == NULL) { rc = fail_msg("out of memory"); goto done; }
    if (mpath != NULL) {
        if (parse_masters(mpath, nmaster, masters) != 0) {
            fprintf(stderr, "fjdisp: master= must be %d receiver indices, comma "
                    "separated, one per master of the input's axis 3\n", nmaster);
            rc = 1;
            goto done;
        }
    } else {
        for (im = 0; im < nmaster; im++) masters[im] = (int)floor(o3 + im * d3 + 0.5);
    }
    for (im = 0; im < nmaster; im++)
        if (masters[im] < 0 || masters[im] >= p.nr) {
            fprintf(stderr, "fjdisp: master %d is receiver %d, outside 0 to %d; set "
                    "o3= and d3= on the input or give master=\n", im, masters[im], p.nr - 1);
            rc = 1;
            goto done;
        }

    /* the frequency axis */
    if (p.nfft == 0) { p.nfft = 1; while (p.nfft < p.nt) p.nfft *= 2; }
    if (p.nfft % 2) p.nfft++;
    half  = p.nfft / 2;
    p.df  = 1.0 / (p.nfft * p.d1);
    p.ilo = (int)ceil(fmin / p.df);
    if (p.ilo < 1) p.ilo = 1;
    ihi   = (int)floor(fmax / p.df);
    if (ihi > half) ihi = half;
    if (ihi < p.ilo) {
        fprintf(stderr, "fjdisp: no frequency bin lies in fmin= to fmax= at a bin "
                "spacing of %g Hz\n", p.df);
        rc = 1;
        goto done;
    }
    p.nfreq = (ihi - p.ilo) / p.fstep + 1;
    p.nc    = (int)floor((vmax - p.vmin) / p.dv + 0.5) + 1;
    if (p.nc < 2) { rc = fail_msg("the velocity grid holds fewer than two velocities"); goto done; }
    p.ic_norm = cnorm > p.vmin ? (int)floor((cnorm - p.vmin) / p.dv + 0.5) + 1 : p.nc;
    if (p.ic_norm > p.nc) p.ic_norm = p.nc;
    if (p.ic_norm < 1) p.ic_norm = 1;

    /* ---- the outputs named by parameters, held to the same-file rule ---- */
    for (k = 1; k < NOUT; k++)
        if (gbcli_output_named(&a, out_key[k], &path[k], &e) != 0) {
            rc = gbcli_fail("fjdisp", &e);
            goto done;
        }
    if (!p.dotensor && (path[OUT_SS] || path[OUT_SL] || path[OUT_LL] || path[OUT_COH])) {
        rc = fail_msg("ss=, sl=, ll= and coh= are the steering products of a tensor "
                      "and need two components or more");
        goto done;
    }
    p.want_mask  = path[OUT_AMASK] != NULL;
    p.want_steer = path[OUT_SS] || path[OUT_SL] || path[OUT_LL] || path[OUT_COH];
    p.want_alias = p.want_mask || path[OUT_FAL] != NULL || p.amodel;
    p.want_ap    = path[OUT_FAL] != NULL;
    p.progress   = a.verbose ? 1 : (isatty(2) ? 2 : 0);

    recs = read_recs(rpath, p.nr, &e, &rc);
    if (recs == NULL) goto done;
    if (wpath != NULL) {
        wts = read_wts(wpath, p.nr, &e, &rc);
        if (wts == NULL) goto done;
    }
    if (nmaster > 1 && gb_seek(in, 0, GB_SEEK_SET, &e) != 0) {
        rc = fail_msg("several masters need an input file that can be read out of "
                      "order, not a pipe");
        goto done;
    }

    /* ---- memory: the slabs, the band, the outputs of one master, and
     * a workspace per thread, against mem= ---- */
    nthr  = dev == GB_DEVICE_CUDA ? 1 : fjdisp_threads();
    ncpos = (p.azim == FJ_AZIM_NONE ? 1 : p.azim == FJ_AZIM_SECTOR ? p.ntheta :
             1 + 2 * p.nharm + (p.odd ? 2 : 0)) * p.nc;
    nmb   = (int64_t)p.nc * p.nfreq * p.nth_out;
    need  = (int64_t)p.ncomp * p.nr * p.nt * 4 +
            (int64_t)p.nfreq * p.ncomp * p.nr * 16 +
            nmb * (p.ncomp + 6) * 4 +
            (int64_t)nthr * ((int64_t)p.nr * ncpos * 16 + (int64_t)ncpos * p.ncomp * 80 +
                             (p.space != FJ_SPACE_DATA ? (int64_t)ncpos * ncpos * 32 : 0) +
                             (p.space != FJ_SPACE_MODEL && (p.amodel || ncpos > p.nr ||
                              p.space == FJ_SPACE_DATA) ? (int64_t)p.nr * p.nr * 16 : 0)) +
            (p.want_alias ? (int64_t)1201 * 1201 * 8 : 0);
    budget = gbcli_mem_budget(&a, "fjdisp");
    if (budget < 0) { rc = 1; goto done; }
    if (need > budget) {
        fprintf(stderr, "fjdisp: one master needs %.2f GB of host memory (%d "
                "receivers, %d model columns, %d frequencies, %d thread%s), past "
                "the %.2f GB mem= allows; narrow the band or the velocity grid, "
                "use fewer threads, or raise mem=\n", (double)need / 1073741824.0,
                p.nr, ncpos, p.nfreq, nthr, nthr == 1 ? "" : "s",
                (double)budget / 1073741824.0);
        rc = 1;
        goto done;
    }
    slabs   = malloc((size_t)p.ncomp * (size_t)p.nr * (size_t)p.nt * sizeof *slabs);
    o.panel = malloc((size_t)nmb * (size_t)p.ncomp * sizeof *o.panel);
    kmax_az = malloc((size_t)p.naz * sizeof *kmax_az);
    kap_az  = malloc((size_t)p.naz * sizeof *kap_az);
    fal     = malloc((size_t)p.naz * 2 * sizeof *fal);
    foldf   = malloc((size_t)p.ntheta * sizeof *foldf);
    geomf   = malloc((size_t)p.nr * 3 * sizeof *geomf);
    o.diag  = malloc((size_t)p.nfreq * FJ_NDIAG * sizeof *o.diag);
    if (p.want_mask) o.amask = malloc((size_t)nmb * sizeof(float));
    if (p.want_steer) {
        o.ss  = malloc((size_t)nmb * sizeof(float));
        o.sl  = malloc((size_t)nmb * sizeof(float));
        o.ll  = malloc((size_t)nmb * sizeof(float));
        o.coh = malloc((size_t)nmb * sizeof(float));
    }
    if (!slabs || !o.panel || !kmax_az || !kap_az || !fal || !foldf || !geomf || !o.diag ||
        (p.want_mask && !o.amask) || (p.want_steer && (!o.ss || !o.sl || !o.ll || !o.coh))) {
        rc = fail_msg("out of memory");
        goto done;
    }

    /* ---- open every output, now that nothing can be refused ---- */
    out[OUT_PANEL] = gbcli_open_output(&a, 1, &e);
    if (out[OUT_PANEL] == NULL) { rc = gbcli_fail("fjdisp", &e); goto done; }
    if (gbcli_stamp(out[OUT_PANEL], gb_tool_find("fjdisp"), &a, 1, &e) != 0 ||
        gb_copy_meta(in, out[OUT_PANEL], &e) != 0 ||
        velocity_axes(out[OUT_PANEL], &p, 1, o3, d3, &e) != 0 ||
        gb_put_string(out[OUT_PANEL], "fjdisp_comps", comps, &e) != 0 ||
        gb_put_string(out[OUT_PANEL], "fjdisp_method", methods[p.method], &e) != 0) {
        rc = gbcli_fail("fjdisp", &e);
        goto done;
    }
    for (k = 1; k < NOUT; k++) {
        if (path[k] == NULL) continue;
        out[k] = gb_open_write(path[k], &e);
        if (out[k] == NULL ||
            gbcli_stamp(out[k], gb_tool_find("fjdisp"), &a, 1, &e) != 0 ||
            gb_format_set(out[k], GB_NATIVE_FLOAT, &e) != 0) {
            rc = gbcli_fail("fjdisp", &e);
            goto done;
        }
        switch (k) {
        case OUT_SS: case OUT_SL: case OUT_LL: case OUT_COH: case OUT_AMASK:
            rc = velocity_axes(out[k], &p, 0, o3, d3, &e);
            break;
        case OUT_FAL:
            rc = put_axis(out[k], 1, p.naz, 0.0, 360.0 / p.naz, "Azimuth", "deg", &e) ||
                 put_axis(out[k], 2, 2, 0.0, 1.0, "Limit", NULL, &e) ||
                 put_axis(out[k], 3, nmaster, o3, d3, "Master", NULL, &e) ||
                 gb_put_string(out[k], "fjdisp_rows", "alias,aperture", &e) ||
                 gb_put_string(out[k], "fjdisp_unit", "rad/m", &e);
            break;
        case OUT_DIAG:
            rc = put_axis(out[k], 1, FJ_NDIAG, 0.0, 1.0, "Diagnostic", NULL, &e) ||
                 put_axis(out[k], 2, p.nfreq, p.ilo * p.df, p.fstep * p.df, "Frequency", "Hz", &e) ||
                 put_axis(out[k], 3, nmaster, o3, d3, "Master", NULL, &e) ||
                 gb_put_string(out[k], "fjdisp_rows", "iters,dm,resid,cond,lam,sigma", &e);
            break;
        case OUT_FOLD:
            rc = put_axis(out[k], 1, p.ntheta, 0.5 * p.span * 180.0 / M_PI / p.ntheta,
                          p.span * 180.0 / M_PI / p.ntheta, "Azimuth", "deg", &e) ||
                 put_axis(out[k], 2, nmaster, o3, d3, "Master", NULL, &e);
            break;
        default:
            rc = put_axis(out[k], 1, 3, 0.0, 1.0, "Geometry", NULL, &e) ||
                 put_axis(out[k], 2, p.nr, 0.0, 1.0, "Receiver", NULL, &e) ||
                 put_axis(out[k], 3, nmaster, o3, d3, "Master", NULL, &e) ||
                 gb_put_string(out[k], "fjdisp_rows", "row,r,az", &e);
            break;
        }
        if (rc != 0) { rc = gbcli_fail("fjdisp", &e); goto done; }
    }

    if (a.verbose)
        fprintf(stderr, "fjdisp: nt=%d nr=%d masters=%d components=%d nfft=%d df=%g "
                "fstep=%d nfreq=%d [%g, %g] Hz nc=%d device=%s threads=%d\n",
                p.nt, p.nr, nmaster, p.ncomp, p.nfft, p.df, p.fstep, p.nfreq,
                p.ilo * p.df, (p.ilo + (p.nfreq - 1) * p.fstep) * p.df, p.nc,
                dev == GB_DEVICE_CUDA ? "cuda" : "cpu", nthr);

    /* ====================== the masters ====================== */
    for (im = 0; im < nmaster; im++) {
        fjdisp_ops     ops;
        fjdisp_cpu_ctx cctx;
        void          *gctx = NULL;
        int            nlobe = 0, c;

        /* the master's slab of every component: file order is lags,
         * receivers, masters, a, b, so component c's slab of master im
         * is slab number c nmaster + im */
        for (c = 0; c < p.ncomp; c++) {
            float  *dst = slabs + (size_t)c * (size_t)p.nr * (size_t)p.nt;
            ssize_t got;

            if (nmaster > 1 &&
                gb_seek(in, ((int64_t)c * nmaster + im) * (int64_t)p.nt * p.nr,
                        GB_SEEK_SET, &e) != 0) {
                rc = gbcli_fail("fjdisp", &e);
                goto done;
            }
            got = gb_read_floats(in, dst, (size_t)p.nr * (size_t)p.nt, &e);
            if (got < 0) { rc = gbcli_fail("fjdisp", &e); goto done; }
            if (got < (ssize_t)p.nr * p.nt) { rc = fail_msg("the input ended early"); goto done; }
        }
        g = fjdisp_geom_new(&p, recs, masters[im], wts, msg, sizeof msg);
        if (g == NULL) { rc = fail_msg(msg); goto done; }
        if (a.verbose)
            fprintf(stderr, "fjdisp: master %d (receiver %d): %d rows used of %d, "
                    "aperture %.0f m, smallest spacing %.1f m, %d model columns\n",
                    im, masters[im], g->N, p.nr, g->aperture, g->dmin, g->nb * p.nc);
        if (p.want_alias) {
            nlobe = fjdisp_alias_map(&p, g, recs, kmax_az, msg, sizeof msg);
            if (nlobe < 0) { rc = fail_msg(msg); goto done; }
            if (a.verbose) {
                double kmn = 1e30, kmx = 0.0;

                for (i = 0; i < p.naz; i++) {
                    if (kmax_az[i] < kmn) kmn = kmax_az[i];
                    if (kmax_az[i] > kmx) kmx = kmax_az[i];
                }
                fprintf(stderr, "fjdisp: alias map: %d grating lobes; k_alias %.3e to "
                        "%.3e rad/m, shortest wavelength %.0f to %.0f m\n", nlobe, kmn,
                        kmx, 2.0 * M_PI / kmx, 2.0 * M_PI / kmn);
            }
        }
        if (p.want_ap) {
            if (fjdisp_aperture_map(&p, g, recs, kap_az) != 0) {
                rc = fail_msg("out of memory");
                goto done;
            }
            for (i = 0; i < p.naz; i++) {
                fal[i]         = (float)kmax_az[i];
                fal[p.naz + i] = (float)kap_az[i];
            }
        }
        D = malloc((size_t)p.nfreq * (size_t)p.ncomp * (size_t)g->N * 2 * sizeof *D);
        if (D == NULL) { rc = fail_msg("out of memory"); goto done; }
        if (fjdisp_spectra(&p, g, slabs, D, msg, sizeof msg) != 0) { rc = fail_msg(msg); goto done; }

#ifdef GB_WITH_CUDA
        if (dev == GB_DEVICE_CUDA) {
            gctx = fjdisp_cuda_open(&p, g, msg, sizeof msg);
            if (gctx == NULL) { rc = fail_msg(msg); goto done; }
            fjdisp_cuda_ops(&ops, gctx);
        } else
#endif
        {
            cctx.p = &p;
            cctx.g = g;
            fjdisp_cpu_ops(&ops, &cctx);
        }
        k = fjdisp_master(&p, g, D, p.want_alias ? kmax_az : NULL, &ops, im, &o,
                          msg, sizeof msg);
#ifdef GB_WITH_CUDA
        if (gctx != NULL) fjdisp_cuda_close(gctx);
#endif
        (void)gctx;
        if (k != 0) { rc = fail_msg(msg); goto done; }

        /* ---- write the master ---- */
        if (gb_write_floats(out[OUT_PANEL], o.panel, (size_t)nmb * (size_t)p.ncomp, &e) < 0 ||
            (out[OUT_AMASK] && gb_write_floats(out[OUT_AMASK], o.amask, (size_t)nmb, &e) < 0) ||
            (out[OUT_SS]  && gb_write_floats(out[OUT_SS],  o.ss,  (size_t)nmb, &e) < 0) ||
            (out[OUT_SL]  && gb_write_floats(out[OUT_SL],  o.sl,  (size_t)nmb, &e) < 0) ||
            (out[OUT_LL]  && gb_write_floats(out[OUT_LL],  o.ll,  (size_t)nmb, &e) < 0) ||
            (out[OUT_COH] && gb_write_floats(out[OUT_COH], o.coh, (size_t)nmb, &e) < 0) ||
            (out[OUT_FAL] && gb_write_floats(out[OUT_FAL], fal, (size_t)p.naz * 2, &e) < 0) ||
            (out[OUT_DIAG] && gb_write_floats(out[OUT_DIAG], o.diag,
                                              (size_t)p.nfreq * FJ_NDIAG, &e) < 0)) {
            rc = gbcli_fail("fjdisp", &e);
            goto done;
        }
        if (out[OUT_FOLD]) {
            for (i = 0; i < p.ntheta; i++) foldf[i] = (float)g->fold[i];
            if (gb_write_floats(out[OUT_FOLD], foldf, (size_t)p.ntheta, &e) < 0) {
                rc = gbcli_fail("fjdisp", &e);
                goto done;
            }
        }
        if (out[OUT_GEOM]) {
            for (i = 0; i < p.nr; i++) {
                int j = g->grp[i];

                geomf[3 * i]     = (float)j;
                geomf[3 * i + 1] = j >= 0 ? (float)g->r[j] : -1.0f;
                geomf[3 * i + 2] = j >= 0 ? (float)(g->az[j] * 180.0 / M_PI) : -1.0f;
            }
            if (gb_write_floats(out[OUT_GEOM], geomf, (size_t)p.nr * 3, &e) < 0) {
                rc = gbcli_fail("fjdisp", &e);
                goto done;
            }
        }
        free(D);
        D = NULL;
        fjdisp_geom_free(g);
        g = NULL;
    }

done:
    /* a run that failed part way leaves no outputs behind */
    for (k = 0; k < NOUT; k++) {
        if (out[k] == NULL) continue;
        if (rc != 0) gb_discard(out[k]);
        if (gb_close(out[k], &e) != 0 && rc == 0) rc = gbcli_fail("fjdisp", &e);
    }
    gb_close(in, &e);
    fjdisp_geom_free(g);
    free(D);
    free(recs);
    free(wts);
    free(masters);
    free(slabs);
    free(o.panel);
    free(o.amask);
    free(o.ss);
    free(o.sl);
    free(o.ll);
    free(o.coh);
    free(o.diag);
    free(kmax_az);
    free(kap_az);
    free(fal);
    free(foldf);
    free(geomf);
    gbcli_free(&a);
    return rc;
}
